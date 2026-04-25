import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

# Make parent workspace importable (joint_absa.py and inference.py live one level up).
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from joint_absa import SENT2ID  # noqa: E402


class ABSAService:
    def __init__(self, trainer):
        self.trainer = trainer
        self.tokenizer = trainer.tokenizer
        self.model = trainer.model
        self.device = trainer.device
        self.model.eval()
        self._predict_cache: Dict[str, List[Dict]] = {}

        # Use word embedding layer for embedding-space IG interpolation.
        self.emb_layer = self.model.encoder.get_input_embeddings()

    def predict(self, text: str) -> List[Dict]:
        # Avoid recomputation on repeated single-text inference in Streamlit reruns.
        if text not in self._predict_cache:
            self._predict_cache[text] = self.trainer.extract_aspects_with_sentiment(text)
        return self._predict_cache[text]

    def predict_batch(self, sentences: List[str]) -> List[List[Dict]]:
        # Cache repeated inputs to speed up batch mode.
        cache: Dict[str, List[Dict]] = {}
        outputs = []
        for sent in sentences:
            if sent not in cache:
                cache[sent] = self.predict(sent)
            outputs.append(cache[sent])
        return outputs

    def explain_aspect_with_ig(
        self,
        text: str,
        aspect_index: int,
        steps: int = 32,
        aspect_focused: bool = True,
        predictions: Optional[List[Dict]] = None,
    ) -> Dict:
        if predictions is None:
            predictions = self.predict(text)

        if not predictions:
            raise ValueError("No aspect predictions found for this text.")
        if aspect_index < 0 or aspect_index >= len(predictions):
            raise ValueError("aspect_index is out of range.")

        target = predictions[aspect_index]
        char_start = int(target["from"])
        char_end = int(target["to"])
        target_sent = str(target["sentiment"]).lower()
        if target_sent not in SENT2ID:
            raise ValueError(f"Unsupported sentiment label: {target_sent}")

        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.trainer.cfg.max_length,
            padding="max_length",
            return_offsets_mapping=True,
            return_tensors="pt",
        )

        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)
        offsets = enc["offset_mapping"][0].tolist()

        seq_len = input_ids.size(1)
        aspect_mask = torch.zeros((1, 1, seq_len), dtype=torch.bool, device=self.device)
        for i, (s, e) in enumerate(offsets):
            if s == e:
                continue
            if s < char_end and e > char_start:
                aspect_mask[0, 0, i] = True

        if int(aspect_mask.sum().item()) == 0:
            raise ValueError("Could not map predicted aspect span to token positions.")

        target_id = SENT2ID[target_sent]
        token_scores, sentiment_prob = self._integrated_gradients_token_scores(
            input_ids=input_ids,
            attention_mask=attention_mask,
            text=text,
            offsets=offsets,
            aspect_mask=aspect_mask,
            target_id=target_id,
            steps=steps,
            include_cls=not aspect_focused,
        )

        token_ids = input_ids[0].detach().cpu().tolist()
        tokens = self.tokenizer.convert_ids_to_tokens(token_ids)
        valid_len = int(attention_mask[0].sum().item())

        # Only keep valid tokens for visualization.
        tok_items = []
        for i in range(valid_len):
            if offsets[i][0] == offsets[i][1]:
                continue
            tok_items.append(
                {
                    "index": i,
                    "token": tokens[i],
                    "offset_start": int(offsets[i][0]),
                    "offset_end": int(offsets[i][1]),
                    "score": float(token_scores[i]),
                }
            )

        return {
            "target_aspect": target,
            "target_sentiment_prob": float(sentiment_prob),
            "tokens": tok_items,
        }

    def _forward_sentiment_logits_from_embeds(
        self,
        embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        aspect_mask: torch.Tensor,
        include_cls: bool = True,
    ) -> torch.Tensor:
        out = self.model.encoder(
            inputs_embeds=embeds,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        h = self.model._aggregate_last4(out.hidden_states)
        h = self.model.dropout(h)

        logits = self.model.sentiment_logits_from_token_h(
            token_h=h,
            aspect_masks=aspect_mask,
            include_cls=include_cls,
        )  # [B, K, 2]
        return logits[:, 0, :]

    def _integrated_gradients_token_scores(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        text: str,
        offsets: List[List[int]],
        aspect_mask: torch.Tensor,
        target_id: int,
        steps: int,
        include_cls: bool,
    ):
        steps = max(8, int(steps))

        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        baseline_ids = torch.full_like(input_ids, fill_value=pad_id)

        with torch.no_grad():
            input_emb = self.emb_layer(input_ids)
            baseline_emb = self.emb_layer(baseline_ids)

        delta = input_emb - baseline_emb
        accum_grads = torch.zeros_like(input_emb)

        alphas = torch.linspace(0.0, 1.0, steps, device=self.device)
        for alpha in alphas:
            emb = baseline_emb + alpha * delta
            emb.requires_grad_(True)

            logits = self._forward_sentiment_logits_from_embeds(
                embeds=emb,
                attention_mask=attention_mask,
                aspect_mask=aspect_mask,
                include_cls=include_cls,
            )
            # ATSC-only objective: maximize target-class likelihood via negative CE.
            target = torch.tensor([target_id], dtype=torch.long, device=logits.device)
            atsc_objective = -F.cross_entropy(logits, target)
            grads = torch.autograd.grad(atsc_objective, emb, retain_graph=False)[0]
            accum_grads = accum_grads + grads

        avg_grads = accum_grads / float(steps)
        attributions = delta * avg_grads

        # Signed token attribution. Positive values support target class.
        token_scores = attributions.sum(dim=-1)[0]

        # Mask out paddings and special tokens ([CLS], [SEP], etc.) for cleaner explanation.
        informative_mask_vals = []
        for s, e in offsets:
            if s == e:
                informative_mask_vals.append(0.0)
                continue
            span_text = text[s:e]
            informative = any(ch.isalnum() for ch in span_text)
            informative_mask_vals.append(1.0 if informative else 0.0)

        informative_mask = torch.tensor(informative_mask_vals, device=token_scores.device)
        token_scores = token_scores * attention_mask[0].float() * informative_mask

        # Normalize to [-1, 1] based on non-special tokens only.
        max_abs = token_scores.abs().max().clamp(min=1e-8)
        token_scores = token_scores / max_abs

        with torch.no_grad():
            logits = self._forward_sentiment_logits_from_embeds(
                embeds=input_emb,
                attention_mask=attention_mask,
                aspect_mask=aspect_mask,
                include_cls=include_cls,
            )
            probs = torch.softmax(logits, dim=-1)
            target_prob = probs[0, target_id]

        return token_scores.detach().cpu().tolist(), float(target_prob.item())
