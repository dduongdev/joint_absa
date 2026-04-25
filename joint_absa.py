import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import kagglehub
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from torchcrf import CRF
from tqdm.auto import tqdm
from transformers import (
    AutoModel,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)


# Keep Colab logs cleaner and avoid unnecessary TensorFlow backend imports.
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")


LABEL2ID = {"O": 0, "B": 1, "I": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
SENT2ID = {"negative": 0, "positive": 1}
ID2SENT = {v: k for k, v in SENT2ID.items()}


@dataclass
class AspectRecord:
    term: str
    sentiment: str
    start: int
    end: int


@dataclass
class SentenceRecord:
    sentence: str
    aspects: List[AspectRecord]


@dataclass
class EncodedExample:
    text: str
    input_ids: torch.Tensor
    attention_mask: torch.Tensor # 1 for real tokens, 0 for padding. Used to mask out loss and decoding in padded positions.
    labels_ate: torch.Tensor # Token-level BIO labels for aspect term extraction. Example: "The battery life is great." -> ["The", "battery", "life", "is", "great", "."] ->  [O, B, I, O, O, O].
    aspect_token_spans: List[Tuple[int, int]] # List of (start_token_idx, end_token_idx) spans for each aspect term in the sentence. Example: "The battery life is great." -> [(1, 3)] for "battery life".
    aspect_sentiment_ids: torch.Tensor # Tensor([1, 0]) -> aspect0=positive, aspect1=negative.
    gold_char_spans: List[Tuple[int, int, str]]


@dataclass
class Config:
    model_name: str = "microsoft/deberta-v3-small"
    max_length: int = 160
    batch_size: int = 16
    epochs: int = 18
    encoder_lr: float = 1e-5
    head_lr: float = 4e-4
    llrd: float = 0.9
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    grad_clip: float = 1.0
    lambda_atsc: float = 1.0
    atsc_warmup_epochs: int = 3
    alpha_token_ce: float = 0.35
    alpha_dice: float = 0.15
    dropout: float = 0.2
    atsc_cls_weight: float = 0.35
    label_smoothing: float = 0.08
    patience: int = 4
    seed: int = 42
    low_conf_threshold: float = 0.55
    merge_iou_threshold: float = 0.35
    use_amp: bool = False
    max_train_batches: int = 0
    max_eval_batches: int = 0
    nan_skip_limit: int = 20


class ABSADataProcessor:
    def __init__(self, verbose: bool = True):
        self.verbose = verbose

    @staticmethod
    def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
        rename_map = {}
        for c in df.columns:
            key = c.strip().lower().replace(" ", "_")
            rename_map[c] = key
        return df.rename(columns=rename_map)

    @staticmethod
    def _safe_int(value) -> Optional[int]:
        try:
            return int(value)
        except Exception:
            return None

    def _is_valid_row(self, row: pd.Series) -> bool:
        sentiment = str(row.get("polarity", "")).strip().lower()
        if sentiment not in SENT2ID:
            return False

        text = str(row.get("sentence", ""))
        term = str(row.get("aspect_term", ""))
        start = self._safe_int(row.get("from"))
        end = self._safe_int(row.get("to"))

        if not text or not term or start is None or end is None:
            return False
        if not (0 <= start < end <= len(text)):
            return False

        extracted = text[start:end]
        if extracted.strip().lower() != term.strip().lower():
            # Allow mild mismatch due to tokenization/noise by retaining rows
            # where terms still overlap strongly in the sentence.
            return term.strip().lower() in text.lower()
        return True

    def load_and_prepare(self) -> List[SentenceRecord]:
        # dataset_dir = Path(
        #     kagglehub.dataset_download(
        #         "charitarth/semeval-2014-task-4-aspectbasedsentimentanalysis"
        #     )
        # )

        # restaurants_file = dataset_dir / "Restaurants_Train_v2.csv"
        # laptops_file = dataset_dir / "Laptop_Train_v2.csv"

        # if not restaurants_file.exists() or not laptops_file.exists():
        #     raise FileNotFoundError(
        #         "Required files Restaurants_Train_v2.csv and Laptop_Train_v2.csv not found."
        #     )

        # df_rest = self._normalize_columns(pd.read_csv(restaurants_file))
        # df_lap = self._normalize_columns(pd.read_csv(laptops_file))
        # df = pd.concat([df_rest, df_lap], ignore_index=True)

        dataset_dir = Path("dataset")

        train_file = dataset_dir / "train.csv"
        test_file = dataset_dir / "test.csv"
        val_file = dataset_dir / "val.csv"
        restaurant_file = dataset_dir / "Restaurants_Train_v2.csv"
        laptop_file = dataset_dir / "Laptop_Train_v2.csv"

        if not train_file.exists() or not test_file.exists() or not val_file.exists() or not restaurant_file.exists() or not laptop_file.exists():
            raise FileNotFoundError(
                "Required files train.csv, test.csv, val.csv, Restaurants_Train_v2.csv, and Laptop_Train_v2.csv not found in dataset directory."
            )
        
        df_train = self._normalize_columns(pd.read_csv(train_file))
        df_test = self._normalize_columns(pd.read_csv(test_file))
        df_val = self._normalize_columns(pd.read_csv(val_file))
        df_rest = self._normalize_columns(pd.read_csv(restaurant_file))
        df_lap = self._normalize_columns(pd.read_csv(laptop_file))
        df = pd.concat([df_train, df_test, df_val, df_rest, df_lap], ignore_index=True)

        if self.verbose:
            print(f"[Data] Raw merged samples: {len(df)}")

        df = df[df.apply(self._is_valid_row, axis=1)].copy()
        df["sentence"] = df["sentence"].astype(str)
        df["aspect_term"] = df["aspect_term"].astype(str)
        df["polarity"] = df["polarity"].astype(str).str.strip().str.lower()
        df["from"] = df["from"].astype(int)
        df["to"] = df["to"].astype(int)

        if self.verbose:
            print(f"[Data] After filtering valid + binary polarity: {len(df)}")

        grouped: Dict[str, List[AspectRecord]] = {}
        for _, row in df.iterrows():
            sent = row["sentence"]
            term = row["aspect_term"]
            polarity = row["polarity"]
            start = int(row["from"])
            end = int(row["to"])

            grouped.setdefault(sent, []).append(
                AspectRecord(term=term, sentiment=polarity, start=start, end=end)
            )

        records: List[SentenceRecord] = []
        for sentence, aspects in grouped.items():
            dedup = {}
            for a in aspects:
                key = (a.start, a.end, a.sentiment)
                dedup[key] = a
            records.append(SentenceRecord(sentence=sentence, aspects=list(dedup.values())))

        if self.verbose:
            print(f"[Data] Unique sentences: {len(records)}")

        return records


class ABSADataset(Dataset):
    def __init__(self, records: Sequence[SentenceRecord], tokenizer, max_length: int):
        self.records = list(records)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = [self._encode_record(r) for r in self.records]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx: int) -> EncodedExample:
        return self.examples[idx]

    def _build_char_labels(self, text: str, aspects: List[AspectRecord]) -> List[int]:
        labels = [LABEL2ID["O"]] * len(text)
        for a in sorted(aspects, key=lambda x: (x.start, x.end)):
            if a.start >= len(text) or a.end > len(text) or a.start >= a.end:
                continue
            labels[a.start] = LABEL2ID["B"]
            for i in range(a.start + 1, a.end):
                labels[i] = LABEL2ID["I"]
        return labels

    def _char_to_token_labels(
        self,
        text: str,
        char_labels: List[int],
        offsets: List[Tuple[int, int]],
    ) -> List[int]:
        token_labels = []
        for start, end in offsets:
            if start == end:
                token_labels.append(LABEL2ID["O"])
                continue
            if start >= len(text):
                token_labels.append(LABEL2ID["O"])
                continue
            span = char_labels[start:min(end, len(text))]
            if not span:
                token_labels.append(LABEL2ID["O"])
            elif LABEL2ID["B"] in span:
                token_labels.append(LABEL2ID["B"])
            elif LABEL2ID["I"] in span:
                token_labels.append(LABEL2ID["I"])
            else:
                token_labels.append(LABEL2ID["O"])
        return token_labels

    @staticmethod
    def _sanitize_bio(labels: List[int], attention_mask: torch.Tensor) -> List[int]:
        clean = labels[:]
        prev = LABEL2ID["O"]
        for i in range(len(clean)):
            if attention_mask[i].item() == 0:
                clean[i] = LABEL2ID["O"]
                continue
            if clean[i] == LABEL2ID["I"] and prev == LABEL2ID["O"]:
                clean[i] = LABEL2ID["B"]
            prev = clean[i]
        return clean

    @staticmethod
    def _find_token_span(
        offsets: List[Tuple[int, int]],
        char_start: int,
        char_end: int,
    ) -> Optional[Tuple[int, int]]:
        token_positions = []
        for i, (s, e) in enumerate(offsets):
            if s == e:
                continue
            if s < char_end and e > char_start:
                token_positions.append(i)
        if not token_positions:
            return None
        return token_positions[0], token_positions[-1] + 1

    def _encode_record(self, record: SentenceRecord) -> EncodedExample:
        text = record.sentence
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_offsets_mapping=True,
            return_tensors="pt",
        )

        offsets = enc["offset_mapping"][0].tolist()
        char_labels = self._build_char_labels(text, record.aspects)
        token_labels = self._char_to_token_labels(text, char_labels, offsets)

        attention_mask = enc["attention_mask"][0]
        for i in range(len(token_labels)):
            if attention_mask[i].item() == 0:
                token_labels[i] = LABEL2ID["O"]
        token_labels = self._sanitize_bio(token_labels, attention_mask)

        token_spans = []
        sentiment_ids = []
        gold_char_spans = []
        for asp in record.aspects:
            tok_span = self._find_token_span(offsets, asp.start, asp.end)
            if tok_span is None:
                continue
            token_spans.append(tok_span)
            sentiment_ids.append(SENT2ID[asp.sentiment])
            gold_char_spans.append((asp.start, asp.end, asp.sentiment))

        if len(sentiment_ids) == 0:
            sentiment_tensor = torch.empty((0,), dtype=torch.long)
        else:
            sentiment_tensor = torch.tensor(sentiment_ids, dtype=torch.long)

        return EncodedExample(
            text=text,
            input_ids=enc["input_ids"][0],
            attention_mask=attention_mask,
            labels_ate=torch.tensor(token_labels, dtype=torch.long),
            aspect_token_spans=token_spans,
            aspect_sentiment_ids=sentiment_tensor,
            gold_char_spans=gold_char_spans,
        )


class ABSACollator:
    def __call__(self, batch: List[EncodedExample]) -> Dict[str, torch.Tensor]:
        input_ids = torch.stack([x.input_ids for x in batch], dim=0)
        attention_mask = torch.stack([x.attention_mask for x in batch], dim=0)
        labels_ate = torch.stack([x.labels_ate for x in batch], dim=0)

        batch_size, seq_len = input_ids.size()
        max_aspects = max([len(x.aspect_token_spans) for x in batch] + [1])

        aspect_masks = torch.zeros((batch_size, max_aspects, seq_len), dtype=torch.bool)
        aspect_sentiments = torch.full((batch_size, max_aspects), -100, dtype=torch.long)

        for b, item in enumerate(batch):
            for j, (s, e) in enumerate(item.aspect_token_spans):
                aspect_masks[b, j, s:e] = True
                aspect_sentiments[b, j] = item.aspect_sentiment_ids[j]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels_ate": labels_ate,
            "aspect_masks": aspect_masks,
            "aspect_sentiments": aspect_sentiments,
            "texts": [x.text for x in batch],
            "gold_char_spans": [x.gold_char_spans for x in batch],
        }


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1e-8):
        super().__init__()
        self.smooth = smooth

    def forward(self, probs: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # probs: [B, T, C], labels: [B, T], mask: [B, T]
        num_classes = probs.size(-1)
        one_hot = F.one_hot(labels.clamp(min=0), num_classes=num_classes).float()
        mask_exp = mask.unsqueeze(-1).float()

        probs = probs * mask_exp
        one_hot = one_hot * mask_exp

        intersection = (probs * one_hot).sum(dim=(0, 1))
        cardinality = probs.sum(dim=(0, 1)) + one_hot.sum(dim=(0, 1))
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice.mean()


class JointABSAModel(nn.Module):
    def __init__(
        self,
        model_name: str,
        dropout: float = 0.2,
        atsc_cls_weight: float = 0.35,
        encoder_source: Optional[str] = None,
    ):
        super().__init__()
        source = encoder_source if encoder_source is not None else model_name
        self.encoder = AutoModel.from_pretrained(source, use_safetensors=True)
        hidden = self.encoder.config.hidden_size

        self.dropout = nn.Dropout(dropout)
        self.atsc_cls_weight = float(max(0.0, min(1.0, atsc_cls_weight)))

        # Learnable scalar mixing for last 4 layers.
        self.layer_weights = nn.Parameter(torch.ones(4, dtype=torch.float))

        self.ate_classifier = nn.Linear(hidden, len(LABEL2ID))
        self.crf = CRF(num_tags=len(LABEL2ID), batch_first=True)

        self.atsc_classifier = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, len(SENT2ID)),
        )

        self._init_bio_constraints()

    def _init_bio_constraints(self):
        invalid = -10000.0
        with torch.no_grad():
            trans = self.crf.transitions
            trans[:] = 0.0

            # Invalid transitions: O -> I, B -> O valid, B -> B valid, I -> O valid, etc.
            trans[LABEL2ID["I"], LABEL2ID["O"]] = 0.0
            trans[LABEL2ID["I"], LABEL2ID["B"]] = 0.0
            trans[LABEL2ID["I"], LABEL2ID["I"]] = 0.0
            trans[LABEL2ID["B"], LABEL2ID["I"]] = 0.0
            trans[LABEL2ID["B"], LABEL2ID["B"]] = 0.0
            trans[LABEL2ID["B"], LABEL2ID["O"]] = 0.0
            trans[LABEL2ID["O"], LABEL2ID["O"]] = 0.0
            trans[LABEL2ID["O"], LABEL2ID["B"]] = 0.0
            trans[LABEL2ID["O"], LABEL2ID["I"]] = invalid

            self.crf.start_transitions[:] = 0.0
            self.crf.end_transitions[:] = 0.0
            self.crf.start_transitions[LABEL2ID["I"]] = invalid

    def _aggregate_last4(self, hidden_states: Tuple[torch.Tensor, ...]) -> torch.Tensor:
        stack = torch.stack(hidden_states[-4:], dim=0)  # [4, B, T, H]
        w = F.softmax(self.layer_weights, dim=0).view(4, 1, 1, 1)
        return (stack * w).sum(dim=0)

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        h = self._aggregate_last4(out.hidden_states)
        return self.dropout(h)

    def _aspect_conditioned_pool(
        self,
        token_h: torch.Tensor,
        aspect_masks: torch.Tensor,
    ) -> torch.Tensor:
        # Mean pooling over aspect span tokens (stable baseline behavior).
        asp_mask_f = aspect_masks.float()
        denom = asp_mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        return torch.einsum("bks,bsh->bkh", asp_mask_f, token_h) / denom

    def sentiment_logits_from_token_h(
        self,
        token_h: torch.Tensor,
        aspect_masks: torch.Tensor,
        include_cls: bool = True,
    ) -> torch.Tensor:
        cls_h = token_h[:, 0, :].unsqueeze(1)
        if include_cls:
            cls_h = cls_h * self.atsc_cls_weight
        else:
            cls_h = torch.zeros_like(cls_h)

        asp_h = self._aspect_conditioned_pool(token_h, aspect_masks)
        fused = torch.cat([asp_h, cls_h.expand_as(asp_h)], dim=-1)
        return self.atsc_classifier(self.dropout(fused))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels_ate: Optional[torch.Tensor] = None,
        aspect_masks: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        token_h = self.encode(input_ids, attention_mask)

        emissions = self.ate_classifier(token_h)
        mask = attention_mask.bool()

        output = {
            "emissions": emissions,
            "token_h": token_h,
        }

        if labels_ate is not None:
            nll = -self.crf(emissions, labels_ate, mask=mask, reduction="mean")
            output["ate_crf_loss"] = nll

        if aspect_masks is not None:
            logits = self.sentiment_logits_from_token_h(token_h, aspect_masks, include_cls=True)
            output["atsc_logits"] = logits

        return output

    def decode_ate(self, emissions: torch.Tensor, attention_mask: torch.Tensor) -> List[List[int]]:
        return self.crf.decode(emissions, mask=attention_mask.bool())


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_optimizer(model: JointABSAModel, cfg: Config):
    no_decay = ["bias", "LayerNorm.weight"]

    encoder_layers = list(model.encoder.encoder.layer)
    param_groups = []

    emb_lr = cfg.encoder_lr * (cfg.llrd ** (len(encoder_layers) + 1))
    emb_params = list(model.encoder.embeddings.named_parameters())
    if emb_params:
        decay_params = [
            p for n, p in emb_params if not any(nd in n for nd in no_decay) and p.requires_grad
        ]
        no_decay_params = [
            p for n, p in emb_params if any(nd in n for nd in no_decay) and p.requires_grad
        ]
        if decay_params:
            param_groups.append({"params": decay_params, "lr": emb_lr, "weight_decay": cfg.weight_decay})
        if no_decay_params:
            param_groups.append({"params": no_decay_params, "lr": emb_lr, "weight_decay": 0.0})

    n_layers = len(encoder_layers)
    for i, layer in enumerate(encoder_layers):
        layer_lr = cfg.encoder_lr * (cfg.llrd ** (n_layers - 1 - i))
        named = list(layer.named_parameters())
        decay_params = [
            p for n, p in named if not any(nd in n for nd in no_decay) and p.requires_grad
        ]
        no_decay_params = [
            p for n, p in named if any(nd in n for nd in no_decay) and p.requires_grad
        ]
        if decay_params:
            param_groups.append({"params": decay_params, "lr": layer_lr, "weight_decay": cfg.weight_decay})
        if no_decay_params:
            param_groups.append({"params": no_decay_params, "lr": layer_lr, "weight_decay": 0.0})

    head_modules = [
        model.ate_classifier,
        model.atsc_classifier,
        model.dropout,
        model.crf,
    ]
    head_named = []
    for m in head_modules:
        head_named.extend(list(m.named_parameters()))
    head_named.append(("layer_weights", model.layer_weights))

    decay_params = [
        p for n, p in head_named if p.requires_grad and not any(nd in n for nd in no_decay)
    ]
    no_decay_params = [
        p for n, p in head_named if p.requires_grad and any(nd in n for nd in no_decay)
    ]

    if decay_params:
        param_groups.append({"params": decay_params, "lr": cfg.head_lr, "weight_decay": cfg.weight_decay})
    if no_decay_params:
        param_groups.append({"params": no_decay_params, "lr": cfg.head_lr, "weight_decay": 0.0})

    optimizer = AdamW(param_groups)
    return optimizer


def token_confidence_from_probs(
    probs: torch.Tensor,
    predicted_labels: List[int],
    valid_len: int,
) -> List[float]:
    conf = []
    for i in range(valid_len):
        lab = predicted_labels[i]
        conf.append(float(probs[i, lab].item()))
    return conf


def bio_to_spans(labels: List[int]) -> List[Tuple[int, int]]:
    spans = []
    i = 0
    while i < len(labels):
        if labels[i] == LABEL2ID["B"]:
            j = i + 1
            while j < len(labels) and labels[j] == LABEL2ID["I"]:
                j += 1
            spans.append((i, j))
            i = j
        else:
            i += 1
    return spans


def token_spans_to_char_spans(
    offsets: List[Tuple[int, int]],
    token_spans: List[Tuple[int, int]],
    text_len: int,
) -> List[Tuple[int, int]]:
    char_spans = []
    for s, e in token_spans:
        valid_offsets = [(a, b) for a, b in offsets[s:e] if a != b]
        if not valid_offsets:
            continue
        start = max(0, valid_offsets[0][0])
        end = min(text_len, valid_offsets[-1][1])
        if start < end:
            char_spans.append((start, end))
    return char_spans


def normalize_char_span(text: str, start: int, end: int) -> Optional[Tuple[int, int]]:
    if start < 0 or end > len(text) or start >= end:
        return None

    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1

    if start >= end:
        return None
    return start, end


def iou_span(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    if union <= 0:
        return 0.0
    return inter / union


def postprocess_spans(
    spans_with_conf: List[Tuple[int, int, float]],
    conf_threshold: float,
    merge_iou_threshold: float,
) -> List[Tuple[int, int, float]]:
    # 1) Remove invalid and low-confidence spans.
    cleaned = []
    for s, e, c in spans_with_conf:
        if s < 0 or e <= s:
            continue
        if c < conf_threshold:
            continue
        cleaned.append((s, e, c))

    if not cleaned:
        return []

    # 2) Sort by confidence desc, merge overlaps, deduplicate.
    cleaned.sort(key=lambda x: x[2], reverse=True)
    kept: List[Tuple[int, int, float]] = []
    for cand in cleaned:
        s, e, c = cand
        merged = False
        for i, (ks, ke, kc) in enumerate(kept):
            if iou_span((s, e), (ks, ke)) >= merge_iou_threshold:
                ns, ne = min(s, ks), max(e, ke)
                nc = max(c, kc)
                kept[i] = (ns, ne, nc)
                merged = True
                break
        if not merged:
            kept.append(cand)

    uniq = {}
    for s, e, c in kept:
        key = (s, e)
        if key not in uniq or uniq[key] < c:
            uniq[key] = c

    out = [(s, e, conf) for (s, e), conf in uniq.items()]
    out.sort(key=lambda x: (x[0], x[1]))
    return out


def compute_span_prf(
    pred: List[List[Tuple[int, int]]],
    gold: List[List[Tuple[int, int]]],
) -> Dict[str, float]:
    tp = 0
    fp = 0
    fn = 0

    for p, g in zip(pred, gold):
        pset = set(p)
        gset = set(g)
        tp += len(pset & gset)
        fp += len(pset - gset)
        fn += len(gset - pset)

    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)
    f1 = (2 * precision * recall) / (precision + recall + 1e-12)
    return {"precision": precision, "recall": recall, "f1": f1}


def compute_e2e_prf(
    pred: List[List[Tuple[int, int, str]]],
    gold: List[List[Tuple[int, int, str]]],
) -> Dict[str, float]:
    tp = 0
    fp = 0
    fn = 0
    for p, g in zip(pred, gold):
        pset = set(p)
        gset = set(g)
        tp += len(pset & gset)
        fp += len(pset - gset)
        fn += len(gset - pset)

    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)
    f1 = (2 * precision * recall) / (precision + recall + 1e-12)
    return {"precision": precision, "recall": recall, "f1": f1}


class Trainer:
    def __init__(self, cfg: Config, output_dir: Path):
        self.cfg = cfg
        self.output_dir = output_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = self._load_tokenizer(cfg.model_name)
        self.model = JointABSAModel(
            cfg.model_name,
            dropout=cfg.dropout,
            atsc_cls_weight=cfg.atsc_cls_weight,
        ).to(self.device)

        self.dice_loss = DiceLoss()

    @staticmethod
    def _load_tokenizer(model_name_or_path):
        local_fast = Path("hf_cache/deberta_v3_small_fast")
        if (
            "deberta-v3-small" in str(model_name_or_path)
            and local_fast.exists()
            and (local_fast / "tokenizer.json").exists()
        ):
            return AutoTokenizer.from_pretrained(str(local_fast), use_fast=True, local_files_only=True)

        # Keep runtime robust by requiring a fast tokenizer path first.
        return AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)

    def _build_dataloaders(self):
        processor = ABSADataProcessor(verbose=True)
        records = processor.load_and_prepare()

        idx = np.arange(len(records))
        groups = np.array([r.sentence for r in records])

        splitter = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=self.cfg.seed)
        train_idx, val_idx = next(splitter.split(idx, groups=groups))

        train_records = [records[i] for i in train_idx]
        val_records = [records[i] for i in val_idx]

        train_ds = ABSADataset(train_records, self.tokenizer, self.cfg.max_length)
        val_ds = ABSADataset(val_records, self.tokenizer, self.cfg.max_length)

        collator = ABSACollator()
        train_loader = DataLoader(
            train_ds,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=0,
            collate_fn=collator,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collator,
        )

        print(f"[Split] train={len(train_ds)} val={len(val_ds)}")
        return train_loader, val_loader

    def _compute_atsc_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # logits: [B, K, 2], labels: [B, K]
        active = labels >= 0
        if active.sum() == 0:
            return torch.tensor(0.0, device=logits.device)
        logits = logits[active]
        labels = labels[active]
        return F.cross_entropy(logits, labels, label_smoothing=self.cfg.label_smoothing)

    def _compute_ate_aux_losses(
        self,
        emissions: torch.Tensor,
        labels_ate: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mask = attention_mask.bool()

        class_weights = torch.tensor([0.6, 1.2, 1.2], device=emissions.device)
        ce = F.cross_entropy(
            emissions.view(-1, emissions.size(-1)),
            labels_ate.view(-1),
            weight=class_weights,
            reduction="none",
        )
        ce = (ce * mask.view(-1).float()).sum() / mask.float().sum().clamp(min=1.0)

        probs = F.softmax(emissions, dim=-1)
        dice = self.dice_loss(probs, labels_ate, mask)
        return ce, dice

    def train(self):
        train_loader, val_loader = self._build_dataloaders()

        optimizer = build_optimizer(self.model, self.cfg)
        train_batches_per_epoch = len(train_loader)
        if self.cfg.max_train_batches and self.cfg.max_train_batches > 0:
            train_batches_per_epoch = min(train_batches_per_epoch, self.cfg.max_train_batches)
        total_steps = max(1, self.cfg.epochs * train_batches_per_epoch)
        warmup_steps = int(total_steps * self.cfg.warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

        amp_enabled = self.cfg.use_amp and self.device.type == "cuda"
        scaler = torch.amp.GradScaler(device="cuda", enabled=amp_enabled)

        best_f1 = -1.0
        bad_epochs = 0
        best_dir = self.output_dir / "best"
        best_dir.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, self.cfg.epochs + 1):
            self.model.train()
            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{self.cfg.epochs}")
            total_loss = 0.0
            valid_steps = 0
            non_finite_steps = 0

            if self.cfg.atsc_warmup_epochs > 0:
                curr_lambda_atsc = self.cfg.lambda_atsc * min(
                    1.0,
                    float(epoch) / float(self.cfg.atsc_warmup_epochs),
                )
            else:
                curr_lambda_atsc = self.cfg.lambda_atsc

            for step, batch in enumerate(pbar, start=1):
                if self.cfg.max_train_batches and step > self.cfg.max_train_batches:
                    break

                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels_ate = batch["labels_ate"].to(self.device)
                aspect_masks = batch["aspect_masks"].to(self.device)
                aspect_sentiments = batch["aspect_sentiments"].to(self.device)

                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
                    out = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels_ate=labels_ate,
                        aspect_masks=aspect_masks,
                    )

                    ate_crf_loss = out["ate_crf_loss"]
                    token_ce, dice = self._compute_ate_aux_losses(
                        out["emissions"], labels_ate, attention_mask
                    )
                    ate_loss = (
                        ate_crf_loss
                        + self.cfg.alpha_token_ce * token_ce
                        + self.cfg.alpha_dice * dice
                    )
                    atsc_loss = self._compute_atsc_loss(out["atsc_logits"], aspect_sentiments)
                    loss = ate_loss + curr_lambda_atsc * atsc_loss

                if not torch.isfinite(loss):
                    non_finite_steps += 1
                    optimizer.zero_grad(set_to_none=True)
                    pbar.set_postfix({"loss": "nan", "nonfinite": non_finite_steps})
                    if non_finite_steps >= self.cfg.nan_skip_limit:
                        raise RuntimeError(
                            f"Non-finite loss reached {non_finite_steps} steps in epoch {epoch}. "
                            "Try disabling AMP, lowering head_lr, or reducing batch size."
                        )
                    continue

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                total_loss += loss.item()
                valid_steps += 1
                pbar.set_postfix({"loss": f"{loss.item():.4f}", "lambda": f"{curr_lambda_atsc:.3f}"})

            train_loss = total_loss / max(1, valid_steps)
            metrics = self.evaluate(val_loader)
            ate_f1 = metrics["ate"]["f1"]

            print(
                f"[Epoch {epoch}] train_loss={train_loss:.4f} "
                f"ATE_F1={ate_f1:.4f} "
                f"ATSC_ACC={metrics['atsc']['accuracy']:.4f} "
                f"E2E_F1={metrics['e2e']['f1']:.4f}"
            )

            if ate_f1 > best_f1:
                best_f1 = ate_f1
                bad_epochs = 0
                self.save(best_dir)
                with open(best_dir / "val_metrics.json", "w", encoding="utf-8") as f:
                    json.dump(metrics, f, indent=2)
                print(f"[Checkpoint] Saved new best model at ATE_F1={best_f1:.4f}")
            else:
                bad_epochs += 1
                if bad_epochs >= self.cfg.patience:
                    print("[EarlyStopping] No ATE F1 improvement. Stopping training.")
                    break

        print(f"[Training Complete] Best ATE F1: {best_f1:.4f}")
        return best_dir

    def _decode_batch_spans(
        self,
        emissions: torch.Tensor,
        attention_mask: torch.Tensor,
        input_ids: torch.Tensor,
        texts: List[str],
    ) -> List[List[Tuple[int, int, float]]]:
        decoded = self.model.decode_ate(emissions, attention_mask)
        probs = F.softmax(emissions, dim=-1)

        batch_out = []
        for i, seq_labels in enumerate(decoded):
            valid_len = int(attention_mask[i].sum().item())
            seq_labels = seq_labels[:valid_len]
            spans_tok = bio_to_spans(seq_labels)

            offset_data = self.tokenizer(
                texts[i],
                truncation=True,
                max_length=self.cfg.max_length,
                padding="max_length",
                return_offsets_mapping=True,
            )["offset_mapping"]

            char_spans = token_spans_to_char_spans(offset_data, spans_tok, len(texts[i]))
            conf_tokens = token_confidence_from_probs(probs[i], seq_labels, valid_len)

            spans_with_conf = []
            for (ts, te), (cs, ce) in zip(spans_tok, char_spans):
                norm = normalize_char_span(texts[i], cs, ce)
                if norm is None:
                    continue
                cs, ce = norm
                local_conf = float(np.mean(conf_tokens[ts:te])) if te > ts else 0.0
                spans_with_conf.append((cs, ce, local_conf))

            post = postprocess_spans(
                spans_with_conf,
                conf_threshold=self.cfg.low_conf_threshold,
                merge_iou_threshold=self.cfg.merge_iou_threshold,
            )
            batch_out.append(post)

        return batch_out

    def _predict_sentiments(
        self,
        token_h: torch.Tensor,
        predicted_char_spans: List[List[Tuple[int, int, float]]],
        texts: List[str],
    ) -> List[List[Tuple[int, int, str, float]]]:
        results = []
        for b, spans in enumerate(predicted_char_spans):
            if not spans:
                results.append([])
                continue

            offsets = self.tokenizer(
                texts[b],
                truncation=True,
                max_length=self.cfg.max_length,
                padding="max_length",
                return_offsets_mapping=True,
            )["offset_mapping"]

            seq_h = token_h[b].unsqueeze(0)
            seq_len = seq_h.size(1)
            per_sent = []
            valid_spans = []
            for cs, ce, conf in spans:
                tok_ids = [
                    i
                    for i, (s, e) in enumerate(offsets)
                    if s != e and s < ce and e > cs
                ]
                if not tok_ids:
                    continue

                valid_spans.append((cs, ce, conf, tok_ids))

            if not valid_spans:
                results.append([])
                continue

            aspect_masks = torch.zeros(
                (1, len(valid_spans), seq_len),
                dtype=torch.bool,
                device=seq_h.device,
            )
            for j, (_, _, _, tok_ids) in enumerate(valid_spans):
                aspect_masks[0, j, tok_ids] = True

            logits = self.model.sentiment_logits_from_token_h(seq_h, aspect_masks)[0]
            probs = F.softmax(logits, dim=-1)

            for j, (cs, ce, conf, _) in enumerate(valid_spans):
                sent_id = int(torch.argmax(probs[j]).item())
                sent = ID2SENT[sent_id]
                sent_conf = float(probs[j, sent_id].item())
                final_conf = float((conf + sent_conf) / 2.0)
                per_sent.append((cs, ce, sent, final_conf))
            results.append(per_sent)
        return results

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> Dict[str, Dict[str, float]]:
        self.model.eval()

        pred_spans = []
        gold_spans = []

        atsc_true = []
        atsc_pred = []

        pred_e2e = []
        gold_e2e = []

        for step, batch in enumerate(tqdm(loader, desc="Evaluating", leave=False), start=1):
            if self.cfg.max_eval_batches and step > self.cfg.max_eval_batches:
                break

            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels_ate = batch["labels_ate"].to(self.device)
            aspect_masks = batch["aspect_masks"].to(self.device)
            aspect_sentiments = batch["aspect_sentiments"].to(self.device)
            texts = batch["texts"]
            gold_chars = batch["gold_char_spans"]

            out = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels_ate=labels_ate,
                aspect_masks=aspect_masks,
            )

            pred_char_spans_conf = self._decode_batch_spans(
                out["emissions"], attention_mask, input_ids, texts
            )
            pred_with_sent = self._predict_sentiments(out["token_h"], pred_char_spans_conf, texts)

            # ATE exact-span
            for p, g in zip(pred_char_spans_conf, gold_chars):
                p2 = [(s, e) for s, e, _ in p]
                g2 = [(s, e) for s, e, _ in g]
                pred_spans.append(p2)
                gold_spans.append(g2)

            # ATSC from gold aspect masks (pure sentiment quality)
            logits = out["atsc_logits"]
            active = aspect_sentiments >= 0
            if active.sum() > 0:
                y_true = aspect_sentiments[active].detach().cpu().numpy().tolist()
                y_pred = torch.argmax(logits[active], dim=-1).detach().cpu().numpy().tolist()
                atsc_true.extend(y_true)
                atsc_pred.extend(y_pred)

            # End-to-end (pred spans + pred sentiment)
            for pws, g in zip(pred_with_sent, gold_chars):
                pred_e2e.append([(s, e, sent) for s, e, sent, _ in pws])
                gold_e2e.append([(s, e, sent) for s, e, sent in g])

        ate = compute_span_prf(pred_spans, gold_spans)

        if len(atsc_true) == 0:
            atsc = {"accuracy": 0.0, "macro_f1": 0.0}
        else:
            atsc = {
                "accuracy": float(accuracy_score(atsc_true, atsc_pred)),
                "macro_f1": float(f1_score(atsc_true, atsc_pred, average="macro")),
            }

        e2e = compute_e2e_prf(pred_e2e, gold_e2e)
        return {"ate": ate, "atsc": atsc, "e2e": e2e}

    def save(self, save_dir: Path):
        save_dir.mkdir(parents=True, exist_ok=True)
        self.model.encoder.save_pretrained(save_dir / "encoder")
        self.tokenizer.save_pretrained(save_dir / "tokenizer")

        state = {
            "model_state": self.model.state_dict(),
            "config": vars(self.cfg),
        }
        torch.save(state, save_dir / "joint_absa.pt")

    @classmethod
    def load(cls, model_dir: Path, device: Optional[str] = None):
        ckpt_path = model_dir / "joint_absa.pt"
        tokenizer_dir = model_dir / "tokenizer"
        local_encoder_dir = model_dir / "encoder"

        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint file: {ckpt_path}")
        if not tokenizer_dir.exists():
            raise FileNotFoundError(f"Missing tokenizer directory: {tokenizer_dir}")
        if not local_encoder_dir.exists():
            raise FileNotFoundError(
                "Missing local encoder directory. "
                "For secure local-only loading, model_dir must contain an 'encoder' folder."
            )

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        cfg = Config(**ckpt["config"])

        trainer = cls.__new__(cls)
        trainer.cfg = cfg
        trainer.output_dir = model_dir.parent
        trainer.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device is not None:
            trainer.device = torch.device(device)

        trainer.tokenizer = cls._load_tokenizer(tokenizer_dir)

        # Enforce local safetensors encoder loading for security and reproducibility.
        encoder_source = str(local_encoder_dir)
        trainer.model = JointABSAModel(
            cfg.model_name,
            dropout=cfg.dropout,
            atsc_cls_weight=cfg.atsc_cls_weight,
            encoder_source=encoder_source,
        ).to(trainer.device)

        trainer.dice_loss = DiceLoss()
        trainer.model.load_state_dict(ckpt["model_state"], strict=True)
        trainer.model.to(trainer.device)
        trainer.model.eval()
        return trainer

    @torch.no_grad()
    def extract_aspects_with_sentiment(self, text: str) -> List[Dict]:
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.cfg.max_length,
            padding="max_length",
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)

        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        emissions = out["emissions"]

        decoded = self.model.decode_ate(emissions, attention_mask)[0]
        valid_len = int(attention_mask[0].sum().item())
        decoded = decoded[:valid_len]

        probs = F.softmax(emissions[0], dim=-1)
        conf_tokens = token_confidence_from_probs(probs, decoded, valid_len)

        spans_tok = bio_to_spans(decoded)
        offsets = enc["offset_mapping"][0].tolist()
        char_spans = token_spans_to_char_spans(offsets, spans_tok, len(text))

        spans_with_conf = []
        for (ts, te), (cs, ce) in zip(spans_tok, char_spans):
            norm = normalize_char_span(text, cs, ce)
            if norm is None:
                continue
            cs, ce = norm
            local_conf = float(np.mean(conf_tokens[ts:te])) if te > ts else 0.0
            spans_with_conf.append((cs, ce, local_conf))

        spans_with_conf = postprocess_spans(
            spans_with_conf,
            conf_threshold=self.cfg.low_conf_threshold,
            merge_iou_threshold=self.cfg.merge_iou_threshold,
        )

        token_h = out["token_h"]
        seq_len = token_h.size(1)
        results = []
        valid_spans = []

        for cs, ce, conf in spans_with_conf:
            tok_ids = [
                i
                for i, (s, e) in enumerate(offsets)
                if s != e and s < ce and e > cs
            ]
            if not tok_ids:
                continue

            valid_spans.append((cs, ce, conf, tok_ids))

        if not valid_spans:
            return results

        aspect_masks = torch.zeros(
            (1, len(valid_spans), seq_len),
            dtype=torch.bool,
            device=self.device,
        )
        for j, (_, _, _, tok_ids) in enumerate(valid_spans):
            aspect_masks[0, j, tok_ids] = True

        logits = self.model.sentiment_logits_from_token_h(token_h, aspect_masks)[0]
        probs = F.softmax(logits, dim=-1)

        for j, (cs, ce, conf, _) in enumerate(valid_spans):
            sid = int(torch.argmax(probs[j]).item())
            sconf = float(probs[j, sid].item())

            results.append(
                {
                    "aspect": text[cs:ce],
                    "from": int(cs),
                    "to": int(ce),
                    "sentiment": ID2SENT[sid],
                    "confidence": float((conf + sconf) / 2.0),
                }
            )

        return results


def parse_args():
    parser = argparse.ArgumentParser(description="Joint ABSA Training/Evaluation/Inference")
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train")
    train_p.add_argument("--output_dir", type=str, default="artifacts")
    train_p.add_argument("--model_name", type=str, default="microsoft/deberta-v3-small")
    train_p.add_argument("--max_length", type=int, default=160)
    train_p.add_argument("--batch_size", type=int, default=16)
    train_p.add_argument("--epochs", type=int, default=18)
    train_p.add_argument("--encoder_lr", type=float, default=1e-5)
    train_p.add_argument("--head_lr", type=float, default=4e-4)
    train_p.add_argument("--llrd", type=float, default=0.9)
    train_p.add_argument("--weight_decay", type=float, default=0.01)
    train_p.add_argument("--warmup_ratio", type=float, default=0.1)
    train_p.add_argument("--grad_clip", type=float, default=1.0)
    train_p.add_argument("--lambda_atsc", type=float, default=1.0)
    train_p.add_argument("--atsc_warmup_epochs", type=int, default=3)
    train_p.add_argument("--alpha_token_ce", type=float, default=0.35)
    train_p.add_argument("--alpha_dice", type=float, default=0.15)
    train_p.add_argument("--dropout", type=float, default=0.2)
    train_p.add_argument("--atsc_cls_weight", type=float, default=0.35)
    train_p.add_argument("--label_smoothing", type=float, default=0.08)
    train_p.add_argument("--patience", type=int, default=4)
    train_p.add_argument("--seed", type=int, default=42)
    train_p.add_argument("--low_conf_threshold", type=float, default=0.55)
    train_p.add_argument("--merge_iou_threshold", type=float, default=0.35)
    train_p.add_argument("--use_amp", action="store_true")
    train_p.add_argument("--max_train_batches", type=int, default=0)
    train_p.add_argument("--max_eval_batches", type=int, default=0)
    train_p.add_argument("--nan_skip_limit", type=int, default=20)

    eval_p = sub.add_parser("eval")
    eval_p.add_argument("--model_dir", type=str, required=True)

    infer_p = sub.add_parser("infer")
    infer_p.add_argument("--model_dir", type=str, required=True)
    infer_p.add_argument("--text", type=str, required=True)

    return parser.parse_args()


def config_from_args(args) -> Config:
    return Config(
        model_name=args.model_name,
        max_length=args.max_length,
        batch_size=args.batch_size,
        epochs=args.epochs,
        encoder_lr=args.encoder_lr,
        head_lr=args.head_lr,
        llrd=args.llrd,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        grad_clip=args.grad_clip,
        lambda_atsc=args.lambda_atsc,
        atsc_warmup_epochs=args.atsc_warmup_epochs,
        alpha_token_ce=args.alpha_token_ce,
        alpha_dice=args.alpha_dice,
        dropout=args.dropout,
        atsc_cls_weight=args.atsc_cls_weight,
        label_smoothing=args.label_smoothing,
        patience=args.patience,
        seed=args.seed,
        low_conf_threshold=args.low_conf_threshold,
        merge_iou_threshold=args.merge_iou_threshold,
        use_amp=args.use_amp,
        max_train_batches=args.max_train_batches,
        max_eval_batches=args.max_eval_batches,
        nan_skip_limit=args.nan_skip_limit,
    )


def run_train(args):
    cfg = config_from_args(args)
    set_seed(cfg.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    trainer = Trainer(cfg, output_dir)
    best_dir = trainer.train()

    print(f"[Done] Best model at: {best_dir}")


def run_eval(args):
    model_dir = Path(args.model_dir)
    trainer = Trainer.load(model_dir)

    processor = ABSADataProcessor(verbose=True)
    records = processor.load_and_prepare()

    idx = np.arange(len(records))
    groups = np.array([r.sentence for r in records])
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=trainer.cfg.seed)
    _, val_idx = next(splitter.split(idx, groups=groups))
    val_records = [records[i] for i in val_idx]

    val_ds = ABSADataset(val_records, trainer.tokenizer, trainer.cfg.max_length)
    loader = DataLoader(val_ds, batch_size=trainer.cfg.batch_size, shuffle=False, collate_fn=ABSACollator())

    metrics = trainer.evaluate(loader)
    print(json.dumps(metrics, indent=2))


def run_infer(args):
    model_dir = Path(args.model_dir)
    trainer = Trainer.load(model_dir)
    out = trainer.extract_aspects_with_sentiment(args.text)
    print(json.dumps(out, indent=2, ensure_ascii=False))


def extract_aspects_with_sentiment(
    text: str,
    model_dir: str = "artifacts/best",
    device: Optional[str] = None,
) -> List[Dict]:
    trainer = Trainer.load(Path(model_dir), device=device)
    return trainer.extract_aspects_with_sentiment(text)


def main():
    args = parse_args()

    if args.command == "train":
        run_train(args)
    elif args.command == "eval":
        run_eval(args)
    elif args.command == "infer":
        run_infer(args)
    else:
        raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
