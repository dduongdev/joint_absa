import argparse
import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from joint_absa import Trainer


def _normalize_device(device: Optional[str]) -> str:
    """Normalize user device input to a valid torch device string."""
    if device is None or str(device).strip().lower() in {"", "auto"}:
        return "cuda" if torch.cuda.is_available() else "cpu"

    dev = str(device).strip().lower()
    if dev == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return dev


@lru_cache(maxsize=8)
def _load_model_cached(model_dir: str, device: str) -> Trainer:
    """Cached model loader to speed up repeated inference calls in one process."""
    return Trainer.load(Path(model_dir), device=device)


def load_model(model_dir: str, device: Optional[str] = None) -> Trainer:
    """Load a saved joint ABSA model from a checkpoint directory.

    This function keeps a small in-process cache keyed by (model_dir, device)
    to avoid reloading weights on repeated requests.
    """
    resolved_device = _normalize_device(device)
    return _load_model_cached(str(Path(model_dir)), resolved_device)


def infer_text(model_dir: str, text: str, device: Optional[str] = None) -> List[Dict]:
    """Run inference on a single text and return aspect-level sentiment outputs."""
    trainer = load_model(model_dir=model_dir, device=device)
    return trainer.extract_aspects_with_sentiment(text)


def infer_batch(model_dir: str, texts: List[str], device: Optional[str] = None) -> List[List[Dict]]:
    """Run inference on multiple texts with one model load."""
    trainer = load_model(model_dir=model_dir, device=device)
    return [trainer.extract_aspects_with_sentiment(t) for t in texts]


def clear_model_cache() -> None:
    """Clear the in-process model cache."""
    _load_model_cached.cache_clear()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Joint ABSA inference utility")
    parser.add_argument("--model_dir", type=str, required=True, help="Path to saved ABSA model directory")

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", type=str, help="Single input sentence")
    group.add_argument("--texts_json", type=str, help="JSON array of sentences")

    parser.add_argument("--device", type=str, default="auto", help="Torch device: auto/cuda/cpu")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON output")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    if args.text is not None:
        result = infer_text(model_dir=args.model_dir, text=args.text, device=args.device)
    else:
        try:
            texts = json.loads(args.texts_json)
        except json.JSONDecodeError as exc:
            raise ValueError("--texts_json must be a valid JSON array of strings") from exc

        if not isinstance(texts, list) or not all(isinstance(x, str) for x in texts):
            raise ValueError("--texts_json must be a JSON array of strings")

        result = infer_batch(model_dir=args.model_dir, texts=texts, device=args.device)

    if args.pretty:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
