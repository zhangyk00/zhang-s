from __future__ import annotations

from pathlib import Path
from typing import Protocol

from .cache import model_cache_dir
from .models import Brief, Candidate, Evaluation


class Scorer(Protocol):
    name: str

    def score(self, brief: Brief, candidate: Candidate, image_path: Path | None = None) -> Evaluation: ...


class LocalClipScorer:
    """CLIP image/text similarity scorer; loads only locally cached model weights."""

    name = "clip"

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32") -> None:
        try:
            import torch
            from PIL import Image
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as exc:
            raise RuntimeError("CLIP requires optional dependencies: pip install -e '.[clip]'") from exc
        try:
            cache_dir = str(model_cache_dir())
            self._model = CLIPModel.from_pretrained(model_name, cache_dir=cache_dir, local_files_only=True)
            self._processor = CLIPProcessor.from_pretrained(model_name, cache_dir=cache_dir, local_files_only=True)
        except OSError as exc:
            raise RuntimeError(f"CLIP weights are not cached locally: {model_name}; no download was attempted") from exc
        self._torch, self._Image = torch, Image
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(self._device).eval()

    def score(self, brief: Brief, candidate: Candidate, image_path: Path | None = None) -> Evaluation:
        if image_path is None:
            raise ValueError("CLIP evaluation needs a rendered candidate image; configure a local renderer")
        image_path = Path(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        image = self._Image.open(image_path).convert("RGB")
        max_length = int(getattr(self._model.config.text_config, "max_position_embeddings", 77))
        token_count = len(self._processor.tokenizer(
            candidate.prompt, add_special_tokens=True, verbose=False
        )["input_ids"])
        inputs = self._processor(text=[candidate.prompt], images=[image], return_tensors="pt", padding=True,
                                 truncation=True, max_length=max_length)
        inputs = {key: value.to(self._device) if hasattr(value, "to") else value for key, value in inputs.items()}
        with self._torch.inference_mode():
            output = self._model(**inputs)
            image_features = self._torch.nn.functional.normalize(output.image_embeds, dim=-1)
            text_features = self._torch.nn.functional.normalize(output.text_embeds, dim=-1)
            similarity = self._torch.sum(image_features * text_features, dim=-1)[0].item()
        return Evaluation(candidate.candidate_id, float(similarity), self.name,
                          {"image": str(image_path), "metric": "cosine_image_text_similarity",
                           "device": str(self._device), "prompt_tokens": token_count,
                           "prompt_truncated": token_count > max_length,
                           "max_prompt_tokens": max_length})


class LexicalScorer:
    """Offline smoke-test scorer. It is not CLIP and must be labeled as such."""

    name = "lexical_proxy"

    def score(self, brief: Brief, candidate: Candidate, image_path: Path | None = None) -> Evaluation:
        target = " ".join((brief.product, brief.audience, brief.visual_style, *brief.selling_points)).casefold()
        words = {word.strip(".,:;!?()[]{}\"'") for word in candidate.prompt.casefold().split()}
        tokens = {word for word in target.split() if len(word) > 2}
        ratio = len(words & tokens) / len(tokens) if tokens else 0.0
        return Evaluation(candidate.candidate_id, ratio, self.name,
                          {"matched_terms": sorted(words & tokens), "warning": "proxy score; not CLIP"})
