from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Brief:
    product: str
    audience: str
    selling_points: tuple[str, ...]
    visual_style: str
    constraints: tuple[str, ...] = ()
    baseline_prompt: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Brief":
        if not isinstance(data, dict):
            raise ValueError("brief must be a JSON object")
        required = ("product", "audience", "selling_points", "visual_style")
        missing = [key for key in required if not data.get(key)]
        if missing:
            raise ValueError(f"brief missing required fields: {', '.join(missing)}")
        if not isinstance(data["selling_points"], list) or not all(
            isinstance(item, str) for item in data["selling_points"]
        ):
            raise ValueError("selling_points must be an array of strings")
        if not isinstance(data.get("constraints", []), list) or not all(
            isinstance(item, str) for item in data.get("constraints", [])
        ):
            raise ValueError("constraints must be an array of strings")
        return cls(
            product=str(data["product"]).strip(),
            audience=str(data["audience"]).strip(),
            selling_points=tuple(str(x).strip() for x in data["selling_points"] if str(x).strip()),
            visual_style=str(data["visual_style"]).strip(),
            constraints=tuple(str(x).strip() for x in data.get("constraints", []) if str(x).strip()),
            baseline_prompt=str(data.get("baseline_prompt", "")).strip(),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    prompt: str
    parent_id: str | None = None
    mutation: str = "baseline"


@dataclass(frozen=True)
class Evaluation:
    candidate_id: str
    score: float
    scorer: str
    details: dict[str, Any] = field(default_factory=dict)
