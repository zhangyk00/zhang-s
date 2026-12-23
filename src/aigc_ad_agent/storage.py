from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .models import Brief
from .optimizer import Iteration


def append_run(path: Path, brief: Brief, history: list[Iteration], scorer_name: str) -> None:
    """Append one JSONL run record; create parent directories when needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scorer": scorer_name,
        "brief": brief.to_dict(),
        "iterations": [
            {"index": item.index, "parent_id": item.parent_id,
             "selected": asdict(item.selected), "evaluation": asdict(item.evaluation),
             "evaluated_count": item.evaluated_count,
             "stop_reason": item.stop_reason,
             "shortlist": [{"candidate": asdict(candidate), "evaluation": asdict(score)}
                           for candidate, score in item.shortlist]}
            for item in history
        ],
    }
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
