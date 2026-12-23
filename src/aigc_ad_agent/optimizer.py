from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .candidates import generate_candidates
from .models import Brief, Candidate, Evaluation
from .scoring import Scorer


@dataclass(frozen=True)
class Iteration:
    index: int
    parent_id: str | None
    selected: Candidate
    evaluation: Evaluation
    evaluated_count: int
    shortlist: tuple[tuple[Candidate, Evaluation], ...]
    stop_reason: str | None = None


def optimize(
    brief: Brief,
    scorer: Scorer,
    iterations: int = 3,
    top_k: int = 3,
    image_for: Callable[[Candidate, int], Path | None] | None = None,
) -> list[Iteration]:
    if iterations < 1 or top_k < 1:
        raise ValueError("iterations and top_k must be positive")
    parent: Candidate | None = None
    history: list[Iteration] = []
    for index in range(1, iterations + 1):
        candidates = generate_candidates(brief, parent)
        ranked: list[tuple[Candidate, Evaluation]] = []
        for candidate in candidates:
            image = image_for(candidate, index) if image_for else None
            ranked.append((candidate, scorer.score(brief, candidate, image)))
        ranked.sort(key=lambda item: (-item[1].score, item[0].candidate_id))
        shortlist = ranked[:min(top_k, len(ranked))]
        selected, evaluation = shortlist[0]
        stop_reason = "selected prompt matches its parent" if parent and selected.prompt == parent.prompt else None
        history.append(Iteration(index, parent.candidate_id if parent else None,
                                 selected, evaluation, len(candidates), tuple(shortlist), stop_reason))
        if stop_reason:
            break
        parent = selected
    return history
