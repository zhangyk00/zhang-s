from __future__ import annotations

import hashlib

from .models import Brief, Candidate


def _candidate(prompt: str, parent_id: str | None, mutation: str) -> Candidate:
    identity = f"{parent_id or 'root'}\0{mutation}\0{prompt}"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
    return Candidate(digest, prompt, parent_id, mutation)


def _append_once(prompt: str, clause: str) -> str:
    normalized_prompt = " ".join(prompt.casefold().split())
    normalized_clause = " ".join(clause.casefold().split())
    if normalized_clause in normalized_prompt:
        return prompt
    return f"{prompt} {clause}"


def generate_candidates(brief: Brief, parent: Candidate | None = None) -> list[Candidate]:
    """Create a compact, deterministic prompt population from the brief."""
    base = (parent.prompt if parent else brief.baseline_prompt).strip()
    if not base:
        base = f"Create an advertisement for {brief.product}. Audience: {brief.audience}."
    points = ", ".join(brief.selling_points)
    constraints = "; ".join(brief.constraints) if brief.constraints else "No extra constraints"
    variants = [
        ("base", base),
        ("benefits", _append_once(base, f"Clearly show these product benefits: {points}.")),
        ("style", _append_once(base, f"Visual direction: {brief.visual_style}. Make the product the clear focal point.")),
        ("audience", _append_once(base, f"Design for {brief.audience}; communicate: {points}. Style: {brief.visual_style}.")),
        ("constraints", _append_once(base, f"Product: {brief.product}. Style: {brief.visual_style}. Requirements: {constraints}.")),
    ]
    result: list[Candidate] = []
    seen: set[str] = set()
    for mutation, prompt in variants:
        normalized = " ".join(prompt.split())
        if normalized in seen:
            continue
        seen.add(normalized)
        result.append(_candidate(normalized, parent.candidate_id if parent else None, mutation))
    return result
