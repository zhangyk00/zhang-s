from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import urllib.error
import urllib.request

from .candidates import generate_candidates
from .cache import model_cache_dir
from .models import Brief
from .optimizer import optimize
from .renderer import ComfyUIRenderer, validate_workflow
from .scoring import LexicalScorer, LocalClipScorer
from .storage import append_run


def _brief(path: Path) -> Brief:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"cannot read brief {path}: {exc}") from exc
    return Brief.from_dict(data)


def _doctor(model: str, comfyui_url: str) -> dict[str, object]:
    checks: dict[str, object] = {
        "python": __import__("sys").version.split()[0],
        "optional_packages": {name: importlib.util.find_spec(name) is not None
                              for name in ("torch", "transformers", "PIL")},
        "cuda": {"available": False},
        "clip_model": {"id": model, "cached": False},
        "comfyui": {"url": comfyui_url, "reachable": False},
    }
    cache_key = "models--" + model.replace("/", "--")
    cached = (model_cache_dir() / cache_key / "snapshots").is_dir()
    checks["clip_model"] = {"id": model, "cached": cached}
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch
            checks["cuda"] = {
                "available": torch.cuda.is_available(),
                "torch_version": torch.__version__,
                "runtime": torch.version.cuda,
                "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            }
        except (ImportError, OSError, RuntimeError) as exc:
            checks["cuda"] = {"available": False, "error": str(exc)}
    try:
        with urllib.request.urlopen(comfyui_url.rstrip("/") + "/system_stats", timeout=1) as response:
            checks["comfyui"] = {"url": comfyui_url, "reachable": response.status == 200}
    except (OSError, urllib.error.URLError, ValueError):
        pass
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="aigc-ad", description="Offline advertising prompt optimization")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="validate and display a brief")
    validate.add_argument("brief", type=Path)
    generate = commands.add_parser("candidates", help="generate a deterministic first candidate pool")
    generate.add_argument("brief", type=Path)
    workflow_check = commands.add_parser("check-workflow", help="validate an API-format ComfyUI workflow offline")
    workflow_check.add_argument("workflow", type=Path)
    doctor = commands.add_parser("doctor", help="check local optional dependencies, model cache, and ComfyUI")
    doctor.add_argument("--model", default="openai/clip-vit-base-patch32")
    doctor.add_argument("--comfyui-url", default="http://127.0.0.1:8188")
    run = commands.add_parser("optimize", help="run and record an optimization loop")
    run.add_argument("brief", type=Path)
    run.add_argument("--iterations", type=int, default=3)
    run.add_argument("--top-k", type=int, default=3)
    run.add_argument("--scorer", choices=("clip", "lexical"), default="clip")
    run.add_argument("--image-dir", type=Path, help="pre-rendered PNG/JPG files named ITERATION_CANDIDATEID.ext")
    run.add_argument("--renderer", choices=("none", "comfyui"), default="none")
    run.add_argument("--workflow", type=Path, help="ComfyUI API-format workflow JSON containing {{PROMPT}}")
    run.add_argument("--comfyui-url", default="http://127.0.0.1:8188")
    run.add_argument("--render-output", type=Path, default=Path("work/rendered"))
    run.add_argument("--model", default="openai/clip-vit-base-patch32", help="locally cached Hugging Face CLIP model")
    run.add_argument("--history", type=Path, default=Path("runs/iterations.jsonl"))
    args = parser.parse_args(argv)

    if args.command == "check-workflow":
        try:
            workflow_data = json.loads(args.workflow.read_text(encoding="utf-8"))
            count = validate_workflow(workflow_data)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise SystemExit(f"invalid ComfyUI workflow: {exc}") from exc
        print(json.dumps({"valid": True, "nodes": len(workflow_data), "prompt_placeholders": count}))
        return 0
    if args.command == "doctor":
        print(json.dumps(_doctor(args.model, args.comfyui_url), ensure_ascii=False, indent=2))
        return 0

    brief = _brief(args.brief)
    if args.command == "validate":
        print(json.dumps(brief.to_dict(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "candidates":
        print(json.dumps([candidate.__dict__ for candidate in generate_candidates(brief)], ensure_ascii=False, indent=2))
        return 0

    scorer = LocalClipScorer(args.model) if args.scorer == "clip" else LexicalScorer()
    if args.renderer == "comfyui" and args.workflow is None:
        parser.error("--renderer comfyui requires --workflow")
    renderer = ComfyUIRenderer(args.workflow, args.render_output, args.comfyui_url) if args.renderer == "comfyui" else None
    if args.scorer == "clip" and args.image_dir is None and renderer is None:
        parser.error("CLIP needs --renderer comfyui with a local workflow or --image-dir with pre-rendered candidates")

    def image_for(candidate, iteration):
        if renderer is not None:
            return renderer.render(candidate, iteration)
        if args.image_dir is None:
            return None
        for suffix in (".png", ".jpg", ".jpeg", ".webp"):
            path = args.image_dir / f"{iteration}_{candidate.candidate_id}{suffix}"
            if path.is_file():
                return path
        if args.scorer == "clip":
            raise FileNotFoundError(f"no rendered image for candidate {candidate.candidate_id} iteration {iteration} in {args.image_dir}")
        return None

    history = optimize(brief, scorer, args.iterations, args.top_k, image_for)
    append_run(args.history, brief, history, scorer.name)
    print(json.dumps({"scorer": scorer.name, "iterations": [
        {"index": item.index, "score": item.evaluation.score, "selected_prompt": item.selected.prompt,
         "stop_reason": item.stop_reason}
        for item in history]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
