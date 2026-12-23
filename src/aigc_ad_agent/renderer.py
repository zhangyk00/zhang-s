from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from .models import Candidate


PROMPT_TOKEN = "{{PROMPT}}"


def inject_prompt(value: Any, prompt: str) -> tuple[Any, int]:
    """Recursively replace prompt tokens in an API-format ComfyUI workflow."""
    if isinstance(value, str):
        count = value.count(PROMPT_TOKEN)
        return value.replace(PROMPT_TOKEN, prompt), count
    if isinstance(value, list):
        result, count = [], 0
        for item in value:
            replaced, found = inject_prompt(item, prompt)
            result.append(replaced)
            count += found
        return result, count
    if isinstance(value, dict):
        result, count = {}, 0
        for key, item in value.items():
            replaced, found = inject_prompt(item, prompt)
            result[key] = replaced
            count += found
        return result, count
    return value, 0


def validate_workflow(workflow: Any) -> int:
    """Validate the essential ComfyUI API-format shape and prompt placeholder."""
    if not isinstance(workflow, dict) or not workflow:
        raise ValueError("ComfyUI workflow must be a non-empty API-format object")
    for node_id, node in workflow.items():
        if not isinstance(node, dict) or not isinstance(node.get("class_type"), str):
            raise ValueError(f"ComfyUI node {node_id!r} needs a class_type")
        if not isinstance(node.get("inputs"), dict):
            raise ValueError(f"ComfyUI node {node_id!r} needs an inputs object")
    _, token_count = inject_prompt(workflow, PROMPT_TOKEN)
    if token_count == 0:
        raise ValueError(f"ComfyUI workflow must contain the placeholder {PROMPT_TOKEN}")
    return token_count


class ComfyUIRenderer:
    """Render candidates through a ComfyUI server on this machine only."""

    def __init__(self, workflow_path: Path, output_dir: Path,
                 base_url: str = "http://127.0.0.1:8188", timeout: float = 300.0,
                 poll_interval: float = 0.5) -> None:
        parsed = urllib.parse.urlparse(base_url)
        if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
                or parsed.username or parsed.password or parsed.query or parsed.fragment
                or parsed.path not in ("", "/")):
            raise ValueError("ComfyUI renderer only allows a local http endpoint (localhost/127.0.0.1)")
        self.base_url = base_url.rstrip("/")
        self.workflow_path = Path(workflow_path)
        try:
            self.workflow = json.loads(self.workflow_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot read ComfyUI API workflow: {exc}") from exc
        self.output_dir = Path(output_dir)
        self.timeout = timeout
        self.poll_interval = poll_interval
        validate_workflow(self.workflow)

    def _json_request(self, path: str, body: dict[str, Any] | None = None,
                      timeout: float | None = None) -> Any:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = urllib.request.Request(self.base_url + path, data=data,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def render(self, candidate: Candidate, iteration: int) -> Path:
        workflow, _ = inject_prompt(self.workflow, candidate.prompt)
        queued = self._json_request("/prompt", {"prompt": workflow})
        prompt_id = queued.get("prompt_id")
        if not prompt_id:
            raise RuntimeError(f"ComfyUI did not return a prompt_id: {queued}")
        deadline = time.monotonic() + self.timeout
        outputs: dict[str, Any] | None = None
        while time.monotonic() < deadline:
            remaining = max(0.1, deadline - time.monotonic())
            history = self._json_request("/history/" + urllib.parse.quote(str(prompt_id), safe=""),
                                         timeout=min(self.timeout, remaining))
            record = history.get(str(prompt_id), {})
            outputs = record.get("outputs")
            if outputs:
                break
            status = record.get("status", {})
            if status.get("completed"):
                raise RuntimeError(f"ComfyUI completed without image outputs: {status}")
            time.sleep(self.poll_interval)
        if not outputs:
            raise TimeoutError(f"ComfyUI render timed out for prompt {prompt_id}")

        image_info = next((item for node in outputs.values() for item in node.get("images", [])), None)
        if not image_info or not image_info.get("filename"):
            raise RuntimeError(f"ComfyUI workflow produced no image output: {outputs}")
        query = urllib.parse.urlencode({
            "filename": image_info["filename"],
            "subfolder": image_info.get("subfolder", ""),
            "type": image_info.get("type", "output"),
        })
        request = urllib.request.Request(self.base_url + "/view?" + query)
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            image_bytes = response.read()
        if not image_bytes:
            raise RuntimeError("ComfyUI returned an empty image")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        suffix = Path(image_info["filename"]).suffix.lower()
        if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
            suffix = ".png"
        destination = self.output_dir / f"{iteration}_{candidate.candidate_id}{suffix}"
        destination.write_bytes(image_bytes)
        return destination
