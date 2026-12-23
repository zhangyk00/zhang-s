import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aigc_ad_agent.candidates import generate_candidates
from aigc_ad_agent.models import Brief
from aigc_ad_agent.optimizer import optimize
from aigc_ad_agent.renderer import ComfyUIRenderer, inject_prompt, validate_workflow
from aigc_ad_agent.scoring import LexicalScorer, LocalClipScorer
from aigc_ad_agent.storage import append_run


def brief():
    return Brief.from_dict({"product": "tea", "audience": "students", "selling_points": ["portable"],
                            "visual_style": "minimal", "baseline_prompt": "A tea ad."})


class CoreTests(unittest.TestCase):
    def test_brief_rejects_missing_required_fields(self):
        with self.assertRaisesRegex(ValueError, "audience"):
            Brief.from_dict({"product": "tea", "selling_points": [], "visual_style": "minimal"})

    def test_brief_rejects_string_instead_of_selling_point_array(self):
        with self.assertRaisesRegex(ValueError, "array of strings"):
            Brief.from_dict({"product": "tea", "audience": "students", "selling_points": "portable",
                             "visual_style": "minimal"})

    def test_candidate_generation_is_deterministic_and_deduplicated(self):
        first = generate_candidates(brief())
        self.assertEqual(first, generate_candidates(brief()))
        self.assertEqual(len({candidate.candidate_id for candidate in first}), len(first))
        self.assertGreater(len(first), 1)

    def test_candidate_generation_does_not_repeat_existing_benefit_clause(self):
        parent = generate_candidates(brief())[1]
        next_round = generate_candidates(brief(), parent)
        self.assertEqual(next_round[0].prompt.count("Clearly show these product benefits"), 1)
        self.assertEqual(next_round[1].prompt.count("Clearly show these product benefits"), 1)

    def test_optimizer_records_parent_and_selects_from_candidate_pool(self):
        history = optimize(brief(), LexicalScorer(), iterations=3, top_k=2)
        self.assertEqual(len(history), 3)
        self.assertIsNone(history[0].parent_id)
        self.assertEqual(history[1].parent_id, history[0].selected.candidate_id)
        self.assertNotEqual(history[1].parent_id, history[1].selected.candidate_id)
        self.assertTrue(all(item.evaluated_count > 0 for item in history))
        self.assertTrue(all(0 < len(item.shortlist) <= 2 for item in history))

    def test_run_history_is_append_only_jsonl(self):
        history = optimize(brief(), LexicalScorer(), iterations=1)
        scratch = Path(__file__).resolve().parents[1] / "work" / "unit-test-tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with __import__("tempfile").TemporaryDirectory(dir=scratch) as directory:
            path = Path(directory) / "nested" / "runs.jsonl"
            append_run(path, brief(), history, "lexical_proxy")
            append_run(path, brief(), history, "lexical_proxy")
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["iterations"][0]["evaluation"]["scorer"], "lexical_proxy")
        self.assertTrue(records[0]["iterations"][0]["shortlist"])

    def test_clip_requires_an_actual_rendered_image(self):
        scorer = object.__new__(LocalClipScorer)
        with self.assertRaisesRegex(ValueError, "rendered candidate image"):
            scorer.score(brief(), generate_candidates(brief())[0])

    def test_optimizer_requires_positive_iteration_counts(self):
        with self.assertRaises(ValueError):
            optimize(brief(), LexicalScorer(), iterations=0)

    def test_optimizer_stops_when_selected_prompt_matches_parent(self):
        class BaselineScorer:
            name = "test"

            def score(self, brief, candidate, image_path=None):
                from aigc_ad_agent.models import Evaluation
                return Evaluation(candidate.candidate_id, 1.0 if candidate.mutation == "base" else 0.0, self.name)

        history = optimize(brief(), BaselineScorer(), iterations=5)
        self.assertEqual(len(history), 2)
        self.assertEqual(history[-1].stop_reason, "selected prompt matches its parent")

    def test_workflow_prompt_token_replacement_is_recursive(self):
        workflow, count = inject_prompt({"1": {"inputs": {"text": "{{PROMPT}}"}}, "2": ["{{PROMPT}}"]}, "tea ad")
        self.assertEqual(count, 2)
        self.assertEqual(workflow["1"]["inputs"]["text"], "tea ad")
        self.assertEqual(workflow["2"][0], "tea ad")

    def test_renderer_rejects_remote_endpoints(self):
        with self.assertRaisesRegex(ValueError, "only allows a local"):
            ComfyUIRenderer(Path("missing.json"), Path("work/render"), "https://example.com")
        with self.assertRaisesRegex(ValueError, "only allows a local"):
            ComfyUIRenderer(Path("missing.json"), Path("work/render"), "http://user@localhost:8188")

    def test_renderer_requires_workflow_prompt_placeholder(self):
        scratch = Path(__file__).resolve().parents[1] / "work" / "unit-test-tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        workflow_path = scratch / "workflow-no-token.json"
        workflow_path.write_text('{"1":{"class_type":"CLIPTextEncode","inputs":{"text":"blank"}}}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "must contain the placeholder"):
            ComfyUIRenderer(workflow_path, scratch / "renders")

    def test_workflow_validation_checks_api_format_and_placeholder(self):
        self.assertEqual(validate_workflow({"1": {"class_type": "Text", "inputs": {"text": "{{PROMPT}}"}}}), 1)
        with self.assertRaisesRegex(ValueError, "class_type"):
            validate_workflow({"1": {"inputs": {"text": "{{PROMPT}}"}}})

    def test_renderer_posts_workflow_polls_and_saves_returned_image(self):
        scratch = Path(__file__).resolve().parents[1] / "work" / "unit-test-tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        workflow_path = scratch / "workflow.json"
        workflow_path.write_text('{"1":{"class_type":"Text","inputs":{"text":"{{PROMPT}}"}}}', encoding="utf-8")

        class Response:
            def __init__(self, payload):
                self.payload = payload

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return self.payload

        responses = [
            Response(b'{"prompt_id":"job-1"}'),
            Response(b'{"job-1":{"outputs":{"9":{"images":[{"filename":"result.png","type":"output"}]}}}}'),
            Response(b"fake-image-bytes"),
        ]
        renderer = ComfyUIRenderer(workflow_path, scratch / "renders", poll_interval=0)
        with patch("aigc_ad_agent.renderer.urllib.request.urlopen", side_effect=responses) as request:
            image_path = renderer.render(generate_candidates(brief())[0], 1)
        self.assertEqual(image_path.read_bytes(), b"fake-image-bytes")
        posted = json.loads(request.call_args_list[0].args[0].data)
        self.assertNotIn("{{PROMPT}}", posted["prompt"]["1"]["inputs"]["text"])

if __name__ == "__main__":
    unittest.main()
