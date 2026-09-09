import json
import tempfile
import unittest
from pathlib import Path

from src.benchmark.rewrite_batch_model_for_test import rewrite_batch_model


def make_request(custom_id: str, model: str = "gpt-4o-2024-11-20") -> dict:
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": model,
            "messages": [{"role": "user", "content": "test"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"strict": True},
            },
        },
    }


class RewriteBatchModelTest(unittest.TestCase):
    def test_rewrites_only_model_and_keeps_source_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "requests.jsonl"
            output_path = root / "requests_gpt4o_mini_tmp.jsonl"
            original_rows = [make_request("ctx-a"), make_request("ans-b")]
            input_path.write_text(
                "\n".join(json.dumps(row) for row in original_rows) + "\n",
                encoding="utf-8",
            )

            audit = rewrite_batch_model(input_path, output_path)

            source_rows = [json.loads(line) for line in input_path.read_text().splitlines()]
            output_rows = [json.loads(line) for line in output_path.read_text().splitlines()]
            self.assertEqual(source_rows, original_rows)
            self.assertEqual(audit["request_count"], 2)
            self.assertFalse(audit["eligible_for_official_benchmark"])
            self.assertTrue(output_path.with_suffix(".audit.json").is_file())
            for source, output in zip(source_rows, output_rows):
                self.assertEqual(output["body"]["model"], "gpt-4o-mini")
                output["body"]["model"] = source["body"]["model"]
                self.assertEqual(output, source)

    def test_rejects_unexpected_source_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "requests.jsonl"
            input_path.write_text(
                json.dumps(make_request("ctx-a", model="another-model")) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "không khớp source model"):
                rewrite_batch_model(input_path, root / "output.jsonl")

    def test_rejects_duplicate_custom_id_and_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "requests.jsonl"
            input_path.write_text(
                "\n".join(json.dumps(make_request("same")) for _ in range(2)) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "custom_id bị lặp"):
                rewrite_batch_model(input_path, root / "output.jsonl")

            output_path = root / "existing.jsonl"
            output_path.write_text("existing\n", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                rewrite_batch_model(input_path, output_path)


if __name__ == "__main__":
    unittest.main()
