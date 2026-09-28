import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from src.benchmark.merge_llm_judge_batch_outputs import (
    merge_batch_outputs,
    sha256_file,
    stable_json,
    stable_json_hash,
)


def write_jsonl(path, rows):
    path.write_text(
        "".join(stable_json(row) + "\n" for row in rows), encoding="utf-8"
    )


def build_sharded_run(root):
    run_dir = root / "run"
    run_dir.mkdir()
    requests = [
        {"custom_id": custom_id, "method": "POST", "url": "/v1/chat/completions", "body": {}}
        for custom_id in ("ctx-a", "ans-b", "ans-c", "ctx-d")
    ]
    request_rows = [
        {
            "request_index": index,
            "custom_id": request["custom_id"],
            "request_type": "context" if request["custom_id"].startswith("ctx") else "answer",
            "batch_shard_index": 1 if index % 2 == 0 else 2,
            "batch_shard_count": 2,
        }
        for index, request in enumerate(requests)
    ]
    canonical = run_dir / "openai_batch_requests_all_canonical_do_not_upload.jsonl"
    write_jsonl(canonical, requests)
    shard_summaries = []
    for shard_index in (1, 2):
        shard_rows = [
            request
            for index, request in enumerate(requests)
            if (1 if index % 2 == 0 else 2) == shard_index
        ]
        path = run_dir / f"openai_batch_requests_shard_{shard_index:03d}_of_002.jsonl"
        write_jsonl(path, shard_rows)
        custom_ids = [row["custom_id"] for row in shard_rows]
        indices = [
            index
            for index in range(len(requests))
            if (1 if index % 2 == 0 else 2) == shard_index
        ]
        shard_summaries.append(
            {
                "shard_index": shard_index,
                "filename": path.name,
                "jsonl_sha256": sha256_file(path),
                "custom_ids_sha256": stable_json_hash(custom_ids),
                "request_indices_sha256": stable_json_hash(indices),
            }
        )
    shard_manifest = {
        "num_shards": 2,
        "canonical_request_jsonl": canonical.name,
        "canonical_request_jsonl_sha256": sha256_file(canonical),
        "shards": shard_summaries,
    }
    (run_dir / "batch_shard_manifest.json").write_text(
        json.dumps(shard_manifest), encoding="utf-8"
    )
    pq.write_table(pa.Table.from_pylist(request_rows), run_dir / "request_manifest.parquet")
    run_manifest = {
        "run_id": hashlib.sha256(b"run").hexdigest(),
        "artifacts": {
            "batch_shard_manifest": "batch_shard_manifest.json",
            "request_manifest_rows_sha256": stable_json_hash(request_rows),
        },
    }
    (run_dir / "request_manifest.json").write_text(
        json.dumps(run_manifest), encoding="utf-8"
    )
    output_1 = root / "batch_alpha123_output.jsonl"
    output_2 = root / "batch_beta456_output.jsonl"
    write_jsonl(output_1, [{"custom_id": "ans-c"}, {"custom_id": "ctx-a"}])
    write_jsonl(output_2, [{"custom_id": "ctx-d"}, {"custom_id": "ans-b"}])
    return run_dir, output_1, output_2


class MergeLlmJudgeBatchOutputsTest(unittest.TestCase):
    def test_merges_reordered_files_and_rows_by_canonical_request_index(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir, output_1, output_2 = build_sharded_run(root)
            merged_dir, manifest = merge_batch_outputs(
                run_dir=run_dir,
                batch_output_jsonls=[output_2, output_1],
                output_dir=root / "merged",
            )
            merged_path = merged_dir / manifest["artifacts"]["merged_output_jsonl"]
            rows = [json.loads(line) for line in merged_path.read_text().splitlines()]
            self.assertEqual(
                [row["custom_id"] for row in rows],
                ["ctx-a", "ans-b", "ans-c", "ctx-d"],
            )
            self.assertEqual(manifest["counts"]["unique_custom_ids"], 4)
            self.assertEqual(manifest["source_openai_batch_ids"], ["batch_alpha123", "batch_beta456"])
            self.assertEqual(
                {row["_vi_raft_merge"]["batch_shard_index"] for row in rows},
                {1, 2},
            )
            self.assertTrue((merged_dir / "merged_row_provenance.parquet").is_file())

    def test_rejects_missing_result_membership(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir, output_1, output_2 = build_sharded_run(root)
            write_jsonl(output_2, [{"custom_id": "ctx-d"}])
            with self.assertRaisesRegex(ValueError, "membership chưa đủ"):
                merge_batch_outputs(
                    run_dir=run_dir,
                    batch_output_jsonls=[output_1, output_2],
                    output_dir=root / "merged",
                )

    def test_accepts_repair_batch_spanning_original_shards(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir, output_1, output_2 = build_sharded_run(root)
            write_jsonl(output_1, [{"custom_id": "ctx-a"}])
            write_jsonl(output_2, [{"custom_id": "ans-b"}])
            repair = root / "batch_repair789_output.jsonl"
            write_jsonl(repair, [{"custom_id": "ans-c"}, {"custom_id": "ctx-d"}])

            merged_dir, manifest = merge_batch_outputs(
                run_dir=run_dir,
                batch_output_jsonls=[output_1, output_2, repair],
                output_dir=root / "merged",
            )
            merged_path = merged_dir / manifest["artifacts"]["merged_output_jsonl"]
            rows = [json.loads(line) for line in merged_path.read_text().splitlines()]
            self.assertEqual(len(rows), 4)
            self.assertEqual(
                manifest["source_openai_batch_ids"],
                ["batch_alpha123", "batch_beta456", "batch_repair789"],
            )
            repair_source = next(
                row
                for row in manifest["source_files"]
                if row["source_batch_id"] == "batch_repair789"
            )
            self.assertEqual(repair_source["batch_shard_indices"], [1, 2])


if __name__ == "__main__":
    unittest.main()
