import copy
import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from src.benchmark.score_llm_metrics import (
    ingest_batch,
    parse_batch_response,
    sha256_file,
    stable_json,
    stable_json_hash,
)


SOURCE_MODEL = "gpt-4o-2024-11-20"
TARGET_MODEL = "gpt-4o-mini"
RETURNED_MODEL = "gpt-4o-mini-2024-07-18"


def context_result(document_id="doc-1"):
    return {
        "schema_version": "vi_raft_context_sufficiency_v1",
        "context_sufficiency": "sufficient",
        "context_sufficiency_score": 5,
        "supporting_document_ids": [document_id],
        "conflicting_or_misleading_document_ids": [],
        "missing_information": [],
        "short_reason": "Đủ bằng chứng.",
    }


def answer_result():
    return {
        "schema_version": "vi_raft_answer_quality_v1",
        "correctness": 5,
        "correctness_reason": "Đúng.",
        "completeness": 5,
        "completeness_reason": "Đủ.",
        "answer_relevance": 5,
        "answer_relevance_reason": "Trực tiếp.",
        "faithfulness_applicable": True,
        "faithfulness": 5,
        "faithfulness_reason": "Có hỗ trợ.",
        "unsupported_claims": [],
        "noise_resistance_applicable": False,
        "noise_resistance": None,
        "noise_resistance_reason": "Không có nhiễu.",
        "misled_by_document_ids": [],
        "domain_risk": 0,
        "domain_risk_reason": "Không có rủi ro.",
        "critical_error": False,
        "error_tags": [],
        "short_reason": "Câu trả lời tốt.",
    }


def request_payload(task):
    payload = {
        "task": task,
        "domain": "law",
        "question": "Câu hỏi?",
        "reference_answer": "Đáp án.",
        "golden_evidence": "Bằng chứng.",
        "visible_documents": [
            {"document_id": "doc-1", "rank": 1, "content": "Bằng chứng."}
        ],
    }
    if task == "answer_quality":
        payload["candidate_answer"] = "Đáp án."
    return payload


def make_request(custom_id, request_type):
    task = "context_sufficiency" if request_type == "context" else "answer_quality"
    payload = request_payload(task)
    payload_hash = stable_json_hash(payload)
    user_message = (
        "DỮ LIỆU TEST\n"
        f'<BEGIN_EVALUATION_DATA sha256="{payload_hash}">\n'
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}\n"
        "</END_EVALUATION_DATA>"
    )
    request = {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": SOURCE_MODEL,
            "messages": [
                {"role": "system", "content": "Judge."},
                {"role": "user", "content": user_message},
            ],
            "temperature": 0,
        },
    }
    return request, payload_hash


def make_batch_row(custom_id, result, finish_reason="stop"):
    return {
        "id": f"batch_req_{custom_id}",
        "custom_id": custom_id,
        "response": {
            "status_code": 200,
            "request_id": f"req_{custom_id}",
            "body": {
                "id": f"chatcmpl_{custom_id}",
                "model": RETURNED_MODEL,
                "created": 1,
                "system_fingerprint": "fp_test",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(result, ensure_ascii=False),
                            "refusal": None,
                        },
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            },
        },
        "error": None,
    }


def write_jsonl(path, rows):
    path.write_text("".join(stable_json(row) + "\n" for row in rows), encoding="utf-8")


def build_run(root):
    run_dir = root / "run"
    run_dir.mkdir()
    request_specs = [("ctx-a", "context"), ("ans-a", "answer")]
    original_rows = []
    manifest_rows = []
    for index, (custom_id, request_type) in enumerate(request_specs):
        request, payload_hash = make_request(custom_id, request_type)
        original_rows.append(request)
        is_answer = request_type == "answer"
        manifest_rows.append(
            {
                "request_index": index,
                "custom_id": custom_id,
                "request_type": request_type,
                "benchmark_id": "law-case-1",
                "prediction_id": "prediction-1" if is_answer else None,
                "model_key": "model-1" if is_answer else None,
                "scenario_id": "s1" if is_answer else None,
                "checkpoint_role": "last" if is_answer else None,
                "domain": "law",
                "benchmark_subset": "calibration",
                "evaluation_view": "R3",
                "input_document_count": 1,
                "input_view_sha256": "v" * 64,
                "judge_model_requested": SOURCE_MODEL,
                "judge_endpoint": "/v1/chat/completions",
                "schema_version": "context-v1" if not is_answer else "answer-v1",
                "schema_sha256": "s" * 64,
                "judge_prompt_sha256": "p" * 64,
                "judge_input_sha256": payload_hash,
                "request_sha256": stable_json_hash(request),
                "gold_dataset_id": "gold",
                "gold_revision": "g" * 40,
                "rag_benchmark_dataset_id": "rag",
                "rag_benchmark_revision": "r" * 40,
                "prediction_dataset_id": "predictions",
                "prediction_revision": "d" * 40,
                "batch_protocol_version": "test-v1",
            }
        )
    original_path = run_dir / "openai_batch_requests.jsonl"
    write_jsonl(original_path, original_rows)
    pq.write_table(pa.Table.from_pylist(manifest_rows), run_dir / "request_manifest.parquet")
    run_manifest = {
        "mode": "test",
        "artifacts": {
            "request_jsonl": original_path.name,
            "request_jsonl_sha256": sha256_file(original_path),
            "request_manifest_rows_sha256": stable_json_hash(manifest_rows),
        },
    }
    (run_dir / "request_manifest.json").write_text(
        json.dumps(run_manifest), encoding="utf-8"
    )
    submitted_rows = copy.deepcopy(original_rows)
    for row in submitted_rows:
        row["body"]["model"] = TARGET_MODEL
    submitted_path = run_dir / "requests_gpt4o_mini_tmp.jsonl"
    write_jsonl(submitted_path, submitted_rows)
    audit = {
        "eligible_for_official_benchmark": False,
        "changed_field": "body.model",
        "source_model": SOURCE_MODEL,
        "target_model": TARGET_MODEL,
        "request_count": 2,
        "unique_custom_ids": 2,
        "input_sha256": sha256_file(original_path),
        "output_sha256": sha256_file(submitted_path),
    }
    submitted_path.with_suffix(".audit.json").write_text(
        json.dumps(audit), encoding="utf-8"
    )
    return run_dir, submitted_path


def build_official_run(root):
    run_dir, _ = build_run(root)
    request_path = run_dir / "openai_batch_requests.jsonl"
    requests = [json.loads(line) for line in request_path.read_text().splitlines()]
    for request in requests:
        request["body"]["model"] = RETURNED_MODEL
    write_jsonl(request_path, requests)

    manifest_path = run_dir / "request_manifest.parquet"
    manifest_rows = pq.read_table(manifest_path).to_pylist()
    request_by_id = {row["custom_id"]: row for row in requests}
    for row in manifest_rows:
        row["judge_model_requested"] = RETURNED_MODEL
        row["request_sha256"] = stable_json_hash(request_by_id[row["custom_id"]])
    pq.write_table(pa.Table.from_pylist(manifest_rows), manifest_path)

    run_manifest_path = run_dir / "request_manifest.json"
    run_manifest = json.loads(run_manifest_path.read_text())
    run_manifest["mode"] = "full"
    run_manifest["artifacts"]["request_jsonl_sha256"] = sha256_file(request_path)
    run_manifest["artifacts"]["request_manifest_rows_sha256"] = stable_json_hash(
        manifest_rows
    )
    run_manifest_path.write_text(json.dumps(run_manifest), encoding="utf-8")
    return run_dir, request_path


class ScoreLlmMetricsTest(unittest.TestCase):
    def test_full_mini_run_is_officially_eligible(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir, submitted = build_official_run(root)
            output = run_dir / "batch_official_output.jsonl"
            write_jsonl(
                output,
                [
                    make_batch_row("ctx-a", context_result()),
                    make_batch_row("ans-a", answer_result()),
                ],
            )
            _, report = ingest_batch(
                run_dir=run_dir,
                submitted_jsonl=submitted,
                batch_output_jsonl=output,
                batch_id="batch_official",
                output_dir=root / "parsed",
            )
            self.assertEqual(report["mode"], "full")
            self.assertTrue(report["eligible_for_official_benchmark"])
            self.assertEqual(report["models"]["submitted"], RETURNED_MODEL)
            self.assertEqual(report["counts"]["failed_judge_rows"], 0)
            self.assertEqual(report["counts"]["penalized_failure_rows"], 0)

    def test_full_run_with_failures_is_eligible_after_frozen_penalty(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir, submitted = build_official_run(root)
            output = run_dir / "batch_official_output.jsonl"
            write_jsonl(
                output,
                [
                    make_batch_row("ctx-a", context_result("unknown-doc")),
                    make_batch_row("ans-a", answer_result(), finish_reason="length"),
                ],
            )
            output_dir, report = ingest_batch(
                run_dir=run_dir,
                submitted_jsonl=submitted,
                batch_output_jsonl=output,
                batch_id="batch_official",
                output_dir=root / "parsed",
            )
            self.assertEqual(report["status"], "PASS_WITH_FAILURE_PENALTY")
            self.assertTrue(report["eligible_for_official_benchmark"])
            self.assertEqual(report["counts"]["failed_judge_rows"], 2)
            self.assertEqual(report["counts"]["penalized_failure_rows"], 2)
            self.assertEqual(report["counts"]["repair_request_rows"], 0)
            answer = pq.read_table(
                output_dir / "answer_judge_results.parquet"
            ).to_pylist()[0]
            self.assertTrue(answer["eligible_for_official_benchmark"])
            self.assertEqual(answer["correctness"], 0)
            self.assertEqual(answer["domain_risk"], 5)

    def test_ingests_audited_merged_shard_output_with_source_batch_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir, submitted = build_run(root)
            logical_batch_id = "batch_mergedabc123"
            output_dir = root / "merged"
            output_dir.mkdir()
            output = output_dir / f"{logical_batch_id}_output.jsonl"
            rows = [
                make_batch_row("ctx-a", context_result()),
                make_batch_row("ans-a", answer_result()),
            ]
            for shard_index, row in enumerate(rows, start=1):
                row["_vi_raft_merge"] = {
                    "merge_version": "vi_raft_openai_batch_output_merge_v1",
                    "source_batch_id": f"batch_source{shard_index}",
                    "batch_shard_index": shard_index,
                    "result_kind": "output",
                    "source_filename": f"batch_source{shard_index}_output.jsonl",
                    "source_sha256": str(shard_index) * 64,
                }
            write_jsonl(output, rows)
            merge_manifest = {
                "status": "PASS",
                "logical_batch_id": logical_batch_id,
                "source_openai_batch_ids": ["batch_source1", "batch_source2"],
                "artifacts": {
                    "merged_output_jsonl": output.name,
                    "merged_output_jsonl_sha256": sha256_file(output),
                    "merged_error_jsonl": None,
                    "merged_error_jsonl_sha256": None,
                },
            }
            (output_dir / "batch_merge_manifest.json").write_text(
                json.dumps(merge_manifest), encoding="utf-8"
            )
            parsed_dir, report = ingest_batch(
                run_dir=run_dir,
                submitted_jsonl=submitted,
                batch_output_jsonl=output,
                output_dir=root / "parsed",
            )
            self.assertTrue(report["sharded_batch_merge"])
            self.assertEqual(
                report["source_openai_batch_ids"],
                ["batch_source1", "batch_source2"],
            )
            answer = pq.read_table(
                parsed_dir / "answer_judge_results.parquet"
            ).to_pylist()[0]
            self.assertEqual(answer["source_openai_batch_id"], "batch_source2")
            self.assertEqual(answer["batch_shard_index"], 2)

    def test_ingests_reordered_output_and_joins_context(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir, submitted = build_run(root)
            output = run_dir / "batch_test_output.jsonl"
            write_jsonl(
                output,
                [
                    make_batch_row("ans-a", answer_result()),
                    make_batch_row("ctx-a", context_result()),
                ],
            )
            output_dir, report = ingest_batch(
                run_dir=run_dir,
                submitted_jsonl=submitted,
                batch_output_jsonl=output,
                batch_id="batch_test",
                output_dir=root / "parsed",
            )
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["counts"]["answer_rows"], 1)
            answer = pq.read_table(output_dir / "answer_judge_results.parquet").to_pylist()[0]
            self.assertEqual(answer["correctness"], 5)
            self.assertEqual(answer["context_sufficiency_score"], 5)
            self.assertEqual(answer["judge_model_returned"], RETURNED_MODEL)
            self.assertTrue(answer["test_model_override"])
            self.assertTrue(answer["strict_judge_valid"])
            self.assertTrue(answer["diagnostic_correctness_usable"])
            self.assertEqual(report["answer_metric_means_strict"]["correctness"], 5)
            self.assertEqual(
                report["answer_metric_means_diagnostic"]["correctness"], 5
            )

    def test_penalizes_length_and_invalid_document_id_without_repair(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir, submitted = build_run(root)
            output = run_dir / "batch_test_output.jsonl"
            write_jsonl(
                output,
                [
                    make_batch_row("ctx-a", context_result("unknown-doc")),
                    make_batch_row("ans-a", answer_result(), finish_reason="length"),
                ],
            )
            output_dir, report = ingest_batch(
                run_dir=run_dir,
                submitted_jsonl=submitted,
                batch_output_jsonl=output,
                batch_id="batch_test",
                output_dir=root / "parsed",
            )
            self.assertEqual(report["status"], "PASS_WITH_FAILURE_PENALTY")
            self.assertEqual(report["counts"]["failed_judge_rows"], 2)
            self.assertEqual(report["counts"]["penalized_failure_rows"], 2)
            self.assertEqual(report["counts"]["repair_request_rows"], 0)
            self.assertEqual(
                report["failure_codes"],
                {"finish_reason_length": 1, "unknown_document_id": 1},
            )
            self.assertEqual(
                len((output_dir / "repair_requests.jsonl").read_text().splitlines()), 0
            )
            context = pq.read_table(
                output_dir / "context_judge_results.parquet"
            ).to_pylist()[0]
            answer = pq.read_table(
                output_dir / "answer_judge_results.parquet"
            ).to_pylist()[0]
            self.assertEqual(context["context_sufficiency_score"], 0)
            self.assertEqual(context["context_sufficiency"], "uncertain")
            for metric in (
                "correctness",
                "completeness",
                "answer_relevance",
                "faithfulness",
                "noise_resistance",
            ):
                self.assertEqual(answer[metric], 0)
                self.assertTrue(answer[f"diagnostic_{metric}_usable"])
            self.assertEqual(answer["domain_risk"], 5)
            self.assertTrue(answer["diagnostic_domain_risk_usable"])
            self.assertTrue(answer["failure_penalty_applied"])

    def test_rejects_missing_result_membership(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir, submitted = build_run(root)
            output = run_dir / "batch_test_output.jsonl"
            write_jsonl(output, [make_batch_row("ctx-a", context_result())])
            with self.assertRaisesRegex(ValueError, "membership sai"):
                ingest_batch(
                    run_dir=run_dir,
                    submitted_jsonl=submitted,
                    batch_output_jsonl=output,
                    batch_id="batch_test",
                    output_dir=root / "parsed",
                )

    def test_rejects_model_override_without_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir, submitted = build_run(root)
            submitted.with_suffix(".audit.json").unlink()
            output = run_dir / "batch_test_output.jsonl"
            write_jsonl(
                output,
                [
                    make_batch_row("ctx-a", context_result()),
                    make_batch_row("ans-a", answer_result()),
                ],
            )
            with self.assertRaisesRegex(ValueError, "audit sidecar"):
                ingest_batch(
                    run_dir=run_dir,
                    submitted_jsonl=submitted,
                    batch_output_jsonl=output,
                    batch_id="batch_test",
                    output_dir=root / "parsed",
                )

    def test_parses_api_error_refusal_and_schema_violation_as_failures(self):
        payload = request_payload("answer_quality")
        api_error = {
            "custom_id": "ans-a",
            "response": None,
            "error": {"code": "batch_expired", "message": "expired"},
        }
        refusal = make_batch_row("ans-a", answer_result())
        refusal["response"]["body"]["choices"][0]["message"]["refusal"] = "Từ chối"
        invalid_result = answer_result()
        invalid_result["faithfulness_applicable"] = False
        schema_violation = make_batch_row("ans-a", invalid_result)
        cases = [
            (api_error, "batch_request_error"),
            (refusal, "judge_refusal"),
            (schema_violation, "schema_validation_error"),
        ]
        for batch_row, expected_code in cases:
            with self.subTest(expected_code=expected_code):
                parsed = parse_batch_response(
                    batch_row, "answer", payload, TARGET_MODEL
                )
                self.assertEqual(parsed["judge_status"], "failed")
                self.assertEqual(parsed["judge_error_code"], expected_code)
                if expected_code == "schema_validation_error":
                    self.assertIsNotNone(parsed["parsed_result"])
                else:
                    self.assertIsNone(parsed["parsed_result"])

    def test_semantic_failure_receives_frozen_penalty(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir, submitted = build_run(root)
            invalid = answer_result()
            invalid["faithfulness_applicable"] = False
            invalid["faithfulness"] = 0
            invalid["faithfulness_reason"] = "Metric không áp dụng."
            output = run_dir / "batch_test_output.jsonl"
            write_jsonl(
                output,
                [
                    make_batch_row("ctx-a", context_result()),
                    make_batch_row("ans-a", invalid),
                ],
            )
            output_dir, report = ingest_batch(
                run_dir=run_dir,
                submitted_jsonl=submitted,
                batch_output_jsonl=output,
                batch_id="batch_test",
                output_dir=root / "parsed",
            )
            answer = pq.read_table(
                output_dir / "answer_judge_results.parquet"
            ).to_pylist()[0]
            self.assertFalse(answer["strict_judge_valid"])
            self.assertTrue(answer["diagnostic_partial_score"])
            self.assertTrue(answer["diagnostic_correctness_usable"])
            self.assertTrue(answer["diagnostic_faithfulness_usable"])
            self.assertEqual(answer["correctness"], 0)
            self.assertEqual(answer["faithfulness"], 0)
            self.assertEqual(answer["domain_risk"], 5)
            self.assertTrue(answer["failure_penalty_applied"])
            self.assertEqual(report["counts"]["failed_judge_rows"], 1)
            self.assertEqual(report["counts"]["penalized_failure_rows"], 1)
            self.assertEqual(report["counts"]["diagnostic_partial_rows"], 1)
            self.assertIsNone(report["answer_metric_means_strict"]["correctness"])
            self.assertEqual(
                report["answer_metric_means_diagnostic"]["correctness"], 0
            )

    def test_rejects_custom_id_present_in_output_and_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir, submitted = build_run(root)
            output = run_dir / "batch_test_output.jsonl"
            error = run_dir / "batch_test_error.jsonl"
            write_jsonl(
                output,
                [
                    make_batch_row("ctx-a", context_result()),
                    make_batch_row("ans-a", answer_result()),
                ],
            )
            write_jsonl(
                error,
                [
                    {
                        "custom_id": "ans-a",
                        "response": None,
                        "error": {"code": "test", "message": "duplicate"},
                    }
                ],
            )
            with self.assertRaisesRegex(ValueError, "cả output và error"):
                ingest_batch(
                    run_dir=run_dir,
                    submitted_jsonl=submitted,
                    batch_output_jsonl=output,
                    batch_error_jsonl=error,
                    batch_id="batch_test",
                    output_dir=root / "parsed",
                )


if __name__ == "__main__":
    unittest.main()
