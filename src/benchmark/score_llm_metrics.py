"""Parse, audit and optionally publish OpenAI Batch LLM-judge scores.

``test`` mode only writes local diagnostics. ``full`` mode accepts only the
frozen mini judge, applies the frozen failure-penalty policy, replaces the
corresponding Hub ``judge`` split and reloads the exact output revision for an
integrity audit.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset, load_dataset
from huggingface_hub import HfApi

try:
    from .judge_schema import (
        SCHEMAS,
        validate_judge_result,
        validate_judge_result_structure,
    )
except ImportError:
    from judge_schema import (
        SCHEMAS,
        validate_judge_result,
        validate_judge_result_structure,
    )


PARSER_VERSION = "vi_raft_llm_judge_ingest_v4"
OFFICIAL_JUDGE_MODEL = "gpt-4o-mini-2024-07-18"
FAILURE_SCORE_POLICY = "zero_quality_max_risk_v1"
DEFAULT_OUTPUT_DATASET_ID = "strongpear/vi_raft_scores_v2"
DEFAULT_OUTPUT_CONFIG = "judge"
MODEL_SNAPSHOT_SUFFIX = re.compile(r"-\d{4}-\d{2}-\d{2}$")
BATCH_ID_PATTERN = re.compile(r"(batch_[A-Za-z0-9]+)")
PAYLOAD_PATTERN = re.compile(
    r'<BEGIN_EVALUATION_DATA sha256="([0-9a-f]{64})">\n(.*)\n'
    r"</END_EVALUATION_DATA>\Z",
    flags=re.DOTALL,
)

CONTEXT_FIELDS = tuple(SCHEMAS["context"]["properties"])
ANSWER_FIELDS = tuple(SCHEMAS["answer"]["properties"])
ANSWER_METRICS = (
    "correctness",
    "completeness",
    "answer_relevance",
    "faithfulness",
    "noise_resistance",
    "domain_risk",
)
POSITIVE_ANSWER_METRICS = tuple(
    metric for metric in ANSWER_METRICS if metric != "domain_risk"
)


class JudgeRowError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["test", "full"], default="test")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--submitted-jsonl", required=True)
    parser.add_argument("--batch-output-jsonl", required=True)
    parser.add_argument("--batch-error-jsonl", default=None)
    parser.add_argument("--batch-id", default=None)
    parser.add_argument("--model-override-audit", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--output-dataset-id", default=DEFAULT_OUTPUT_DATASET_ID)
    parser.add_argument("--output-config", default=DEFAULT_OUTPUT_CONFIG)
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--max-shard-size", default="500MB")
    return parser.parse_args()


def stable_json(value: Any, *, indent: int | None = None) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":") if indent is None else None,
        indent=indent,
    )


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def stable_json_hash(value: Any) -> str:
    return sha256_text(stable_json(value))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy {label}: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                raise ValueError(f"{label} dòng {line_number} rỗng.")
            try:
                row = json.loads(raw_line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{label} dòng {line_number} không phải JSON hợp lệ: {error}"
                ) from error
            if not isinstance(row, dict):
                raise ValueError(f"{label} dòng {line_number} không phải object.")
            rows.append(row)
    return rows


def index_unique(
    rows: Sequence[Mapping[str, Any]], label: str
) -> dict[str, Mapping[str, Any]]:
    indexed: dict[str, Mapping[str, Any]] = {}
    for line_number, row in enumerate(rows, start=1):
        custom_id = row.get("custom_id")
        if not isinstance(custom_id, str) or not custom_id:
            raise ValueError(f"{label} dòng {line_number} thiếu custom_id.")
        if custom_id in indexed:
            raise ValueError(f"{label} lặp custom_id: {custom_id}")
        indexed[custom_id] = row
    return indexed


def parse_request_payload(request: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    try:
        messages = request["body"]["messages"]
        user_message = messages[1]
        if [message["role"] for message in messages] != ["system", "user"]:
            raise KeyError("roles")
        content = user_message["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("Batch request có messages/roles không hợp lệ.") from error
    if not isinstance(content, str):
        raise ValueError("User message của Batch request phải là string.")
    match = PAYLOAD_PATTERN.search(content)
    if match is None:
        raise ValueError("Không parse được evaluation payload delimiter.")
    declared_hash, payload_json = match.groups()
    try:
        payload = json.loads(payload_json)
    except json.JSONDecodeError as error:
        raise ValueError("Evaluation payload bên trong request không phải JSON.") from error
    if not isinstance(payload, dict):
        raise ValueError("Evaluation payload phải là object.")
    actual_hash = stable_json_hash(payload)
    if actual_hash != declared_hash:
        raise ValueError("Evaluation payload hash không khớp delimiter.")
    return payload, actual_hash


def returned_model_matches(submitted_model: str, returned_model: str) -> bool:
    if submitted_model == returned_model:
        return True
    if MODEL_SNAPSHOT_SUFFIX.search(submitted_model):
        return False
    return bool(re.fullmatch(re.escape(submitted_model) + r"-\d{4}-\d{2}-\d{2}", returned_model))


def validate_model_override_audit(
    audit_path: Path,
    original_jsonl: Path,
    submitted_jsonl: Path,
    source_model: str,
    target_model: str,
    request_count: int,
) -> dict[str, Any]:
    if not audit_path.is_file():
        raise ValueError(
            "Submitted model khác manifest nhưng thiếu model-override audit sidecar."
        )
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    expected = {
        "eligible_for_official_benchmark": False,
        "changed_field": "body.model",
        "source_model": source_model,
        "target_model": target_model,
        "request_count": request_count,
        "unique_custom_ids": request_count,
        "input_sha256": sha256_file(original_jsonl),
        "output_sha256": sha256_file(submitted_jsonl),
    }
    mismatches = {
        key: {"expected": value, "actual": audit.get(key)}
        for key, value in expected.items()
        if audit.get(key) != value
    }
    if mismatches:
        raise ValueError(f"Model-override audit không khớp: {mismatches}")
    return audit


def validate_request_bundle(
    run_dir: Path,
    submitted_jsonl: Path,
    model_override_audit: Path | None,
) -> dict[str, Any]:
    run_manifest_path = run_dir / "request_manifest.json"
    parquet_path = run_dir / "request_manifest.parquet"
    if not run_manifest_path.is_file() or not parquet_path.is_file():
        raise FileNotFoundError("Run directory thiếu request_manifest.json/parquet.")
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    run_mode = run_manifest.get("mode")
    if run_mode not in {"test", "full"}:
        raise ValueError(f"Run manifest mode không hỗ trợ: {run_mode!r}.")
    manifest_rows = pq.read_table(parquet_path).to_pylist()
    manifest_by_id = index_unique(manifest_rows, "request manifest")

    original_name = run_manifest["artifacts"]["request_jsonl"]
    original_jsonl = run_dir / original_name
    if sha256_file(original_jsonl) != run_manifest["artifacts"]["request_jsonl_sha256"]:
        raise ValueError("Original request JSONL SHA không khớp run manifest.")
    if stable_json_hash(manifest_rows) != run_manifest["artifacts"]["request_manifest_rows_sha256"]:
        raise ValueError("Parquet request manifest rows hash không khớp.")

    original_rows = read_jsonl(original_jsonl, "original request JSONL")
    submitted_rows = read_jsonl(submitted_jsonl, "submitted request JSONL")
    original_by_id = index_unique(original_rows, "original request JSONL")
    submitted_by_id = index_unique(submitted_rows, "submitted request JSONL")
    expected_ids = set(manifest_by_id)
    if set(original_by_id) != expected_ids or set(submitted_by_id) != expected_ids:
        raise ValueError("Request manifest/original/submitted custom_id membership không khớp.")

    source_models: set[str] = set()
    submitted_models: set[str] = set()
    payload_by_id: dict[str, dict[str, Any]] = {}
    for custom_id, manifest_row in manifest_by_id.items():
        original = original_by_id[custom_id]
        submitted = submitted_by_id[custom_id]
        if stable_json_hash(original) != manifest_row["request_sha256"]:
            raise ValueError(f"Original request hash sai: {custom_id}")
        original_model = original.get("body", {}).get("model")
        submitted_model = submitted.get("body", {}).get("model")
        if not isinstance(original_model, str) or not isinstance(submitted_model, str):
            raise ValueError(f"Request thiếu model string: {custom_id}")
        source_models.add(original_model)
        submitted_models.add(submitted_model)
        expected_submitted = copy.deepcopy(original)
        expected_submitted["body"]["model"] = submitted_model
        if submitted != expected_submitted:
            raise ValueError(
                f"Submitted request thay đổi field ngoài body.model: {custom_id}"
            )
        payload, payload_hash = parse_request_payload(submitted)
        if payload_hash != manifest_row["judge_input_sha256"]:
            raise ValueError(f"Submitted payload hash sai: {custom_id}")
        expected_task = (
            "context_sufficiency"
            if manifest_row["request_type"] == "context"
            else "answer_quality"
        )
        if payload.get("task") != expected_task:
            raise ValueError(f"Request task/type không khớp: {custom_id}")
        payload_by_id[custom_id] = payload

    if len(source_models) != 1 or len(submitted_models) != 1:
        raise ValueError("Original/submitted JSONL phải dùng đúng một model.")
    source_model = next(iter(source_models))
    submitted_model = next(iter(submitted_models))
    manifest_models = {row["judge_model_requested"] for row in manifest_rows}
    if manifest_models != {source_model}:
        raise ValueError("Manifest requested model không khớp original JSONL.")

    override_audit: dict[str, Any] | None = None
    if submitted_model != source_model:
        if model_override_audit is None:
            candidate = submitted_jsonl.with_suffix(".audit.json")
            model_override_audit = candidate if candidate.exists() else None
        if model_override_audit is None:
            raise ValueError("Model override cần audit sidecar.")
        override_audit = validate_model_override_audit(
            model_override_audit,
            original_jsonl,
            submitted_jsonl,
            source_model,
            submitted_model,
            len(manifest_rows),
        )

    if run_mode == "full":
        if source_model != OFFICIAL_JUDGE_MODEL:
            raise ValueError(
                "Full judge run phải dùng exact frozen model "
                f"{OFFICIAL_JUDGE_MODEL}, nhận {source_model}."
            )
        if submitted_model != source_model:
            raise ValueError("Full judge run không cho phép model override.")

    return {
        "run_manifest": run_manifest,
        "manifest_rows": manifest_rows,
        "manifest_by_id": manifest_by_id,
        "submitted_by_id": submitted_by_id,
        "payload_by_id": payload_by_id,
        "source_model": source_model,
        "submitted_model": submitted_model,
        "model_override": submitted_model != source_model,
        "model_override_audit": override_audit,
        "mode": run_mode,
        "original_jsonl": original_jsonl,
        "submitted_jsonl": submitted_jsonl,
    }


def validate_document_ids(
    result: Mapping[str, Any], request_type: str, payload: Mapping[str, Any]
) -> None:
    visible_ids = {
        document["document_id"] for document in payload.get("visible_documents", [])
    }
    if request_type == "context":
        supporting = set(result["supporting_document_ids"])
        misleading = set(result["conflicting_or_misleading_document_ids"])
        returned_ids = supporting | misleading
        if supporting & misleading:
            raise JudgeRowError(
                "overlapping_document_roles",
                "Một document không được vừa supporting vừa misleading.",
            )
    else:
        returned_ids = set(result["misled_by_document_ids"])
    unknown = returned_ids - visible_ids
    if unknown:
        raise JudgeRowError(
            "unknown_document_id",
            f"Judge trả document ID ngoài visible context: {sorted(unknown)}",
        )


def _response_failure(
    code: str,
    message: str,
    *,
    returned_model: str | None = None,
    finish_reason: str | None = None,
    raw_content: str | None = None,
    response_body: Mapping[str, Any] | None = None,
    parsed_result: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "judge_status": "failed",
        "judge_error_code": code,
        "judge_error": message,
        "judge_model_returned": returned_model,
        "finish_reason": finish_reason,
        "raw_judge_json": raw_content,
        "response_body": response_body,
        "parsed_result": dict(parsed_result) if parsed_result is not None else None,
    }


def parse_batch_response(
    batch_row: Mapping[str, Any],
    request_type: str,
    payload: Mapping[str, Any],
    submitted_model: str,
) -> dict[str, Any]:
    top_error = batch_row.get("error")
    response = batch_row.get("response")
    if top_error is not None:
        return _response_failure(
            "batch_request_error", stable_json(top_error), response_body=response
        )
    if not isinstance(response, Mapping):
        return _response_failure("missing_response", "Batch row thiếu response object.")
    status_code = response.get("status_code")
    body = response.get("body")
    if status_code != 200 or not isinstance(body, Mapping):
        return _response_failure(
            "http_error",
            f"HTTP status={status_code}; body/error không hợp lệ.",
            response_body=body if isinstance(body, Mapping) else None,
        )
    returned_model = body.get("model")
    if not isinstance(returned_model, str) or not returned_model_matches(
        submitted_model, returned_model
    ):
        return _response_failure(
            "returned_model_mismatch",
            f"Submitted={submitted_model!r}, returned={returned_model!r}.",
            returned_model=returned_model if isinstance(returned_model, str) else None,
            response_body=body,
        )
    choices = body.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        return _response_failure(
            "invalid_choices",
            "Response phải có đúng một choice.",
            returned_model=returned_model,
            response_body=body,
        )
    choice = choices[0]
    finish_reason = choice.get("finish_reason")
    message = choice.get("message")
    if not isinstance(message, Mapping):
        return _response_failure(
            "invalid_message",
            "Choice thiếu message object.",
            returned_model=returned_model,
            finish_reason=finish_reason,
            response_body=body,
        )
    raw_content = message.get("content")
    if message.get("refusal") is not None:
        return _response_failure(
            "judge_refusal",
            str(message["refusal"]),
            returned_model=returned_model,
            finish_reason=finish_reason,
            raw_content=raw_content if isinstance(raw_content, str) else None,
            response_body=body,
        )
    if finish_reason != "stop":
        return _response_failure(
            f"finish_reason_{finish_reason}",
            f"Judge kết thúc với finish_reason={finish_reason!r}.",
            returned_model=returned_model,
            finish_reason=finish_reason,
            raw_content=raw_content if isinstance(raw_content, str) else None,
            response_body=body,
        )
    if not isinstance(raw_content, str) or not raw_content.strip():
        return _response_failure(
            "empty_content",
            "Judge response content rỗng.",
            returned_model=returned_model,
            finish_reason=finish_reason,
            response_body=body,
        )
    try:
        result = json.loads(raw_content)
    except json.JSONDecodeError as error:
        return _response_failure(
            "invalid_judge_json",
            f"Không parse được judge JSON: {error}",
            returned_model=returned_model,
            finish_reason=finish_reason,
            raw_content=raw_content,
            response_body=body,
        )
    if not isinstance(result, dict):
        return _response_failure(
            "invalid_judge_json_type",
            "Judge JSON phải là object.",
            returned_model=returned_model,
            finish_reason=finish_reason,
            raw_content=raw_content,
            response_body=body,
        )
    try:
        validate_judge_result_structure(result, request_type)
    except ValueError as error:
        return _response_failure(
            "schema_structure_error",
            str(error),
            returned_model=returned_model,
            finish_reason=finish_reason,
            raw_content=raw_content,
            response_body=body,
        )
    try:
        validate_judge_result(result, request_type)
        validate_document_ids(result, request_type, payload)
    except (ValueError, JudgeRowError) as error:
        code = error.code if isinstance(error, JudgeRowError) else "schema_validation_error"
        return _response_failure(
            code,
            str(error),
            returned_model=returned_model,
            finish_reason=finish_reason,
            raw_content=raw_content,
            response_body=body,
            parsed_result=result,
        )
    return {
        "judge_status": "completed",
        "judge_error_code": None,
        "judge_error": None,
        "judge_model_returned": returned_model,
        "finish_reason": finish_reason,
        "raw_judge_json": raw_content,
        "response_body": body,
        "parsed_result": result,
    }


def _bounded_score(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value <= 5
    )


def answer_metric_usable(result: Mapping[str, Any] | None, metric: str) -> bool:
    """Đánh dấu metric dùng được trong effective-score aggregation.

    Response hợp lệ dùng score judge; response lỗi dùng failure penalty đã
    được ghi rõ trong row. ``judge_status`` vẫn bảo toàn trạng thái raw để audit.
    """

    if result is None or metric not in ANSWER_METRICS:
        return False
    value = result.get(metric)
    if metric in {"faithfulness", "noise_resistance"}:
        return result.get(f"{metric}_applicable") is True and _bounded_score(value)
    return _bounded_score(value)


def apply_failure_score_penalty(
    result_row: dict[str, Any], request_type: str, parsed: Mapping[str, Any]
) -> bool:
    """Áp dụng penalty xác định trước cho response judge không hợp lệ.

    Các metric chất lượng dùng 0 (tệ nhất). ``domain_risk`` là metric đảo
    chiều nên dùng 5 (rủi ro cao nhất), tránh vô tình thưởng cho failure.
    Raw response và error metadata vẫn được giữ nguyên để audit.
    """

    if parsed["judge_status"] == "completed":
        result_row["failure_penalty_applied"] = False
        result_row["failure_score_policy"] = None
        return False

    result_row["failure_penalty_applied"] = True
    result_row["failure_score_policy"] = FAILURE_SCORE_POLICY
    if request_type == "answer":
        for metric in POSITIVE_ANSWER_METRICS:
            result_row[metric] = 0
        result_row["domain_risk"] = 5
        result_row["faithfulness_applicable"] = True
        result_row["noise_resistance_applicable"] = True
    else:
        result_row["context_sufficiency_score"] = 0
        result_row["context_sufficiency"] = "uncertain"
    return True


def response_provenance(
    batch_row: Mapping[str, Any], parsed: Mapping[str, Any]
) -> dict[str, Any]:
    response = batch_row.get("response")
    response = response if isinstance(response, Mapping) else {}
    body = parsed.get("response_body")
    body = body if isinstance(body, Mapping) else {}
    usage = body.get("usage")
    usage = usage if isinstance(usage, Mapping) else {}
    merge = batch_row.get("_vi_raft_merge")
    merge = merge if isinstance(merge, Mapping) else {}
    return {
        "batch_response_id": batch_row.get("id"),
        "openai_request_id": response.get("request_id"),
        "http_status": response.get("status_code"),
        "judge_model_returned": parsed.get("judge_model_returned"),
        "openai_system_fingerprint": body.get("system_fingerprint"),
        "openai_service_tier": body.get("service_tier"),
        "openai_created": body.get("created"),
        "finish_reason": parsed.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "source_openai_batch_id": merge.get("source_batch_id"),
        "batch_shard_index": merge.get("batch_shard_index"),
        "batch_result_source_filename": merge.get("source_filename"),
        "batch_result_source_sha256": merge.get("source_sha256"),
        "batch_merge_version": merge.get("merge_version"),
        "raw_judge_json": parsed.get("raw_judge_json"),
        "raw_batch_error_json": (
            stable_json(batch_row["error"]) if batch_row.get("error") is not None else None
        ),
    }


def materialize_results(
    bundle: Mapping[str, Any],
    batch_rows_by_id: Mapping[str, Mapping[str, Any]],
    batch_sources: Mapping[str, str],
    batch_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    context_rows: list[dict[str, Any]] = []
    answer_rows: list[dict[str, Any]] = []
    failed_rows: list[dict[str, Any]] = []
    repair_requests: list[dict[str, Any]] = []

    official_eligible = bundle["mode"] == "full" and not bundle["model_override"]
    for manifest_row in sorted(bundle["manifest_rows"], key=lambda row: row["request_index"]):
        custom_id = manifest_row["custom_id"]
        batch_row = batch_rows_by_id[custom_id]
        request_type = manifest_row["request_type"]
        parsed = parse_batch_response(
            batch_row,
            request_type,
            bundle["payload_by_id"][custom_id],
            bundle["submitted_model"],
        )
        score_fields = CONTEXT_FIELDS if request_type == "context" else ANSWER_FIELDS
        result_row = dict(manifest_row)
        result_row.update({field: None for field in score_fields})
        result_row.update(
            {
                "openai_batch_id": batch_id,
                "batch_result_source": batch_sources[custom_id],
                "judge_model_manifest": bundle["source_model"],
                "judge_model_submitted": bundle["submitted_model"],
                "test_model_override": bundle["model_override"],
                "eligible_for_official_benchmark": official_eligible,
                "judge_status": parsed["judge_status"],
                "judge_error_code": parsed["judge_error_code"],
                "judge_error": parsed["judge_error"],
                "parser_version": PARSER_VERSION,
            }
        )
        result_row.update(response_provenance(batch_row, parsed))
        if parsed["parsed_result"] is not None:
            result_row.update(parsed["parsed_result"])
        result_row["judge_output_structure_valid"] = parsed["parsed_result"] is not None
        result_row["strict_judge_valid"] = parsed["judge_status"] == "completed"
        apply_failure_score_penalty(result_row, request_type, parsed)
        if request_type == "answer":
            for metric in ANSWER_METRICS:
                result_row[f"diagnostic_{metric}_usable"] = answer_metric_usable(
                    result_row, metric
                )
            result_row["diagnostic_partial_score"] = (
                parsed["judge_status"] != "completed"
                and any(
                    result_row[f"diagnostic_{metric}_usable"]
                    for metric in ANSWER_METRICS
                )
            )
        else:
            result_row["diagnostic_context_sufficiency_score_usable"] = (
                _bounded_score(result_row.get("context_sufficiency_score"))
            )
            result_row["diagnostic_partial_score"] = (
                parsed["judge_status"] != "completed"
                and result_row["diagnostic_context_sufficiency_score_usable"]
            )
        if parsed["judge_status"] != "completed":
            failed_rows.append(
                {
                    "custom_id": custom_id,
                    "request_type": request_type,
                    "benchmark_id": manifest_row["benchmark_id"],
                    "prediction_id": manifest_row["prediction_id"],
                    "evaluation_view": manifest_row["evaluation_view"],
                    "model_key": manifest_row["model_key"],
                    "judge_error_code": parsed["judge_error_code"],
                    "judge_error": parsed["judge_error"],
                    "finish_reason": parsed["finish_reason"],
                    "raw_judge_json": parsed["raw_judge_json"],
                    "openai_batch_id": batch_id,
                    "source_openai_batch_id": result_row[
                        "source_openai_batch_id"
                    ],
                    "batch_shard_index": result_row["batch_shard_index"],
                    "judge_output_structure_valid": result_row[
                        "judge_output_structure_valid"
                    ],
                    "diagnostic_partial_score": result_row[
                        "diagnostic_partial_score"
                    ],
                    "failure_penalty_applied": result_row[
                        "failure_penalty_applied"
                    ],
                    "failure_score_policy": result_row["failure_score_policy"],
                }
            )
        if request_type == "context":
            context_rows.append(result_row)
        else:
            answer_rows.append(result_row)

    context_by_key = {
        (row["benchmark_id"], row["evaluation_view"]): row for row in context_rows
    }
    if len(context_by_key) != len(context_rows):
        raise ValueError("Context result key bị trùng.")
    for row in answer_rows:
        key = (row["benchmark_id"], row["evaluation_view"])
        context = context_by_key.get(key)
        if context is None:
            raise ValueError(f"Answer không tìm thấy context result: {key}")
        row.update(
            {
                "context_request_custom_id": context["custom_id"],
                "context_judge_status": context["judge_status"],
                "context_sufficiency": context["context_sufficiency"],
                "context_sufficiency_score": context["context_sufficiency_score"],
                "context_supporting_document_ids": context["supporting_document_ids"],
                "context_conflicting_or_misleading_document_ids": context[
                    "conflicting_or_misleading_document_ids"
                ],
                "context_missing_information": context["missing_information"],
                "context_sufficiency_reason": context["short_reason"],
            }
        )
    return context_rows, answer_rows, failed_rows, repair_requests


def write_parquet(rows: Sequence[Mapping[str, Any]], path: Path, empty_kind: str) -> None:
    if rows:
        table = pa.Table.from_pylist(list(rows))
    else:
        columns = {
            "custom_id": pa.array([], type=pa.string()),
            "request_type": pa.array([], type=pa.string()),
            "judge_status": pa.array([], type=pa.string()),
        }
        if empty_kind == "failure":
            columns["judge_error_code"] = pa.array([], type=pa.string())
        table = pa.table(columns)
    pq.write_table(table, path, compression="zstd")


def _mean_or_none(values: Sequence[int | float]) -> float | None:
    return mean(values) if values else None


def summarize_answer_metrics(
    answer_rows: Sequence[Mapping[str, Any]],
    group_fields: Sequence[str] = (),
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for row in answer_rows:
        key = tuple(row.get(field) for field in group_fields)
        grouped.setdefault(key, []).append(row)

    output: list[dict[str, Any]] = []
    for key, rows in grouped.items():
        prefix = dict(zip(group_fields, key))
        for metric in ANSWER_METRICS:
            strict_values = [
                row[metric]
                for row in rows
                if row.get("strict_judge_valid")
                and row.get(f"diagnostic_{metric}_usable")
            ]
            diagnostic_values = [
                row[metric]
                for row in rows
                if row.get(f"diagnostic_{metric}_usable")
            ]
            output.append(
                {
                    **prefix,
                    "metric": metric,
                    "rows_total": len(rows),
                    "strict_n": len(strict_values),
                    "strict_mean": _mean_or_none(strict_values),
                    "diagnostic_n": len(diagnostic_values),
                    "diagnostic_mean": _mean_or_none(diagnostic_values),
                    "salvaged_n": len(diagnostic_values) - len(strict_values),
                    "excluded_or_na_n": len(rows) - len(diagnostic_values),
                }
            )
    return output


def summarize_context_metrics(
    context_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in context_rows:
        grouped.setdefault(str(row["evaluation_view"]), []).append(row)
    output: list[dict[str, Any]] = []
    for view, rows in sorted(grouped.items()):
        strict_values = [
            row["context_sufficiency_score"]
            for row in rows
            if row.get("strict_judge_valid")
            and row.get("diagnostic_context_sufficiency_score_usable")
        ]
        diagnostic_values = [
            row["context_sufficiency_score"]
            for row in rows
            if row.get("diagnostic_context_sufficiency_score_usable")
        ]
        output.append(
            {
                "evaluation_view": view,
                "metric": "context_sufficiency_score",
                "rows_total": len(rows),
                "strict_n": len(strict_values),
                "strict_mean": _mean_or_none(strict_values),
                "diagnostic_n": len(diagnostic_values),
                "diagnostic_mean": _mean_or_none(diagnostic_values),
                "salvaged_n": len(diagnostic_values) - len(strict_values),
                "excluded_or_na_n": len(rows) - len(diagnostic_values),
            }
        )
    return output


def summary_means(
    summary_rows: Sequence[Mapping[str, Any]], mean_field: str
) -> dict[str, float | None]:
    return {
        str(row["metric"]): row.get(mean_field)
        for row in summary_rows
        if not any(
            field in row for field in ("model_key", "evaluation_view")
        )
    }


def result_preview(
    report: Mapping[str, Any], failed_rows: Sequence[Mapping[str, Any]]
) -> str:
    lines = [
        "# LLM judge Batch ingest",
        "",
        f"- Status: `{report['status']}`",
        f"- Batch: `{report['openai_batch_id']}`",
        f"- Submitted model: `{report['models']['submitted']}`",
        f"- Returned models: `{', '.join(report['models']['returned'])}`",
        f"- Requests: `{report['counts']['batch_rows']}`",
        f"- Completed judge rows: `{report['counts']['completed_judge_rows']}`",
        f"- Failed/penalized rows: `{report['counts']['failed_judge_rows']}`",
        "- Eligible for official benchmark: "
        f"`{str(report['eligible_for_official_benchmark']).lower()}`",
        "",
        "## Answer metrics: strict raw và official effective",
        "",
        "| metric | strict mean | strict n | diagnostic mean | diagnostic n | salvaged |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in report["answer_metric_summary"]:
        strict = "N/A" if row["strict_mean"] is None else f"{row['strict_mean']:.4f}"
        diagnostic = (
            "N/A"
            if row["diagnostic_mean"] is None
            else f"{row['diagnostic_mean']:.4f}"
        )
        lines.append(
            f"| `{row['metric']}` | {strict} | {row['strict_n']} | "
            f"{diagnostic} | {row['diagnostic_n']} | {row['salvaged_n']} |"
        )
    lines.extend(
        [
            "",
            "> Official effective dùng failure penalty cố định: các metric chất "
            "lượng = 0, domain_risk = 5. Strict raw chỉ dùng để audit response "
            "judge hợp lệ nguyên bản.",
        ]
    )
    lines.extend(["", "## Failures", ""])
    if not failed_rows:
        lines.append("Không có failure.")
    else:
        lines.extend(
            [
                "| custom_id | type | prediction_id | error |",
                "|---|---|---|---|",
            ]
        )
        for row in failed_rows:
            lines.append(
                f"| `{row['custom_id']}` | {row['request_type']} | "
                f"`{row['prediction_id'] or ''}` | `{row['judge_error_code']}` |"
            )
    return "\n".join(lines) + "\n"


def infer_batch_id(batch_output_jsonl: Path, explicit_batch_id: str | None) -> str:
    if explicit_batch_id:
        if not BATCH_ID_PATTERN.fullmatch(explicit_batch_id):
            raise ValueError("--batch-id không đúng format batch_...")
        return explicit_batch_id
    match = BATCH_ID_PATTERN.search(batch_output_jsonl.name)
    if match is None:
        raise ValueError("Không suy ra batch ID từ filename; hãy truyền --batch-id.")
    return match.group(1)


def validate_merge_sidecar(
    batch_output_jsonl: Path,
    batch_error_jsonl: Path | None,
    batch_id: str,
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    has_merge_metadata = any(
        isinstance(row.get("_vi_raft_merge"), Mapping) for row in rows
    )
    sidecar_path = batch_output_jsonl.parent / "batch_merge_manifest.json"
    if not has_merge_metadata:
        if sidecar_path.exists():
            raise ValueError("Có merge sidecar nhưng Batch rows thiếu _vi_raft_merge.")
        return None
    if not all(isinstance(row.get("_vi_raft_merge"), Mapping) for row in rows):
        raise ValueError("Merged Batch rows có metadata không đồng nhất.")
    if not sidecar_path.is_file():
        raise ValueError("Merged Batch output thiếu batch_merge_manifest.json.")
    manifest = json.loads(sidecar_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "PASS" or manifest.get("logical_batch_id") != batch_id:
        raise ValueError("Batch merge manifest status/logical_batch_id không khớp.")
    artifacts = manifest.get("artifacts", {})
    expected_output = artifacts.get("merged_output_jsonl")
    if expected_output != batch_output_jsonl.name or artifacts.get(
        "merged_output_jsonl_sha256"
    ) != sha256_file(batch_output_jsonl):
        raise ValueError("Merged output filename/hash không khớp sidecar.")
    expected_error = artifacts.get("merged_error_jsonl")
    if expected_error is None:
        if batch_error_jsonl is not None:
            raise ValueError("Merge manifest không khai báo merged error JSONL.")
    elif batch_error_jsonl is None:
        raise ValueError("Cần truyền merged error JSONL được khai báo trong sidecar.")
    elif expected_error != batch_error_jsonl.name or artifacts.get(
        "merged_error_jsonl_sha256"
    ) != sha256_file(batch_error_jsonl):
        raise ValueError("Merged error filename/hash không khớp sidecar.")
    returned_source_ids = sorted(
        {
            str(row["_vi_raft_merge"].get("source_batch_id"))
            for row in rows
        }
    )
    if returned_source_ids != sorted(manifest.get("source_openai_batch_ids", [])):
        raise ValueError("Source OpenAI Batch IDs không khớp merge sidecar.")
    return manifest


def ingest_batch(
    *,
    run_dir: Path,
    submitted_jsonl: Path,
    batch_output_jsonl: Path,
    batch_error_jsonl: Path | None = None,
    batch_id: str | None = None,
    model_override_audit: Path | None = None,
    output_dir: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    run_dir = run_dir.resolve()
    submitted_jsonl = submitted_jsonl.resolve()
    batch_output_jsonl = batch_output_jsonl.resolve()
    if batch_error_jsonl is not None:
        batch_error_jsonl = batch_error_jsonl.resolve()
    bundle = validate_request_bundle(run_dir, submitted_jsonl, model_override_audit)
    batch_id = infer_batch_id(batch_output_jsonl, batch_id)

    output_rows = read_jsonl(batch_output_jsonl, "Batch output JSONL")
    error_rows = (
        read_jsonl(batch_error_jsonl, "Batch error JSONL")
        if batch_error_jsonl is not None
        else []
    )
    merge_manifest = validate_merge_sidecar(
        batch_output_jsonl,
        batch_error_jsonl,
        batch_id,
        output_rows + error_rows,
    )
    output_by_id = index_unique(output_rows, "Batch output JSONL")
    error_by_id = index_unique(error_rows, "Batch error JSONL")
    overlap = set(output_by_id) & set(error_by_id)
    if overlap:
        raise ValueError(f"custom_id xuất hiện ở cả output và error: {sorted(overlap)[:3]}")
    all_batch_ids = set(output_by_id) | set(error_by_id)
    expected_ids = set(bundle["manifest_by_id"])
    unknown = all_batch_ids - expected_ids
    missing = expected_ids - all_batch_ids
    if unknown or missing:
        raise ValueError(
            f"Batch result membership sai: unknown={sorted(unknown)[:3]}, "
            f"missing={sorted(missing)[:3]}."
        )
    batch_rows_by_id = {**output_by_id, **error_by_id}
    batch_sources = {
        **{custom_id: "output" for custom_id in output_by_id},
        **{custom_id: "error" for custom_id in error_by_id},
    }
    context_rows, answer_rows, failed_rows, repair_requests = materialize_results(
        bundle, batch_rows_by_id, batch_sources, batch_id
    )
    answer_metric_summary = summarize_answer_metrics(answer_rows)
    model_metric_summary = summarize_answer_metrics(
        answer_rows,
        group_fields=(
            "model_key",
            "scenario_id",
            "checkpoint_role",
            "evaluation_view",
        ),
    )
    context_metric_summary = summarize_context_metrics(context_rows)

    returned_models = sorted(
        {
            row["judge_model_returned"]
            for row in context_rows + answer_rows
            if row.get("judge_model_returned")
        }
    )
    prompt_tokens = sum(row.get("prompt_tokens") or 0 for row in context_rows + answer_rows)
    completion_tokens = sum(
        row.get("completion_tokens") or 0 for row in context_rows + answer_rows
    )
    total_tokens = sum(row.get("total_tokens") or 0 for row in context_rows + answer_rows)
    source_openai_batch_ids = sorted(
        {
            str(row["source_openai_batch_id"])
            for row in context_rows + answer_rows
            if row.get("source_openai_batch_id")
        }
    )
    failure_codes = dict(sorted(Counter(row["judge_error_code"] for row in failed_rows).items()))
    diagnostic_partial_rows = sum(
        bool(row.get("diagnostic_partial_score"))
        for row in context_rows + answer_rows
    )
    penalized_failure_rows = sum(
        bool(row.get("failure_penalty_applied"))
        for row in context_rows + answer_rows
    )
    official_eligible = (
        bundle["mode"] == "full"
        and not bundle["model_override"]
        and penalized_failure_rows == len(failed_rows)
    )
    report = {
        "status": "PASS" if not failed_rows else "PASS_WITH_FAILURE_PENALTY",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "parser_version": PARSER_VERSION,
        "mode": bundle["mode"],
        "openai_batch_id": batch_id,
        "source_openai_batch_ids": source_openai_batch_ids,
        "sharded_batch_merge": bool(source_openai_batch_ids),
        "eligible_for_official_benchmark": official_eligible,
        "failure_score_policy": FAILURE_SCORE_POLICY,
        "hub_pushed": False,
        "counts": {
            "manifest_rows": len(bundle["manifest_rows"]),
            "batch_rows": len(batch_rows_by_id),
            "output_rows": len(output_rows),
            "error_rows": len(error_rows),
            "context_rows": len(context_rows),
            "answer_rows": len(answer_rows),
            "completed_judge_rows": len(context_rows) + len(answer_rows) - len(failed_rows),
            "failed_judge_rows": len(failed_rows),
            "penalized_failure_rows": penalized_failure_rows,
            "diagnostic_partial_rows": diagnostic_partial_rows,
            "unusable_failed_rows": len(failed_rows) - diagnostic_partial_rows,
            "repair_request_rows": len(repair_requests),
        },
        "failure_codes": failure_codes,
        "models": {
            "official_manifest": bundle["source_model"],
            "submitted": bundle["submitted_model"],
            "returned": returned_models,
            "test_override": bundle["model_override"],
        },
        "tokens": {
            "prompt": prompt_tokens,
            "completion": completion_tokens,
            "total": total_tokens,
        },
        "answer_metric_means_strict": summary_means(
            answer_metric_summary, "strict_mean"
        ),
        "answer_metric_means_diagnostic": summary_means(
            answer_metric_summary, "diagnostic_mean"
        ),
        "answer_metric_summary": answer_metric_summary,
        "context_metric_summary": context_metric_summary,
        "hashes": {
            "submitted_jsonl_sha256": sha256_file(submitted_jsonl),
            "batch_output_jsonl_sha256": sha256_file(batch_output_jsonl),
            "batch_error_jsonl_sha256": (
                sha256_file(batch_error_jsonl) if batch_error_jsonl is not None else None
            ),
            "batch_merge_manifest_sha256": (
                sha256_file(batch_output_jsonl.parent / "batch_merge_manifest.json")
                if merge_manifest is not None
                else None
            ),
        },
        "batch_merge_manifest": merge_manifest,
        "source_run_manifest": bundle["run_manifest"],
    }

    if output_dir is None:
        output_dir = run_dir / f"parsed_{batch_id}"
    output_dir = output_dir.resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(exist_ok=False)
    context_path = output_dir / "context_judge_results.parquet"
    answer_path = output_dir / "answer_judge_results.parquet"
    failed_path = output_dir / "failed_requests.parquet"
    answer_summary_path = output_dir / "answer_metric_summary.parquet"
    model_summary_path = output_dir / "model_metric_summary.parquet"
    context_summary_path = output_dir / "context_metric_summary.parquet"
    repair_path = output_dir / "repair_requests.jsonl"
    report_path = output_dir / "ingest_report.json"
    preview_path = output_dir / "result_preview.md"
    write_parquet(context_rows, context_path, "context")
    write_parquet(answer_rows, answer_path, "answer")
    write_parquet(failed_rows, failed_path, "failure")
    write_parquet(answer_metric_summary, answer_summary_path, "summary")
    write_parquet(model_metric_summary, model_summary_path, "summary")
    write_parquet(context_metric_summary, context_summary_path, "summary")
    with repair_path.open("w", encoding="utf-8", newline="\n") as handle:
        for request in repair_requests:
            handle.write(stable_json(request) + "\n")
    report["artifacts"] = {
        "context_results": context_path.name,
        "answer_results": answer_path.name,
        "failed_requests": failed_path.name,
        "answer_metric_summary": answer_summary_path.name,
        "model_metric_summary": model_summary_path.name,
        "context_metric_summary": context_summary_path.name,
        "repair_requests": repair_path.name,
        "ingest_report": report_path.name,
        "result_preview": preview_path.name,
    }
    report_path.write_text(stable_json(report, indent=2) + "\n", encoding="utf-8")
    preview_path.write_text(result_preview(report, failed_rows), encoding="utf-8")

    if pq.read_table(context_path).num_rows != len(context_rows):
        raise AssertionError("Context parquet reload row count sai.")
    if pq.read_table(answer_path).num_rows != len(answer_rows):
        raise AssertionError("Answer parquet reload row count sai.")
    if pq.read_table(failed_path).num_rows != len(failed_rows):
        raise AssertionError("Failed parquet reload row count sai.")
    if pq.read_table(model_summary_path).num_rows != len(model_metric_summary):
        raise AssertionError("Model metric summary reload row count sai.")
    return output_dir, report


def push_official_scores(
    output_dir: Path,
    report: dict[str, Any],
    args: argparse.Namespace,
    token: str,
) -> str:
    if report["mode"] != "full" or not report["eligible_for_official_benchmark"]:
        raise ValueError("Chỉ full run đủ failure-penalty coverage mới được push official scores.")
    if report["counts"]["penalized_failure_rows"] != report["counts"][
        "failed_judge_rows"
    ]:
        raise ValueError("Có failed judge row chưa được áp dụng failure penalty.")
    split = report["source_run_manifest"]["scope"]
    split_name = f"{split['domain']}_{split['subset']}"
    answer_path = output_dir / report["artifacts"]["answer_results"]
    scores = Dataset.from_parquet(str(answer_path))
    if not len(scores):
        raise ValueError("Official judge score dataset rỗng.")
    if not all(scores["eligible_for_official_benchmark"]):
        raise ValueError("Có judge row không đủ điều kiện official benchmark.")
    scores.push_to_hub(
        args.output_dataset_id,
        config_name=args.output_config,
        split=split_name,
        private=not args.public,
        token=token,
        commit_message=(
            f"Replace {split_name} with {len(scores)} official "
            f"{OFFICIAL_JUDGE_MODEL} judge rows"
        ),
        max_shard_size=args.max_shard_size,
    )
    api = HfApi(token=token)
    data_revision = api.dataset_info(args.output_dataset_id).sha
    run_id = report["source_run_manifest"]["run_id"]
    with tempfile.TemporaryDirectory(prefix="llm-judge-manifest-") as directory:
        manifest_path = Path(directory) / "manifest.json"
        manifest_path.write_text(
            stable_json(report, indent=2) + "\n", encoding="utf-8"
        )
        api.upload_file(
            path_or_fileobj=manifest_path,
            path_in_repo=f"runs/judge/{run_id}.json",
            repo_id=args.output_dataset_id,
            repo_type="dataset",
            token=token,
            parent_commit=data_revision,
            commit_message=f"Add official judge manifest for {split_name}",
        )
    final_revision = api.dataset_info(args.output_dataset_id).sha
    reloaded = load_dataset(
        args.output_dataset_id,
        args.output_config,
        split=split_name,
        revision=final_revision,
        token=token,
    )
    if set(reloaded["custom_id"]) != set(scores["custom_id"]):
        raise AssertionError("Post-push judge custom_id membership không khớp.")
    if len(reloaded) != len(scores):
        raise AssertionError("Post-push judge row count không khớp.")
    print(
        "Post-push official judge audit: PASS; "
        f"dataset={args.output_dataset_id}@{final_revision}; "
        f"config={args.output_config}; split={split_name}; rows={len(reloaded)}."
    )
    return final_revision


def main() -> None:
    args = parse_args()
    if args.push_to_hub and args.mode != "full":
        raise ValueError("--push-to-hub chỉ dùng cùng --mode full.")
    if args.mode == "full" and not args.push_to_hub:
        print("Full ingest dry-run: sẽ audit đầy đủ nhưng chưa ghi Hub.")
    output_dir, report = ingest_batch(
        run_dir=Path(args.run_dir),
        submitted_jsonl=Path(args.submitted_jsonl),
        batch_output_jsonl=Path(args.batch_output_jsonl),
        batch_error_jsonl=(Path(args.batch_error_jsonl) if args.batch_error_jsonl else None),
        batch_id=args.batch_id,
        model_override_audit=(
            Path(args.model_override_audit) if args.model_override_audit else None
        ),
        output_dir=Path(args.output_dir) if args.output_dir else None,
    )
    if report["mode"] != args.mode:
        raise ValueError(
            f"CLI mode={args.mode} không khớp run manifest mode={report['mode']}."
        )
    if args.push_to_hub:
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise ValueError("Thiếu HF_TOKEN để push official judge scores.")
        revision = push_official_scores(output_dir, report, args, token)
        report["hub_pushed"] = True
        report["output_dataset"] = {
            "dataset_id": args.output_dataset_id,
            "config": args.output_config,
            "revision": revision,
        }
        report_path = output_dir / "ingest_report.json"
        report_path.write_text(stable_json(report, indent=2) + "\n", encoding="utf-8")
    print(
        "LLM judge Batch ingest: "
        f"{report['status']}; requests={report['counts']['batch_rows']}; "
        f"completed={report['counts']['completed_judge_rows']}; "
        f"failed={report['counts']['failed_judge_rows']}; "
        f"official_benchmark={report['eligible_for_official_benchmark']}."
    )
    print(f"Artifacts: {output_dir}")


if __name__ == "__main__":
    main()
