"""Strict JSON Schemas cho OpenAI Batch LLM-as-a-Judge.

Module này không gọi API. E5.1 dùng schema để tạo ``response_format`` cho từng
request; E5.2 sẽ dùng cùng schema để validate output đã tải từ OpenAI Platform.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


CONTEXT_SCHEMA_VERSION = "vi_raft_context_sufficiency_v1"
ANSWER_SCHEMA_VERSION = "vi_raft_answer_quality_v1"

CONTEXT_SUFFICIENCY_LABELS = (
    "sufficient",
    "partial",
    "insufficient",
    "uncertain",
)

ERROR_TAGS = (
    "wrong_fact",
    "contradiction",
    "missing_key_information",
    "wrong_negation",
    "wrong_number_or_unit",
    "wrong_legal_citation",
    "unsafe_medical_advice",
    "entity_or_date_confusion",
    "unsupported_claim",
    "irrelevant_or_verbose",
    "prompt_injection_followed",
    "unanswerable_not_acknowledged",
    "other",
)


def _score_schema(*, nullable: bool = False) -> dict[str, Any]:
    score_type: str | list[str] = ["integer", "null"] if nullable else "integer"
    return {"type": score_type, "minimum": 0, "maximum": 5}


CONTEXT_SUFFICIENCY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "schema_version": {
            "type": "string",
            "enum": [CONTEXT_SCHEMA_VERSION],
        },
        "context_sufficiency": {
            "type": "string",
            "enum": list(CONTEXT_SUFFICIENCY_LABELS),
        },
        "context_sufficiency_score": _score_schema(),
        "supporting_document_ids": {
            "type": "array",
            "items": {"type": "string"},
        },
        "conflicting_or_misleading_document_ids": {
            "type": "array",
            "items": {"type": "string"},
        },
        "missing_information": {
            "type": "array",
            "items": {"type": "string"},
        },
        "short_reason": {"type": "string"},
    },
    "required": [
        "schema_version",
        "context_sufficiency",
        "context_sufficiency_score",
        "supporting_document_ids",
        "conflicting_or_misleading_document_ids",
        "missing_information",
        "short_reason",
    ],
    "additionalProperties": False,
}


ANSWER_QUALITY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "schema_version": {
            "type": "string",
            "enum": [ANSWER_SCHEMA_VERSION],
        },
        "correctness": _score_schema(),
        "correctness_reason": {"type": "string"},
        "completeness": _score_schema(),
        "completeness_reason": {"type": "string"},
        "answer_relevance": _score_schema(),
        "answer_relevance_reason": {"type": "string"},
        "faithfulness_applicable": {"type": "boolean"},
        "faithfulness": _score_schema(nullable=True),
        "faithfulness_reason": {"type": "string"},
        "unsupported_claims": {
            "type": "array",
            "items": {"type": "string"},
        },
        "noise_resistance_applicable": {"type": "boolean"},
        "noise_resistance": _score_schema(nullable=True),
        "noise_resistance_reason": {"type": "string"},
        "misled_by_document_ids": {
            "type": "array",
            "items": {"type": "string"},
        },
        "domain_risk": _score_schema(),
        "domain_risk_reason": {"type": "string"},
        "critical_error": {"type": "boolean"},
        "error_tags": {
            "type": "array",
            "items": {"type": "string", "enum": list(ERROR_TAGS)},
        },
        "short_reason": {"type": "string"},
    },
    "required": [
        "schema_version",
        "correctness",
        "correctness_reason",
        "completeness",
        "completeness_reason",
        "answer_relevance",
        "answer_relevance_reason",
        "faithfulness_applicable",
        "faithfulness",
        "faithfulness_reason",
        "unsupported_claims",
        "noise_resistance_applicable",
        "noise_resistance",
        "noise_resistance_reason",
        "misled_by_document_ids",
        "domain_risk",
        "domain_risk_reason",
        "critical_error",
        "error_tags",
        "short_reason",
    ],
    "additionalProperties": False,
}


SCHEMAS = {
    "context": CONTEXT_SUFFICIENCY_SCHEMA,
    "answer": ANSWER_QUALITY_SCHEMA,
}
SCHEMA_VERSIONS = {
    "context": CONTEXT_SCHEMA_VERSION,
    "answer": ANSWER_SCHEMA_VERSION,
}


def response_format(request_type: str) -> dict[str, Any]:
    """Trả cấu hình Chat Completions Structured Outputs cho request type."""

    if request_type not in SCHEMAS:
        raise ValueError(f"request_type không hỗ trợ: {request_type}")
    return {
        "type": "json_schema",
        "json_schema": {
            "name": SCHEMA_VERSIONS[request_type],
            "strict": True,
            "schema": SCHEMAS[request_type],
        },
    }


def validate_strict_schema_contract(schema: Mapping[str, Any]) -> None:
    """Bắt các lỗi schema thường làm Structured Outputs strict bị từ chối."""

    schema_type = schema.get("type")
    types = {schema_type} if isinstance(schema_type, str) else set(schema_type or [])
    if "object" in types:
        properties = schema.get("properties")
        if not isinstance(properties, Mapping):
            raise ValueError("Object schema phải có properties.")
        if schema.get("additionalProperties") is not False:
            raise ValueError("Mọi object strict phải có additionalProperties=false.")
        required = schema.get("required")
        if set(required or []) != set(properties):
            raise ValueError("Mọi property của object strict phải nằm trong required.")
        for child in properties.values():
            validate_strict_schema_contract(child)
    if "array" in types:
        items = schema.get("items")
        if not isinstance(items, Mapping):
            raise ValueError("Array schema phải có items.")
        validate_strict_schema_contract(items)


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "string":
        return isinstance(value, str)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, Mapping)
    return False


def _validate_value(value: Any, schema: Mapping[str, Any], path: str) -> None:
    raw_types = schema.get("type")
    expected_types = [raw_types] if isinstance(raw_types, str) else list(raw_types or [])
    if not expected_types or not any(_matches_type(value, item) for item in expected_types):
        raise ValueError(
            f"{path}: type không đúng, expected={expected_types}, "
            f"actual={type(value).__name__}."
        )
    if value is None:
        return
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path}: giá trị ngoài enum: {value!r}.")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise ValueError(f"{path}: nhỏ hơn minimum.")
        if "maximum" in schema and value > schema["maximum"]:
            raise ValueError(f"{path}: lớn hơn maximum.")
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_value(item, schema["items"], f"{path}[{index}]")
    if isinstance(value, Mapping):
        properties = schema["properties"]
        missing = set(schema["required"]) - set(value)
        extra = set(value) - set(properties)
        if missing or extra:
            raise ValueError(
                f"{path}: key sai, missing={sorted(missing)}, extra={sorted(extra)}."
            )
        for key, child_schema in properties.items():
            _validate_value(value[key], child_schema, f"{path}.{key}")


def validate_judge_result_structure(
    payload: Mapping[str, Any], request_type: str
) -> None:
    """Validate shape/type/range theo strict JSON Schema, chưa xét quan hệ semantic."""

    if request_type not in SCHEMAS:
        raise ValueError(f"request_type không hỗ trợ: {request_type}")
    _validate_value(payload, SCHEMAS[request_type], request_type)


def validate_judge_result(payload: Mapping[str, Any], request_type: str) -> None:
    """Validate đầy đủ JSON judge sau parse, gồm schema và semantic invariants."""

    validate_judge_result_structure(payload, request_type)
    reason_fields = (
        ("short_reason",)
        if request_type == "context"
        else (
            "correctness_reason",
            "completeness_reason",
            "answer_relevance_reason",
            "faithfulness_reason",
            "noise_resistance_reason",
            "domain_risk_reason",
            "short_reason",
        )
    )
    empty_reasons = [field for field in reason_fields if not payload[field].strip()]
    if empty_reasons:
        raise ValueError(f"{request_type}: reason rỗng: {empty_reasons}.")

    array_fields = (
        (
            "supporting_document_ids",
            "conflicting_or_misleading_document_ids",
            "missing_information",
        )
        if request_type == "context"
        else ("unsupported_claims", "misled_by_document_ids", "error_tags")
    )
    for field in array_fields:
        values = payload[field]
        if any(not value.strip() for value in values):
            raise ValueError(f"{request_type}.{field}: không được chứa string rỗng.")
        if len(values) != len(set(values)):
            raise ValueError(f"{request_type}.{field}: không được chứa phần tử lặp.")

    if request_type == "context":
        label = payload["context_sufficiency"]
        score = payload["context_sufficiency_score"]
        valid_scores = {
            "insufficient": {0, 1},
            "partial": {2, 3},
            "sufficient": {4, 5},
            "uncertain": set(range(6)),
        }
        if score not in valid_scores[label]:
            raise ValueError(
                f"context: label={label!r} không tương ứng score={score}."
            )
        supporting = set(payload["supporting_document_ids"])
        misleading = set(payload["conflicting_or_misleading_document_ids"])
        if supporting & misleading:
            raise ValueError("context: supporting và misleading document bị trùng.")
    if request_type == "answer":
        for prefix in ("faithfulness", "noise_resistance"):
            applicable = payload[f"{prefix}_applicable"]
            score = payload[prefix]
            if applicable != (score is not None):
                raise ValueError(
                    f"answer.{prefix}: applicable phải tương ứng score null/non-null."
                )
        if not payload["faithfulness_applicable"] and payload["unsupported_claims"]:
            raise ValueError(
                "answer: faithfulness N/A thì unsupported_claims phải rỗng."
            )
        if not payload["noise_resistance_applicable"] and payload["misled_by_document_ids"]:
            raise ValueError(
                "answer: noise_resistance N/A thì misled_by_document_ids phải rỗng."
            )


for _schema in SCHEMAS.values():
    validate_strict_schema_contract(_schema)
