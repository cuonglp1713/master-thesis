"""Chấm hard metrics cho prediction warehouse RAFT tiếng Việt.

Phase này hoàn toàn local: không gọi LLM judge hoặc API trả phí. Script join
prediction với golden reference bằng ``benchmark_id``, tạo đúng một score row
cho mỗi ``prediction_id`` và không copy question/context/reference text sang
score warehouse.

Mặc định chạy LAW calibration, compute + validate rồi chỉ in summary. Dùng
``--output-file`` để lưu parquet hoặc ``--push-to-hub`` để ghi config ``hard``
của ``strongpear/vi_raft_scores_v2``. Chỉ nhận prediction Lớp A R3/R5.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import sacrebleu
from datasets import Dataset, Features, Value, load_dataset
from huggingface_hub import HfApi

try:
    from .model_registry import MODEL_SCOPES, registry_index
except ImportError:
    from model_registry import MODEL_SCOPES, registry_index
from sacrebleu.metrics import CHRF


HARD_METRIC_PROTOCOL = "vi_hard_metrics_rag_v2"
NORMALIZATION_VERSION = "vi_nfc_casefold_token_v1"
DEFAULT_GOLD_DATASET_ID = "strongpear/vi_raft_golden_benchmark_v1"
DEFAULT_GOLD_REVISION = "8037679f6333fd7478e6ede0de95eb235b2634b1"
DEFAULT_PREDICTION_DATASET_ID = "strongpear/vi_raft_predictions_v2"
DEFAULT_OUTPUT_DATASET_ID = "strongpear/vi_raft_scores_v2"
DEFAULT_OUTPUT_CONFIG = "hard"
EXPECTED_ROWS = {"calibration": 200, "final": 800}

# Giữ dấu tiếng Việt và từ phủ định. Tokenization chỉ bỏ punctuation để lexical
# metrics không phạt khác biệt trình bày.
TOKEN_PATTERN = re.compile(
    r"\d+(?:[.,:/-]\d+)*(?:%|‰)?|[^\W\d_]+",
    flags=re.UNICODE,
)
NUMBER_PATTERN = re.compile(
    r"(?<!\w)[+-]?\d+(?:[.,:/-]\d+)*(?:\s*(?:%|‰))?",
    flags=re.UNICODE,
)
LEGAL_CITATION_PATTERNS = (
    re.compile(r"\bđiều\s+\d+[a-zđ]?\b", re.IGNORECASE),
    re.compile(r"\bkhoản\s+\d+[a-zđ]?\b", re.IGNORECASE),
    re.compile(r"\bđiểm\s+[a-zđ]\b", re.IGNORECASE),
    re.compile(r"\b\d+/\d{4}/[a-zđ0-9-]+\b", re.IGNORECASE),
)
YES_TOKENS = {"có", "đúng"}
NO_TOKENS = {"không", "sai"}

CHRFPP = CHRF(
    char_order=6,
    word_order=2,
    beta=2,
    lowercase=True,
    whitespace=False,
    eps_smoothing=False,
)

HARD_SCORE_FEATURES = Features(
    {
        "hard_score_id": Value("string"),
        "prediction_id": Value("string"),
        "benchmark_id": Value("string"),
        "model_key": Value("string"),
        "domain": Value("string"),
        "benchmark_subset": Value("string"),
        "evaluation_view": Value("string"),
        "scenario_id": Value("string"),
        "checkpoint_role": Value("string"),
        "target_format": Value("string"),
        "model_id": Value("string"),
        "model_revision": Value("string"),
        "prediction_dataset_id": Value("string"),
        "prediction_dataset_revision": Value("string"),
        "gold_dataset_id": Value("string"),
        "gold_revision": Value("string"),
        "inference_protocol_version": Value("string"),
        "rag_benchmark_dataset_id": Value("string"),
        "rag_benchmark_revision": Value("string"),
        "input_view_sha256": Value("string"),
        "input_document_count": Value("int64"),
        "retrieval_model_id": Value("string"),
        "retrieval_model_revision": Value("string"),
        "has_exact_gold": Value("bool"),
        "exact_gold_rank": Value("int64"),
        "context_sufficiency_status": Value("string"),
        "hard_metric_protocol": Value("string"),
        "normalization_version": Value("string"),
        "metric_implementation": Value("string"),
        "parse_status": Value("string"),
        "parse_success": Value("bool"),
        "strict_format_compliance": Value("bool"),
        "generation_truncated": Value("bool"),
        "raw_exact_match": Value("bool"),
        "normalized_exact_match": Value("bool"),
        "token_precision": Value("float64"),
        "token_recall": Value("float64"),
        "token_f1": Value("float64"),
        "rouge_l_precision": Value("float64"),
        "rouge_l_recall": Value("float64"),
        "rouge_l_f1": Value("float64"),
        "chrfpp_score": Value("float64"),
        "yes_no_applicable": Value("bool"),
        "reference_yes_no_label": Value("string"),
        "candidate_yes_no_label": Value("string"),
        "yes_no_correct": Value("bool"),
        "numeric_applicable": Value("bool"),
        "numeric_precision": Value("float64"),
        "numeric_recall": Value("float64"),
        "numeric_f1": Value("float64"),
        "numeric_exact_match": Value("bool"),
        "legal_citation_applicable": Value("bool"),
        "legal_citation_precision": Value("float64"),
        "legal_citation_recall": Value("float64"),
        "legal_citation_f1": Value("float64"),
        "legal_citation_exact_match": Value("bool"),
        "reference_token_count": Value("int64"),
        "candidate_token_count": Value("int64"),
        "answer_length_ratio": Value("float64"),
        "bertscore_f1": Value("float64"),
        "bertscore_status": Value("string"),
        "reference_answer_sha256": Value("string"),
        "candidate_answer_sha256": Value("string"),
        "source_output_sha256": Value("string"),
        "score_payload_sha256": Value("string"),
        "metric_status": Value("string"),
    }
)

GOLD_REQUIRED = {
    "benchmark_id",
    "domain",
    "benchmark_subset",
    "reference_answer",
    "benchmark_version",
}
PREDICTION_REQUIRED = {
    "prediction_id",
    "benchmark_id",
    "model_key",
    "domain",
    "benchmark_subset",
    "evaluation_view",
    "scenario_id",
    "checkpoint_role",
    "target_format",
    "model_id",
    "model_revision",
    "protocol_version",
    "rag_benchmark_dataset_id",
    "rag_benchmark_revision",
    "input_view_sha256",
    "input_document_count",
    "retrieval_model_id",
    "retrieval_model_revision",
    "has_exact_gold",
    "exact_gold_rank",
    "context_sufficiency_status",
    "gold_dataset_id",
    "gold_revision",
    "parsed_answer",
    "parsed_reasoning",
    "parse_status",
    "generation_status",
    "finish_reason",
    "output_text_sha256",
}
FORBIDDEN_SCORE_COLUMNS = {
    "question",
    "golden_context",
    "reference_answer",
    "reference_cot",
    "parsed_answer",
    "parsed_reasoning",
    "raw_output",
    "prompt",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=["law", "medical", "wiki"], default="law")
    parser.add_argument(
        "--subset", choices=["calibration", "final"], default="calibration"
    )
    parser.add_argument("--gold-dataset-id", default=DEFAULT_GOLD_DATASET_ID)
    parser.add_argument("--gold-revision", default=DEFAULT_GOLD_REVISION)
    parser.add_argument(
        "--prediction-dataset-id", default=DEFAULT_PREDICTION_DATASET_ID
    )
    parser.add_argument(
        "--prediction-revision",
        help="Exact prediction warehouse SHA. Nếu bỏ trống, resolve HEAD một lần.",
    )
    parser.add_argument(
        "--evaluation-views",
        nargs="+",
        choices=["R3", "R5"],
        default=["R3", "R5"],
        help="Mặc định chấm cả hai view Lớp A; có thể chọn riêng R3 hoặc R5 khi dry-run.",
    )
    parser.add_argument(
        "--model-scope",
        choices=MODEL_SCOPES,
        default="all",
        help="Official full rerun dùng all = B0/L0 và best/last của S1–S7.",
    )
    parser.add_argument("--output-dataset-id", default=DEFAULT_OUTPUT_DATASET_ID)
    parser.add_argument("--output-config", default=DEFAULT_OUTPUT_CONFIG)
    parser.add_argument(
        "--limit-benchmark-ids",
        type=int,
        help="Smoke N benchmark IDs và giữ mọi model của các ID đó; không push.",
    )
    parser.add_argument(
        "--allow-incomplete-models",
        action="store_true",
        help="Cho phép model_key chưa đủ toàn bộ benchmark IDs.",
    )
    parser.add_argument(
        "--allow-final",
        action="store_true",
        help="Bắt buộc khi subset=final để tránh mở/chấm final ngoài ý muốn.",
    )
    parser.add_argument("--output-file", help="Lưu score rows thành parquet local.")
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--max-shard-size", default="500MB")
    return parser.parse_args()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def stable_json_hash(value: Mapping) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return sha256_text(payload)


def normalize_surface(value: object) -> str:
    text = unicodedata.normalize("NFC", str(value or "")).casefold()
    return " ".join(text.split()).strip()


def vietnamese_tokens(value: object) -> list[str]:
    return TOKEN_PATTERN.findall(normalize_surface(value))


def normalized_answer(value: object) -> str:
    return " ".join(vietnamese_tokens(value))


def _prf(candidate: Counter, reference: Counter) -> tuple[float, float, float]:
    overlap = sum((candidate & reference).values())
    precision = overlap / sum(candidate.values()) if candidate else 0.0
    recall = overlap / sum(reference.values()) if reference else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )
    return precision, recall, f1


def token_scores(candidate: str, reference: str) -> tuple[float, float, float]:
    return _prf(Counter(vietnamese_tokens(candidate)), Counter(vietnamese_tokens(reference)))


def lcs_length(first: Sequence[str], second: Sequence[str]) -> int:
    if len(first) > len(second):
        first, second = second, first
    previous = [0] * (len(first) + 1)
    for right_token in second:
        current = [0]
        for index, left_token in enumerate(first, start=1):
            if left_token == right_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def rouge_l_scores(candidate: str, reference: str) -> tuple[float, float, float]:
    candidate_tokens = vietnamese_tokens(candidate)
    reference_tokens = vietnamese_tokens(reference)
    common = lcs_length(candidate_tokens, reference_tokens)
    precision = common / len(candidate_tokens) if candidate_tokens else 0.0
    recall = common / len(reference_tokens) if reference_tokens else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )
    return precision, recall, f1


def chrfpp_score(candidate: str, reference: str) -> float:
    # SacreBLEU trả score 0..100; warehouse chuẩn hóa mọi soft score về 0..1.
    return CHRFPP.sentence_score(candidate, [reference]).score / 100.0


def extract_numbers(value: object) -> Counter:
    numbers = [match.group(0).replace(" ", "") for match in NUMBER_PATTERN.finditer(normalize_surface(value))]
    return Counter(numbers)


def extract_legal_citations(value: object) -> Counter:
    text = normalize_surface(value)
    citations = {
        " ".join(match.group(0).split())
        for pattern in LEGAL_CITATION_PATTERNS
        for match in pattern.finditer(text)
    }
    return Counter(citations)


def yes_no_label(value: object) -> str | None:
    tokens = vietnamese_tokens(value)
    if not tokens:
        return None
    if tokens[0] in YES_TOKENS:
        return "yes"
    if tokens[0] in NO_TOKENS:
        return "no"
    return None


def optional_counter_scores(
    candidate: Counter, reference: Counter
) -> tuple[bool, float | None, float | None, float | None, bool | None]:
    if not reference:
        return False, None, None, None, None
    precision, recall, f1 = _prf(candidate, reference)
    return True, precision, recall, f1, candidate == reference


def strict_format_compliance(prediction: Mapping) -> bool:
    answer = str(prediction.get("parsed_answer") or "").strip()
    if not answer:
        return False
    target_format = prediction["target_format"]
    parse_status = prediction["parse_status"]
    if target_format == "answer_only":
        return parse_status in {"marker", "fallback_answer_only"}
    if target_format == "cot_answer":
        return parse_status == "marker" and bool(
            str(prediction.get("parsed_reasoning") or "").strip()
        )
    return False


def hard_score_id(prediction_id: str) -> str:
    return sha256_text(f"{HARD_METRIC_PROTOCOL}:{prediction_id}")


def validate_sources(
    golden: Dataset,
    predictions: Dataset,
    args: argparse.Namespace,
    prediction_revision: str,
) -> dict:
    missing_gold = sorted(GOLD_REQUIRED - set(golden.column_names))
    missing_predictions = sorted(PREDICTION_REQUIRED - set(predictions.column_names))
    if missing_gold:
        raise ValueError("Golden thiếu cột: " + ", ".join(missing_gold))
    if missing_predictions:
        raise ValueError("Predictions thiếu cột: " + ", ".join(missing_predictions))
    if not re.fullmatch(r"[0-9a-f]{40}", args.gold_revision or ""):
        raise ValueError("--gold-revision phải là exact 40-character SHA.")
    if not re.fullmatch(r"[0-9a-f]{40}", prediction_revision or ""):
        raise ValueError("--prediction-revision phải resolve thành exact SHA.")

    expected_rows = EXPECTED_ROWS[args.subset]
    if len(golden) != expected_rows:
        raise ValueError(
            f"Golden {args.domain}_{args.subset} cần {expected_rows} rows; "
            f"nhận được {len(golden)}."
        )
    gold_ids = set()
    for index, row in enumerate(golden):
        if row["domain"] != args.domain or row["benchmark_subset"] != args.subset:
            raise ValueError(f"Golden row {index}: domain/subset không đúng.")
        if not str(row["reference_answer"] or "").strip():
            raise ValueError(f"Golden row {index}: reference_answer rỗng.")
        if row["benchmark_id"] in gold_ids:
            raise ValueError(f"Golden benchmark_id trùng: {row['benchmark_id']}")
        gold_ids.add(row["benchmark_id"])

    prediction_ids = set()
    pair_keys = set()
    counts: dict[str, int] = defaultdict(int)
    memberships: dict[str, set[str]] = defaultdict(set)
    for index, row in enumerate(predictions):
        label = f"Prediction row {index}"
        if row["domain"] != args.domain or row["benchmark_subset"] != args.subset:
            raise ValueError(f"{label}: domain/subset không đúng.")
        if row["benchmark_id"] not in gold_ids:
            raise ValueError(f"{label}: benchmark_id không thuộc golden split.")
        if row["gold_dataset_id"] != args.gold_dataset_id:
            raise ValueError(f"{label}: gold_dataset_id không đúng.")
        if row["gold_revision"] != args.gold_revision:
            raise ValueError(f"{label}: gold_revision không đúng.")
        if row["evaluation_view"] not in set(args.evaluation_views):
            raise ValueError(f"{label}: evaluation_view ngoài scope đã chọn.")
        expected_k = {"R3": 3, "R5": 5}[row["evaluation_view"]]
        if int(row["input_document_count"]) != expected_k:
            raise ValueError(f"{label}: input_document_count không khớp view.")
        if row["protocol_version"] != "vi_raft_rag_inference_v2":
            raise ValueError(f"{label}: không phải inference protocol Lớp A v2.")
        generation_status = row["generation_status"]
        answer = str(row["parsed_answer"] or "").strip()
        if generation_status == "completed":
            if not answer or str(row["parse_status"]).startswith("failed"):
                raise ValueError(f"{label}: completed generation không hợp lệ.")
        elif generation_status in {"failed_empty_output", "failed_empty_answer"}:
            if answer or not str(row["parse_status"]).startswith("failed"):
                raise ValueError(f"{label}: empty-generation contract không hợp lệ.")
        else:
            raise ValueError(f"{label}: generation_status không hỗ trợ: {generation_status}")
        if row["prediction_id"] in prediction_ids:
            raise ValueError(f"prediction_id trùng: {row['prediction_id']}")
        prediction_ids.add(row["prediction_id"])
        pair = (row["benchmark_id"], row["model_key"], row["evaluation_view"])
        if pair in pair_keys:
            raise ValueError(f"benchmark_id/model_key trùng: {pair}")
        pair_keys.add(pair)
        group_key = f"{row['model_key']}|{row['evaluation_view']}"
        counts[group_key] += 1
        memberships[group_key].add(row["benchmark_id"])

    if not predictions:
        raise ValueError("Prediction split rỗng.")
    actual_views = set(predictions["evaluation_view"])
    expected_views = set(args.evaluation_views)
    if actual_views != expected_views:
        raise ValueError(
            f"Thiếu/thừa evaluation view: expected={sorted(expected_views)}, "
            f"actual={sorted(actual_views)}."
        )
    models_by_view = {
        view: {
            row["model_key"] for row in predictions if row["evaluation_view"] == view
        }
        for view in actual_views
    }
    if len({frozenset(models) for models in models_by_view.values()}) != 1:
        raise ValueError(f"Model coverage giữa R3/R5 không đồng nhất: {models_by_view}")
    if not args.allow_incomplete_models:
        incomplete = {
            key: count for key, count in counts.items() if count != expected_rows
        }
        unequal_membership = {
            key: len(ids ^ gold_ids)
            for key, ids in memberships.items()
            if ids != gold_ids
        }
        if incomplete or unequal_membership:
            raise ValueError(
                "Model chưa đủ cùng golden membership; "
                f"row_counts={incomplete}, membership_diff={unequal_membership}."
            )
    return {"gold_rows": len(golden), "prediction_rows": len(predictions), "rows_by_model_key": dict(sorted(counts.items()))}


def select_predictions(
    predictions: Dataset,
    golden: Dataset,
    limit_benchmark_ids: int | None,
    evaluation_views: Sequence[str] | None = None,
) -> Dataset:
    allowed_views = set(evaluation_views or ("R3", "R5"))
    predictions = predictions.filter(
        lambda row: row["evaluation_view"] in allowed_views
    )
    if limit_benchmark_ids is None:
        return predictions
    if limit_benchmark_ids <= 0 or limit_benchmark_ids > len(golden):
        raise ValueError("--limit-benchmark-ids phải nằm trong kích thước golden split.")
    selected_ids = set(golden["benchmark_id"][:limit_benchmark_ids])
    return predictions.filter(lambda row: row["benchmark_id"] in selected_ids)


def select_registered_predictions(
    predictions: Dataset,
    domain: str,
    model_scope: str,
) -> Dataset:
    """Select and fail-closed against the frozen full-model registry."""
    expected = registry_index(domain, model_scope)
    selected = predictions.filter(lambda row: row["model_key"] in expected)
    actual_keys = set(selected["model_key"])
    if actual_keys != set(expected):
        raise ValueError(
            "Prediction warehouse chưa đủ frozen model scope; "
            f"missing={sorted(set(expected) - actual_keys)}, "
            f"unexpected={sorted(actual_keys - set(expected))}."
        )
    for index, row in enumerate(selected):
        registered = expected[row["model_key"]]
        actual = (
            row["model_id"],
            row["model_revision"],
            row["scenario_id"],
            row["checkpoint_role"],
        )
        wanted = (
            registered.model_id,
            registered.model_revision,
            registered.scenario_id,
            registered.checkpoint_role,
        )
        if actual != wanted:
            raise ValueError(
                f"Prediction row {index} lệch frozen registry cho "
                f"{row['model_key']}: expected={wanted}, actual={actual}."
            )
    return selected


def materialize_hard_scores(
    predictions: Dataset,
    golden: Dataset,
    args: argparse.Namespace,
    prediction_revision: str,
) -> Dataset:
    gold_by_id = {row["benchmark_id"]: row for row in golden}
    rows = []
    implementation = f"native-python+sacrebleu-{sacrebleu.__version__}"
    for prediction in predictions:
        reference = str(gold_by_id[prediction["benchmark_id"]]["reference_answer"])
        # Output rỗng là một outcome thực của model và được chấm như chuỗi rỗng,
        # tuyệt đối không biến None thành literal "None".
        candidate = str(prediction["parsed_answer"] or "")
        reference_tokens = vietnamese_tokens(reference)
        candidate_tokens = vietnamese_tokens(candidate)
        token_precision, token_recall, token_f1 = token_scores(candidate, reference)
        rouge_precision, rouge_recall, rouge_f1 = rouge_l_scores(candidate, reference)

        reference_label = yes_no_label(reference)
        candidate_label = yes_no_label(candidate)
        yes_no_applicable = reference_label is not None

        numeric = optional_counter_scores(
            extract_numbers(candidate), extract_numbers(reference)
        )
        citations = optional_counter_scores(
            extract_legal_citations(candidate), extract_legal_citations(reference)
        )
        row = {
            "hard_score_id": hard_score_id(prediction["prediction_id"]),
            "prediction_id": prediction["prediction_id"],
            "benchmark_id": prediction["benchmark_id"],
            "model_key": prediction["model_key"],
            "domain": prediction["domain"],
            "benchmark_subset": prediction["benchmark_subset"],
            "evaluation_view": prediction["evaluation_view"],
            "scenario_id": prediction["scenario_id"],
            "checkpoint_role": prediction["checkpoint_role"],
            "target_format": prediction["target_format"],
            "model_id": prediction["model_id"],
            "model_revision": prediction["model_revision"],
            "prediction_dataset_id": args.prediction_dataset_id,
            "prediction_dataset_revision": prediction_revision,
            "gold_dataset_id": args.gold_dataset_id,
            "gold_revision": args.gold_revision,
            "inference_protocol_version": prediction["protocol_version"],
            "rag_benchmark_dataset_id": prediction["rag_benchmark_dataset_id"],
            "rag_benchmark_revision": prediction["rag_benchmark_revision"],
            "input_view_sha256": prediction["input_view_sha256"],
            "input_document_count": prediction["input_document_count"],
            "retrieval_model_id": prediction["retrieval_model_id"],
            "retrieval_model_revision": prediction["retrieval_model_revision"],
            "has_exact_gold": prediction["has_exact_gold"],
            "exact_gold_rank": prediction["exact_gold_rank"],
            "context_sufficiency_status": prediction["context_sufficiency_status"],
            "hard_metric_protocol": HARD_METRIC_PROTOCOL,
            "normalization_version": NORMALIZATION_VERSION,
            "metric_implementation": implementation,
            "parse_status": prediction["parse_status"],
            "parse_success": not prediction["parse_status"].startswith("failed"),
            "strict_format_compliance": strict_format_compliance(prediction),
            "generation_truncated": prediction["finish_reason"] == "length",
            "raw_exact_match": candidate.strip() == reference.strip(),
            "normalized_exact_match": normalized_answer(candidate) == normalized_answer(reference),
            "token_precision": token_precision,
            "token_recall": token_recall,
            "token_f1": token_f1,
            "rouge_l_precision": rouge_precision,
            "rouge_l_recall": rouge_recall,
            "rouge_l_f1": rouge_f1,
            "chrfpp_score": chrfpp_score(candidate, reference),
            "yes_no_applicable": yes_no_applicable,
            "reference_yes_no_label": reference_label,
            "candidate_yes_no_label": candidate_label,
            "yes_no_correct": (candidate_label == reference_label) if yes_no_applicable else None,
            "numeric_applicable": numeric[0],
            "numeric_precision": numeric[1],
            "numeric_recall": numeric[2],
            "numeric_f1": numeric[3],
            "numeric_exact_match": numeric[4],
            "legal_citation_applicable": citations[0],
            "legal_citation_precision": citations[1],
            "legal_citation_recall": citations[2],
            "legal_citation_f1": citations[3],
            "legal_citation_exact_match": citations[4],
            "reference_token_count": len(reference_tokens),
            "candidate_token_count": len(candidate_tokens),
            "answer_length_ratio": len(candidate_tokens) / len(reference_tokens),
            # Chưa chọn/pin semantic encoder; không giả BERTScore bằng cosine khác.
            "bertscore_f1": None,
            "bertscore_status": "not_run_not_configured",
            "reference_answer_sha256": sha256_text(reference),
            "candidate_answer_sha256": sha256_text(candidate),
            "source_output_sha256": prediction["output_text_sha256"],
            "score_payload_sha256": "",
            "metric_status": (
                "completed"
                if prediction["generation_status"] == "completed"
                else "completed_empty_generation"
            ),
        }
        row["score_payload_sha256"] = stable_json_hash(
            {key: value for key, value in row.items() if key != "score_payload_sha256"}
        )
        rows.append(row)
    return Dataset.from_list(rows, features=HARD_SCORE_FEATURES)


def _check_unit_interval(value: float, label: str) -> None:
    if not 0.0 <= float(value) <= 1.0:
        raise AssertionError(f"{label} ngoài [0,1]: {value}")


def validate_hard_scores(scores: Dataset, predictions: Dataset) -> dict:
    actual_columns = set(scores.column_names)
    expected_columns = set(HARD_SCORE_FEATURES)
    if actual_columns != expected_columns:
        raise AssertionError(
            "Hard-score schema sai: "
            f"missing={sorted(expected_columns-actual_columns)}, "
            f"unexpected={sorted(actual_columns-expected_columns)}."
        )
    leaked = sorted(FORBIDDEN_SCORE_COLUMNS & actual_columns)
    if leaked:
        raise AssertionError("Hard scores làm lặp text: " + ", ".join(leaked))
    if len(scores) != len(predictions):
        raise AssertionError("Số hard-score row không khớp prediction đã chọn.")

    expected_prediction_ids = set(predictions["prediction_id"])
    seen_score_ids = set()
    seen_prediction_ids = set()
    counts: dict[str, int] = defaultdict(int)
    for index, row in enumerate(scores):
        label = f"Hard-score row {index}"
        if row["prediction_id"] not in expected_prediction_ids:
            raise AssertionError(f"{label}: prediction_id ngoài input.")
        if row["hard_score_id"] != hard_score_id(row["prediction_id"]):
            raise AssertionError(f"{label}: hard_score_id sai.")
        if row["hard_score_id"] in seen_score_ids:
            raise AssertionError(f"{label}: hard_score_id trùng.")
        if row["prediction_id"] in seen_prediction_ids:
            raise AssertionError(f"{label}: prediction_id được chấm hai lần.")
        seen_score_ids.add(row["hard_score_id"])
        seen_prediction_ids.add(row["prediction_id"])
        for field in (
            "token_precision",
            "token_recall",
            "token_f1",
            "rouge_l_precision",
            "rouge_l_recall",
            "rouge_l_f1",
            "chrfpp_score",
        ):
            _check_unit_interval(row[field], f"{label}.{field}")
        for prefix, applicable_field in (
            ("numeric", "numeric_applicable"),
            ("legal_citation", "legal_citation_applicable"),
        ):
            values = [row[f"{prefix}_{suffix}"] for suffix in ("precision", "recall", "f1")]
            exact = row[f"{prefix}_exact_match"]
            if row[applicable_field]:
                if any(value is None for value in values) or exact is None:
                    raise AssertionError(f"{label}: {prefix} applicable nhưng score null.")
                for value in values:
                    _check_unit_interval(value, f"{label}.{prefix}")
            elif any(value is not None for value in values) or exact is not None:
                raise AssertionError(f"{label}: {prefix} N/A nhưng có score.")
        if row["yes_no_applicable"] != (row["reference_yes_no_label"] is not None):
            raise AssertionError(f"{label}: yes/no applicability sai.")
        if row["metric_status"] not in {
            "completed",
            "completed_empty_generation",
        }:
            raise AssertionError(f"{label}: metric_status không hỗ trợ.")
        if row["bertscore_f1"] is not None or row["bertscore_status"] != "not_run_not_configured":
            raise AssertionError(f"{label}: BERTScore v1 phải ở trạng thái chưa chạy.")
        expected_payload = stable_json_hash(
            {key: value for key, value in row.items() if key != "score_payload_sha256"}
        )
        if row["score_payload_sha256"] != expected_payload:
            raise AssertionError(f"{label}: score payload hash sai.")
        counts[f"{row['model_key']}|{row['evaluation_view']}"] += 1
    return {"rows": len(scores), "rows_by_model_key": dict(sorted(counts.items()))}


def mean(values: Iterable[float]) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0


def aggregate_summary(scores: Dataset) -> dict[str, dict]:
    grouped: dict[str, list[Mapping]] = defaultdict(list)
    for row in scores:
        grouped[f"{row['model_key']}|{row['evaluation_view']}"].append(row)
    summary = {}
    for key, rows in sorted(grouped.items()):
        yes_no_rows = [row for row in rows if row["yes_no_applicable"]]
        numeric_rows = [row for row in rows if row["numeric_applicable"]]
        citation_rows = [row for row in rows if row["legal_citation_applicable"]]
        summary[key] = {
            "rows": len(rows),
            "evaluation_view": rows[0]["evaluation_view"],
            "exact_gold_hit_rate": mean(float(row["has_exact_gold"]) for row in rows),
            "strict_format_rate": mean(float(row["strict_format_compliance"]) for row in rows),
            "empty_generation_rate": mean(
                float(row["metric_status"] == "completed_empty_generation")
                for row in rows
            ),
            "truncated_rate": mean(float(row["generation_truncated"]) for row in rows),
            "normalized_em": mean(float(row["normalized_exact_match"]) for row in rows),
            "token_f1": mean(row["token_f1"] for row in rows),
            "rouge_l_f1": mean(row["rouge_l_f1"] for row in rows),
            "chrfpp": mean(row["chrfpp_score"] for row in rows),
            "yes_no_n": len(yes_no_rows),
            "yes_no_accuracy": mean(float(row["yes_no_correct"]) for row in yes_no_rows) if yes_no_rows else None,
            "numeric_n": len(numeric_rows),
            "numeric_exact_rate": mean(float(row["numeric_exact_match"]) for row in numeric_rows) if numeric_rows else None,
            "legal_citation_n": len(citation_rows),
            "legal_citation_exact_rate": mean(float(row["legal_citation_exact_match"]) for row in citation_rows) if citation_rows else None,
        }
    return summary


def build_manifest(
    args: argparse.Namespace,
    prediction_revision: str,
    scores: Dataset,
    source_audit: Mapping,
    score_audit: Mapping,
    summary: Mapping,
) -> dict:
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "hard_metric_protocol": HARD_METRIC_PROTOCOL,
        "normalization_version": NORMALIZATION_VERSION,
        "scope": {
            "domain": args.domain,
            "subset": args.subset,
            "split": f"{args.domain}_{args.subset}",
            "evaluation_views": sorted(args.evaluation_views),
            "model_scope": args.model_scope,
            "layer": "A_end_to_end_rag",
        },
        "sources": {
            "gold": {"dataset_id": args.gold_dataset_id, "revision": args.gold_revision},
            "predictions": {"dataset_id": args.prediction_dataset_id, "revision": prediction_revision},
        },
        "output": {"dataset_id": args.output_dataset_id, "config": args.output_config},
        "metric_contract": {
            "soft_score_range": [0.0, 1.0],
            "chrfpp": {"implementation": f"sacrebleu-{sacrebleu.__version__}", "char_order": 6, "word_order": 2, "beta": 2, "lowercase": True, "whitespace": False, "eps_smoothing": False},
            "rouge_l": "token-level LCS F1 on Vietnamese NFC/casefold tokens",
            "token_f1": "multiset token overlap",
            "bertscore": "not_run_not_configured",
            "llm_judge_called": False,
        },
        "source_audit": dict(source_audit),
        "score_audit": dict(score_audit),
        "summary_by_model_key": dict(summary),
    }


def push_scores(
    scores: Dataset,
    manifest: Mapping,
    args: argparse.Namespace,
    token: str,
) -> str:
    split = f"{args.domain}_{args.subset}"
    scores.push_to_hub(
        args.output_dataset_id,
        config_name=args.output_config,
        split=split,
        private=not args.public,
        token=token,
        commit_message=f"Score {len(scores)} {split} rows with {HARD_METRIC_PROTOCOL}",
        max_shard_size=args.max_shard_size,
    )
    api = HfApi(token=token)
    data_revision = api.dataset_info(args.output_dataset_id).sha
    run_id = sha256_text(
        f"{HARD_METRIC_PROTOCOL}:{args.prediction_dataset_id}:"
        f"{manifest['sources']['predictions']['revision']}:{split}"
    )
    with tempfile.TemporaryDirectory(prefix="hard-metric-manifest-") as directory:
        path = Path(directory) / "manifest.json"
        path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        api.upload_file(
            path_or_fileobj=path,
            path_in_repo=f"runs/hard/{run_id}.json",
            repo_id=args.output_dataset_id,
            repo_type="dataset",
            token=token,
            parent_commit=data_revision,
            commit_message=f"Add hard-metric manifest for {split}",
        )
    final_revision = api.dataset_info(args.output_dataset_id).sha
    reloaded = load_dataset(
        args.output_dataset_id,
        args.output_config,
        split=split,
        revision=final_revision,
        token=token,
    )
    reloaded = Dataset.from_list(reloaded.to_list(), features=HARD_SCORE_FEATURES)
    validate_hard_scores(reloaded, scores)
    if set(reloaded["hard_score_id"]) != set(scores["hard_score_id"]):
        raise AssertionError("Post-push hard_score_id membership không khớp.")
    print(
        f"Post-push exact-revision audit: PASS; dataset={args.output_dataset_id}"
        f"@{final_revision}; config={args.output_config}; split={split}; rows={len(reloaded)}."
    )
    return final_revision


def main() -> None:
    args = parse_args()
    if args.subset == "final" and not args.allow_final:
        raise ValueError("Từ chối chấm final nếu thiếu --allow-final.")
    if args.limit_benchmark_ids is not None and args.push_to_hub:
        raise ValueError("Smoke --limit-benchmark-ids không được --push-to-hub.")
    if args.allow_incomplete_models and args.push_to_hub:
        raise ValueError("Không push official scores khi --allow-incomplete-models.")
    if args.push_to_hub and set(args.evaluation_views) != {"R3", "R5"}:
        raise ValueError("Official scores v2 phải chấm và push đồng thời đủ R3 + R5.")
    if args.push_to_hub and args.model_scope != "all":
        raise ValueError("Official hard-score split phải dùng --model-scope all.")

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise ValueError("Thiếu HF_TOKEN trong environment.")
    split = f"{args.domain}_{args.subset}"
    api = HfApi(token=token)
    prediction_revision = args.prediction_revision or api.dataset_info(
        args.prediction_dataset_id
    ).sha

    golden = load_dataset(
        args.gold_dataset_id,
        split=split,
        revision=args.gold_revision,
        token=token,
    )
    predictions = load_dataset(
        args.prediction_dataset_id,
        split=split,
        revision=prediction_revision,
        token=token,
    )
    allowed_views = set(args.evaluation_views)
    predictions = predictions.filter(
        lambda row: row["evaluation_view"] in allowed_views
    )
    predictions = select_registered_predictions(
        predictions, args.domain, args.model_scope
    )
    source_audit = validate_sources(golden, predictions, args, prediction_revision)
    selected = select_predictions(
        predictions,
        golden,
        args.limit_benchmark_ids,
        args.evaluation_views,
    )
    scores = materialize_hard_scores(selected, golden, args, prediction_revision)
    score_audit = validate_hard_scores(scores, selected)
    summary = aggregate_summary(scores)

    print(
        f"Hard-metric validation: PASS; source={args.prediction_dataset_id}"
        f"@{prediction_revision}; split={split}; scored_rows={len(scores)}; "
        f"model_keys={len(summary)}; LLM judge called=False; BERTScore=not_run."
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.output_file:
        output_path = Path(args.output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        scores.to_parquet(output_path)
        print(f"Saved local hard scores: {output_path}")

    manifest = build_manifest(
        args, prediction_revision, scores, source_audit, score_audit, summary
    )
    if args.push_to_hub:
        push_scores(scores, manifest, args, token)
    else:
        print("Dry-run: không ghi Hub. Thêm --push-to-hub sau khi kiểm tra summary.")


if __name__ == "__main__":
    main()
