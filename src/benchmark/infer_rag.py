"""Inference Lớp A R3/R5 bằng vLLM và upsert predictions v2.

Input là Top-10 retrieval đã khóa trong ``vi_raft_rag_benchmark_v2``. Script
chỉ đưa prefix Top-3 hoặc Top-5 vào prompt, tuyệt đối không đọc golden context
hay reference answer.

CPU preflight::

    HF_TOKEN=... uv run --frozen python src/benchmark/infer_rag.py \
      --domain law --subset calibration --evaluation-view R3 \
      --rag-benchmark-revision <40-char-SHA> \
      --model-id strongpear/<LAW-model> --validate-only

GPU inference::

    HF_TOKEN=... CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
      src/benchmark/infer_rag.py --domain law --subset calibration \
      --evaluation-view R3 --rag-benchmark-revision <40-char-SHA> \
      --model-id strongpear/<LAW-model> --push-to-hub
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

from datasets import Dataset, Features, Value, get_dataset_split_names, load_dataset, load_from_disk
from huggingface_hub import HfApi

try:
    from .inference_runtime import (
        ANSWER_ONLY_TARGET_FORMAT,
        BASE_MODEL_ID,
        BASE_MODEL_REVISION,
        COT_ANSWER_TARGET_FORMAT,
        EXPECTED_LORA_RANK,
        ModelIdentity,
        configure_inference_tokenizer,
        decoding_config,
        parse_generation,
        parse_model_identity,
        resolve_and_validate_model,
        run_vllm_generation,
    )
except ImportError:
    from inference_runtime import (
        ANSWER_ONLY_TARGET_FORMAT,
        BASE_MODEL_ID,
        BASE_MODEL_REVISION,
        COT_ANSWER_TARGET_FORMAT,
        EXPECTED_LORA_RANK,
        ModelIdentity,
        configure_inference_tokenizer,
        decoding_config,
        parse_generation,
        parse_model_identity,
        resolve_and_validate_model,
        run_vllm_generation,
    )


PROTOCOL_VERSION = "vi_raft_rag_inference_v2"
PROMPT_TEMPLATE_VERSION = "vi_raft_multidoc_prompt_v2"
RAG_BENCHMARK_DATASET_ID = "strongpear/vi_raft_rag_benchmark_v2"
RAG_BENCHMARK_VERSION = "vi_raft_rag_benchmark_v2"
GOLD_DATASET_ID = "strongpear/vi_raft_golden_benchmark_v1"
GOLD_REVISION = "8037679f6333fd7478e6ede0de95eb235b2634b1"
PREDICTION_WAREHOUSE_ID = "strongpear/vi_raft_predictions_v2"
EXPECTED_ROWS = {"calibration": 200, "final": 800}
VIEW_TOP_K = {"R3": 3, "R5": 5}
DEFAULT_MAX_MODEL_LEN = 8_192
DEFAULT_MAX_TOKENS = 1_024
DEFAULT_MAX_NUM_SEQS = 8
DEFAULT_GPU_MEMORY_UTILIZATION = 0.9
DEFAULT_SEED = 20_260_905

# Một completion rỗng là kết quả hành vi của model, không phải lỗi hạ tầng.
# Giữ row này trong warehouse để benchmark có đủ coverage và chấm như một câu
# không trả lời, thay vì làm mất toàn bộ batch inference đã hoàn thành.
FAILED_PARSE_TO_GENERATION_STATUS = {
    "failed_empty": "failed_empty_output",
    "failed_empty_answer": "failed_empty_answer",
}

DOMAIN_INTROS = {
    "law": (
        "Bạn là một chuyên gia pháp luật với khả năng phân tích và suy luận dựa "
        "trên các điều khoản pháp lý. Nhiệm vụ của bạn là đọc kỹ ngữ cảnh, xem "
        "xét các thông tin liên quan đến luật pháp, và trả lời câu hỏi một cách "
        "chi tiết và chính xác theo quy định hiện hành."
    ),
    "medical": (
        "Bạn là một chuyên gia y tế với khả năng suy luận lâm sàng và phân tích "
        "thông tin chính xác. Nhiệm vụ của bạn là đọc kỹ ngữ cảnh, đánh giá các "
        "triệu chứng hoặc thông tin y học được cung cấp, và trả lời câu hỏi một "
        "cách khoa học và đúng quy trình."
    ),
    "wiki": (
        "Bạn là một chuyên gia kiến thức tổng hợp với khả năng suy luận logic. "
        "Nhiệm vụ của bạn là đọc kỹ ngữ cảnh, phân tích thông tin từ các lĩnh vực "
        "đa dạng, và trả lời câu hỏi một cách chính xác và khách quan."
    ),
}

RAG_REQUIRED_COLUMNS = {
    "benchmark_id",
    "domain",
    "benchmark_subset",
    "question",
    "benchmark_version",
    "gold_dataset_id",
    "gold_revision",
    "corpus_dataset_id",
    "corpus_revision",
    "corpus_fingerprint_sha256",
    "retrieval_model_id",
    "retrieval_model_revision",
    "retrieval_top_k",
    "retrieved_document_ids",
    "retrieved_contexts",
    "retrieval_scores",
    "retrieval_ranks",
    "exact_gold_rank",
    "retrieval_result_sha256",
}

PREDICTION_FEATURES = Features(
    {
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
        "base_model_id": Value("string"),
        "base_model_revision": Value("string"),
        "rag_benchmark_dataset_id": Value("string"),
        "rag_benchmark_revision": Value("string"),
        "gold_dataset_id": Value("string"),
        "gold_revision": Value("string"),
        "protocol_version": Value("string"),
        "prompt_template_version": Value("string"),
        "inference_run_id": Value("string"),
        "prompt_sha256": Value("string"),
        "input_view_sha256": Value("string"),
        "decoding_config_sha256": Value("string"),
        "retrieval_model_id": Value("string"),
        "retrieval_model_revision": Value("string"),
        "corpus_dataset_id": Value("string"),
        "corpus_revision": Value("string"),
        "corpus_fingerprint_sha256": Value("string"),
        "retrieval_result_sha256": Value("string"),
        "retrieval_top_k": Value("int64"),
        "input_document_count": Value("int64"),
        "has_exact_gold": Value("bool"),
        "exact_gold_rank": Value("int64"),
        "context_sufficiency_status": Value("string"),
        "raw_output": Value("string"),
        "parsed_reasoning": Value("string"),
        "parsed_answer": Value("string"),
        "parse_status": Value("string"),
        "generation_status": Value("string"),
        "input_token_count": Value("int64"),
        "output_token_count": Value("int64"),
        "finish_reason": Value("string"),
        "stop_reason": Value("string"),
        "output_text_sha256": Value("string"),
        "vllm_version": Value("string"),
    }
)

FORBIDDEN_PREDICTION_COLUMNS = {
    "question",
    "prompt",
    "retrieved_contexts",
    "golden_context",
    "reference_cot",
    "reference_answer",
    "answer",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--domain", choices=sorted(DOMAIN_INTROS), required=True)
    parser.add_argument("--subset", choices=sorted(EXPECTED_ROWS), default="calibration")
    parser.add_argument("--evaluation-view", choices=sorted(VIEW_TOP_K), required=True)
    parser.add_argument("--rag-benchmark-dataset-id", default=RAG_BENCHMARK_DATASET_ID)
    parser.add_argument("--rag-benchmark-revision", required=True)
    parser.add_argument("--rag-benchmark-file", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--allow-final", action="store_true")
    parser.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--max-num-seqs", type=int, default=DEFAULT_MAX_NUM_SEQS)
    parser.add_argument("--gpu-memory-utilization", type=float, default=DEFAULT_GPU_MEMORY_UTILIZATION)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--push-to-hub", action="store_true")
    return parser.parse_args()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def stable_json_hash(value: object) -> str:
    return sha256_text(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def validate_runtime_args(args: argparse.Namespace) -> None:
    if args.model_revision is not None and not re.fullmatch(r"[0-9a-f]{40}", args.model_revision):
        raise ValueError("--model-revision phải là exact 40-char SHA.")
    if not re.fullmatch(r"[0-9a-f]{40}", args.rag_benchmark_revision or ""):
        raise ValueError("--rag-benchmark-revision phải là exact 40-char SHA.")
    if args.limit is not None and not 1 <= args.limit <= EXPECTED_ROWS[args.subset]:
        raise ValueError("--limit nằm ngoài kích thước benchmark split.")
    if args.subset == "final" and not args.allow_final:
        raise ValueError("Cần --allow-final để mở sealed final split.")
    if args.max_tokens <= 0 or args.max_model_len <= args.max_tokens:
        raise ValueError("Cần 0 < max-tokens < max-model-len.")
    if args.max_num_seqs <= 0 or args.tensor_parallel_size <= 0:
        raise ValueError("max-num-seqs và tensor-parallel-size phải > 0.")
    if not 0 < args.gpu_memory_utilization < 1:
        raise ValueError("gpu-memory-utilization phải nằm trong (0,1).")
    if not args.validate_only and not args.push_to_hub:
        raise ValueError("Inference thật bắt buộc --push-to-hub.")
    if args.push_to_hub and args.rag_benchmark_file:
        raise ValueError("Không push prediction sinh từ benchmark-file local.")
    if args.push_to_hub and (args.max_tokens != DEFAULT_MAX_TOKENS or args.seed != DEFAULT_SEED):
        raise ValueError("Warehouse v2 khóa max_tokens=1024 và seed; đổi cần protocol mới.")


def benchmark_split(args: argparse.Namespace) -> str:
    return f"{args.domain}_{args.subset}"


def load_rag_cases(args: argparse.Namespace, token: str) -> Dataset:
    split = benchmark_split(args)
    if args.rag_benchmark_file:
        path = Path(args.rag_benchmark_file)
        loaded = load_from_disk(path) if path.is_dir() else Dataset.from_parquet(str(path))
        if isinstance(loaded, Dataset):
            dataset = loaded
        elif split in loaded:
            dataset = loaded[split]
        else:
            raise ValueError(f"Local benchmark không có split {split}.")
    else:
        dataset = load_dataset(
            args.rag_benchmark_dataset_id,
            split=split,
            revision=args.rag_benchmark_revision,
            token=token,
        )
    validate_rag_cases(dataset, args)
    if args.limit is not None:
        dataset = dataset.select(range(args.limit))
    return dataset


def validate_rag_cases(dataset: Dataset, args: argparse.Namespace) -> None:
    missing = sorted(RAG_REQUIRED_COLUMNS - set(dataset.column_names))
    if missing:
        raise ValueError("RAG benchmark thiếu cột: " + ", ".join(missing))
    forbidden = sorted(FORBIDDEN_PREDICTION_COLUMNS & set(dataset.column_names))
    # question/retrieved_contexts là input hợp lệ ở RAG artifact; các field còn lại là leakage.
    leakage = [name for name in forbidden if name not in {"question", "retrieved_contexts"}]
    if leakage:
        raise ValueError("RAG benchmark chứa reference leakage: " + ", ".join(leakage))
    expected = EXPECTED_ROWS[args.subset]
    if len(dataset) != expected:
        raise ValueError(f"{benchmark_split(args)} cần {expected} rows, nhận {len(dataset)}.")
    ids = set()
    for index, row in enumerate(dataset):
        label = f"{benchmark_split(args)} row {index}"
        if row["domain"] != args.domain or row["benchmark_subset"] != args.subset:
            raise ValueError(f"{label}: domain/subset sai.")
        if row["benchmark_version"] != RAG_BENCHMARK_VERSION:
            raise ValueError(f"{label}: benchmark_version sai.")
        if row["gold_dataset_id"] != GOLD_DATASET_ID or row["gold_revision"] != GOLD_REVISION:
            raise ValueError(f"{label}: golden provenance sai.")
        if row["benchmark_id"] in ids:
            raise ValueError(f"{label}: benchmark_id trùng.")
        ids.add(row["benchmark_id"])
        if not str(row["question"] or "").strip():
            raise ValueError(f"{label}: question rỗng.")
        for field in ("retrieved_document_ids", "retrieved_contexts", "retrieval_scores", "retrieval_ranks"):
            if len(row[field]) != 10:
                raise ValueError(f"{label}: {field} không có đúng Top-10.")
        if len(set(row["retrieved_document_ids"])) != 10:
            raise ValueError(f"{label}: retrieved documents trùng.")


def combine_contexts(contexts: Sequence[str]) -> str:
    return "\n\n".join(
        f"[Tài liệu {index}]\n{str(context).strip()}"
        for index, context in enumerate(contexts, start=1)
    )


def input_view_hash(case: Mapping, top_k: int) -> str:
    return stable_json_hash(
        {
            "benchmark_id": case["benchmark_id"],
            "document_ids": list(case["retrieved_document_ids"][:top_k]),
            "scores_rounded_8dp": [round(float(score), 8) for score in case["retrieval_scores"][:top_k]],
            "ordered": True,
        }
    )


def build_prompt(context: str, question: str, target_format: str, domain: str) -> str:
    intro = DOMAIN_INTROS[domain]
    if target_format == ANSWER_ONLY_TARGET_FORMAT:
        return f"""{intro} Hãy:
- Phân tích và sử dụng thông tin phù hợp từ các ngữ cảnh để trả lời câu hỏi
- Trả lời trực tiếp, ngắn gọn và đầy đủ
- Trích dẫn nguồn cụ thể khi cần thiết
- Thừa nhận khi ngữ cảnh không đủ thông tin
- Không trình bày chuỗi suy luận nội bộ

Hãy tuân theo format:
Câu trả lời: <câu trả lời cuối cùng>

Ngữ cảnh: {context}
Câu hỏi: {question}
Câu trả lời:"""
    if target_format != COT_ANSWER_TARGET_FORMAT:
        raise ValueError(f"target_format không hỗ trợ: {target_format}")
    return f"""{intro} Hãy:
- Phân tích và sử dụng thông tin phù hợp từ các ngữ cảnh để trả lời câu hỏi
- Trình bày quá trình suy luận theo các bước rõ ràng
- Liên kết các thông tin trong ngữ cảnh một cách hợp lý
- Giải thích cách bạn đi đến câu trả lời cuối cùng
- Trích dẫn nguồn cụ thể khi cần thiết
- Thừa nhận khi không đủ thông tin hoặc không thể suy luận
- Đảm bảo câu trả lời cuối cùng ngắn gọn và đầy đủ

Hãy tuân theo format:
1. Phân tích thông tin trong ngữ cảnh
2. Suy luận từng bước để đi đến câu trả lời
3. Đưa ra câu trả lời cuối cùng rõ ràng

Ngữ cảnh: {context}
Câu hỏi: {question}
Suy luận:"""


def prepare_prompts(cases: Dataset, identity: ModelIdentity, tokenizer, args: argparse.Namespace):
    prompts, token_counts = [], []
    top_k = VIEW_TOP_K[args.evaluation_view]
    prompt_budget = args.max_model_len - args.max_tokens
    for case in cases:
        context = combine_contexts(case["retrieved_contexts"][:top_k])
        prompt = build_prompt(context, case["question"], identity.target_format, args.domain)
        count = len(tokenizer(prompt, add_special_tokens=True, truncation=False)["input_ids"])
        if count > prompt_budget:
            raise ValueError(
                f"{case['benchmark_id']}: prompt={count} vượt budget={prompt_budget}; "
                "protocol cấm truncate document. Hãy tăng --max-model-len."
            )
        prompts.append(prompt)
        token_counts.append(count)
    return prompts, token_counts


def model_key(identity: ModelIdentity) -> str:
    return f"{identity.scenario_slug}:{identity.checkpoint_slug}"


def prediction_id(case: Mapping, identity: ModelIdentity, model_revision: str, view_hash: str, decoding_hash: str):
    return sha256_text(
        f"{PROTOCOL_VERSION}:{case['benchmark_id']}:{identity.model_id}:{model_revision}:"
        f"{view_hash}:{decoding_hash}"
    )


def inference_run_id(args: argparse.Namespace, identity: ModelIdentity, model_revision: str, decoding_hash: str):
    return sha256_text(
        f"{PROTOCOL_VERSION}:{args.domain}:{args.subset}:{args.evaluation_view}:"
        f"{identity.model_id}:{model_revision}:{args.rag_benchmark_revision}:{decoding_hash}"
    )


def materialize_predictions(
    cases: Dataset,
    prompts: Sequence[str],
    fallback_counts: Sequence[int],
    request_outputs: Sequence,
    identity: ModelIdentity,
    model_revision: str,
    decoding: Mapping,
    vllm_version: str,
    args: argparse.Namespace,
) -> Dataset:
    if not len(cases) == len(prompts) == len(fallback_counts) == len(request_outputs):
        raise ValueError("cases/prompts/token counts/vLLM outputs không khớp.")
    decoding_hash = stable_json_hash(decoding)
    run_id = inference_run_id(args, identity, model_revision, decoding_hash)
    top_k = VIEW_TOP_K[args.evaluation_view]
    rows = []
    for case, prompt, fallback_count, request_output in zip(cases, prompts, fallback_counts, request_outputs):
        if getattr(request_output, "prompt", prompt) != prompt:
            raise ValueError(f"vLLM prompt/order mismatch tại {case['benchmark_id']}.")
        candidates = getattr(request_output, "outputs", None)
        if not candidates or len(candidates) != 1:
            raise ValueError(f"{case['benchmark_id']}: cần đúng một completion.")
        completion = candidates[0]
        raw = str(getattr(completion, "text", ""))
        reasoning, answer, parse_status = parse_generation(raw, identity.target_format)
        generation_status = FAILED_PARSE_TO_GENERATION_STATUS.get(
            parse_status, "completed"
        )
        if generation_status == "completed" and not str(answer or "").strip():
            raise ValueError(
                f"{case['benchmark_id']}: parser trả success nhưng answer rỗng."
            )
        view_hash = input_view_hash(case, top_k)
        rank = case["exact_gold_rank"]
        has_gold = rank is not None and int(rank) <= top_k
        prompt_token_ids = getattr(request_output, "prompt_token_ids", None)
        output_token_ids = getattr(completion, "token_ids", None)
        rows.append(
            {
                "prediction_id": prediction_id(case, identity, model_revision, view_hash, decoding_hash),
                "benchmark_id": case["benchmark_id"],
                "model_key": model_key(identity),
                "domain": args.domain,
                "benchmark_subset": args.subset,
                "evaluation_view": args.evaluation_view,
                "scenario_id": identity.scenario_id,
                "checkpoint_role": identity.checkpoint_role,
                "target_format": identity.target_format,
                "model_id": identity.model_id,
                "model_revision": model_revision,
                "base_model_id": BASE_MODEL_ID,
                "base_model_revision": BASE_MODEL_REVISION,
                "rag_benchmark_dataset_id": args.rag_benchmark_dataset_id,
                "rag_benchmark_revision": args.rag_benchmark_revision,
                "gold_dataset_id": case["gold_dataset_id"],
                "gold_revision": case["gold_revision"],
                "protocol_version": PROTOCOL_VERSION,
                "prompt_template_version": PROMPT_TEMPLATE_VERSION,
                "inference_run_id": run_id,
                "prompt_sha256": sha256_text(prompt),
                "input_view_sha256": view_hash,
                "decoding_config_sha256": decoding_hash,
                "retrieval_model_id": case["retrieval_model_id"],
                "retrieval_model_revision": case["retrieval_model_revision"],
                "corpus_dataset_id": case["corpus_dataset_id"],
                "corpus_revision": case["corpus_revision"],
                "corpus_fingerprint_sha256": case["corpus_fingerprint_sha256"],
                "retrieval_result_sha256": case["retrieval_result_sha256"],
                "retrieval_top_k": case["retrieval_top_k"],
                "input_document_count": top_k,
                "has_exact_gold": has_gold,
                # Giữ rank trong Top-10 ngay cả khi G nằm ngoài R3/R5 để phân
                # tích near-miss của retriever; has_exact_gold mới là cờ view.
                "exact_gold_rank": None if rank is None else int(rank),
                "context_sufficiency_status": "exact_gold_present" if has_gold else "unknown",
                "raw_output": raw,
                "parsed_reasoning": reasoning,
                "parsed_answer": str(answer or ""),
                "parse_status": parse_status,
                "generation_status": generation_status,
                "input_token_count": len(prompt_token_ids) if prompt_token_ids is not None else int(fallback_count),
                "output_token_count": len(output_token_ids) if output_token_ids is not None else None,
                "finish_reason": str(getattr(completion, "finish_reason", "")),
                "stop_reason": None if getattr(completion, "stop_reason", None) is None else str(completion.stop_reason),
                "output_text_sha256": sha256_text(raw),
                "vllm_version": vllm_version,
            }
        )
    return Dataset.from_list(rows, features=PREDICTION_FEATURES)


def warehouse_key(row: Mapping):
    return (
        row["benchmark_id"],
        row["model_id"],
        row["model_revision"],
        row["evaluation_view"],
        row["rag_benchmark_revision"],
        row["protocol_version"],
    )


def empty_predictions() -> Dataset:
    return Dataset.from_dict({column: [] for column in PREDICTION_FEATURES}, features=PREDICTION_FEATURES)


def validate_predictions(predictions: Dataset, cases: Dataset, identity: ModelIdentity, model_revision: str, args: argparse.Namespace):
    if set(predictions.column_names) != set(PREDICTION_FEATURES):
        raise AssertionError("Prediction schema v2 không đúng contract.")
    if set(predictions.column_names) & FORBIDDEN_PREDICTION_COLUMNS:
        raise AssertionError("Prediction warehouse chứa input/reference text.")
    if len(predictions) != len(cases):
        raise AssertionError("Prediction/case row count không khớp.")
    seen = set()
    parse_counts = {}
    generation_counts = {}
    for row, case in zip(predictions, cases):
        if row["benchmark_id"] != case["benchmark_id"]:
            raise AssertionError("Prediction làm đổi case order.")
        if row["domain"] != args.domain or row["benchmark_subset"] != args.subset:
            raise AssertionError("Prediction domain/subset sai.")
        if row["evaluation_view"] != args.evaluation_view:
            raise AssertionError("Prediction evaluation_view sai.")
        if row["model_id"] != identity.model_id or row["model_revision"] != model_revision:
            raise AssertionError("Prediction model provenance sai.")
        if row["rag_benchmark_revision"] != args.rag_benchmark_revision:
            raise AssertionError("Prediction RAG benchmark revision sai.")
        expected_has_gold = (
            row["exact_gold_rank"] is not None
            and int(row["exact_gold_rank"]) <= int(row["input_document_count"])
        )
        if row["has_exact_gold"] != expected_has_gold:
            raise AssertionError("Prediction exact-gold status sai theo evaluation view.")
        if row["prediction_id"] in seen:
            raise AssertionError("Prediction ID trùng.")
        seen.add(row["prediction_id"])
        generation_status = row["generation_status"]
        if generation_status == "completed":
            if not str(row["parsed_answer"] or "").strip():
                raise AssertionError("Prediction completed nhưng parsed_answer rỗng.")
            if str(row["parse_status"]).startswith("failed"):
                raise AssertionError("Prediction completed nhưng parse_status failed.")
        elif generation_status in set(FAILED_PARSE_TO_GENERATION_STATUS.values()):
            expected_status = FAILED_PARSE_TO_GENERATION_STATUS.get(row["parse_status"])
            if expected_status != generation_status:
                raise AssertionError("Prediction failure status không khớp parse_status.")
            if str(row["parsed_answer"] or "").strip():
                raise AssertionError("Prediction failed nhưng vẫn có parsed_answer.")
            if row["parse_status"] == "failed_empty" and row["raw_output"]:
                raise AssertionError("failed_empty phải có raw_output rỗng.")
            if row["parse_status"] == "failed_empty_answer" and not row["raw_output"]:
                raise AssertionError("failed_empty_answer phải giữ raw_output gốc.")
        else:
            raise AssertionError(f"generation_status không hỗ trợ: {generation_status}")
        if row["output_text_sha256"] != sha256_text(row["raw_output"]):
            raise AssertionError("Prediction output hash sai.")
        parse_counts[row["parse_status"]] = parse_counts.get(row["parse_status"], 0) + 1
        generation_counts[generation_status] = generation_counts.get(generation_status, 0) + 1
    return {
        "rows": len(predictions),
        "parse_status": dict(sorted(parse_counts.items())),
        "generation_status": dict(sorted(generation_counts.items())),
    }


def load_warehouse(args: argparse.Namespace, token: str):
    api = HfApi(token=token)
    split = benchmark_split(args)
    if not api.repo_exists(PREDICTION_WAREHOUSE_ID, repo_type="dataset"):
        return empty_predictions(), None
    revision = api.dataset_info(PREDICTION_WAREHOUSE_ID).sha
    names = get_dataset_split_names(PREDICTION_WAREHOUSE_ID, revision=revision, token=token)
    if split not in names:
        return empty_predictions(), revision
    dataset = load_dataset(PREDICTION_WAREHOUSE_ID, split=split, revision=revision, token=token)
    if set(dataset.column_names) != set(PREDICTION_FEATURES):
        raise ValueError("Prediction warehouse v2 schema drift; từ chối cast/drop.")
    return Dataset.from_list(dataset.to_list(), features=PREDICTION_FEATURES), revision


def select_pending(cases: Dataset, warehouse: Dataset, identity: ModelIdentity, model_revision: str, args: argparse.Namespace):
    completed = {
        row["benchmark_id"]
        for row in warehouse
        if row["model_id"] == identity.model_id
        and row["model_revision"] == model_revision
        and row["evaluation_view"] == args.evaluation_view
        and row["rag_benchmark_revision"] == args.rag_benchmark_revision
        and row["protocol_version"] == PROTOCOL_VERSION
    }
    pending = [index for index, benchmark_id in enumerate(cases["benchmark_id"]) if benchmark_id not in completed]
    return cases.select(pending), len(cases) - len(pending)


def merge_predictions(current: Dataset, incoming: Dataset):
    rows = current.to_list()
    by_key = {warehouse_key(row): row for row in rows}
    added = idempotent = 0
    for incoming_row in incoming:
        row = dict(incoming_row)
        key = warehouse_key(row)
        if key not in by_key:
            rows.append(row)
            by_key[key] = row
            added += 1
        elif by_key[key] == row:
            idempotent += 1
        else:
            raise RuntimeError(f"Prediction warehouse conflict: {key}")
    return Dataset.from_list(rows, features=PREDICTION_FEATURES), {
        "rows_before": len(current),
        "incoming_rows": len(incoming),
        "rows_added": added,
        "idempotent_rows": idempotent,
        "rows_after": len(rows),
    }


def push_warehouse(
    merged: Dataset,
    incoming: Dataset,
    args: argparse.Namespace,
    identity: ModelIdentity,
    model_revision: str,
    adapter_config: Mapping,
    audit: Mapping,
    parent_revision: str | None,
    merge_stats: Mapping,
    token: str,
) -> None:
    split = benchmark_split(args)
    merged.push_to_hub(
        PREDICTION_WAREHOUSE_ID,
        split=split,
        private=True,
        token=token,
        commit_message=f"Upsert {args.domain} {args.subset} {args.evaluation_view} {model_key(identity)}",
    )
    api = HfApi(token=token)
    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": {
            "domain": args.domain,
            "subset": args.subset,
            "evaluation_view": args.evaluation_view,
            "top_k": VIEW_TOP_K[args.evaluation_view],
            "generated_rows": len(incoming),
        },
        "model": {
            "model_id": identity.model_id,
            "revision": model_revision,
            "model_key": model_key(identity),
            "scenario_id": identity.scenario_id,
            "checkpoint_role": identity.checkpoint_role,
            "target_format": identity.target_format,
            "uses_lora": identity.uses_lora,
            "adapter_rank": adapter_config.get("r"),
        },
        "benchmark": {
            "dataset_id": args.rag_benchmark_dataset_id,
            "revision": args.rag_benchmark_revision,
            "split": split,
            "gold_forced": False,
        },
        "prompt": {
            "version": PROMPT_TEMPLATE_VERSION,
            "reference_in_prompt": False,
            "document_truncation": False,
            "padding_side": "left",
        },
        "warehouse": {
            "dataset_id": PREDICTION_WAREHOUSE_ID,
            "parent_revision": parent_revision,
            "merge": dict(merge_stats),
        },
        "audit": dict(audit),
    }
    with tempfile.TemporaryDirectory(prefix="rag-inference-manifest-") as temp_dir:
        path = Path(temp_dir) / "manifest.json"
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        api.upload_file(
            path_or_fileobj=path,
            path_in_repo=f"runs/{incoming[0]['inference_run_id']}/manifest.json",
            repo_id=PREDICTION_WAREHOUSE_ID,
            repo_type="dataset",
            commit_message=f"Add inference manifest: {model_key(identity)}:{args.evaluation_view}",
        )
    revision = api.dataset_info(PREDICTION_WAREHOUSE_ID).sha
    reloaded = load_dataset(PREDICTION_WAREHOUSE_ID, split=split, revision=revision, token=token)
    expected_ids = set(merged["prediction_id"])
    if set(reloaded["prediction_id"]) != expected_ids:
        raise AssertionError("Post-push prediction IDs không khớp local merged dataset.")
    print(f"Post-push audit: PASS; {PREDICTION_WAREHOUSE_ID}@{revision}; {merge_stats}")


def main() -> None:
    args = parse_args()
    validate_runtime_args(args)
    token = os.getenv("HF_TOKEN")
    if not token:
        raise EnvironmentError("Thiếu HF_TOKEN.")
    identity = parse_model_identity(args.model_id, expected_domain=args.domain)
    model_revision, adapter_config = resolve_and_validate_model(identity, args.model_revision, token)
    cases = load_rag_cases(args, token)
    tokenizer = configure_inference_tokenizer(token)
    prompts, counts = prepare_prompts(cases, identity, tokenizer, args)
    print(
        f"RAG preflight: PASS; split={benchmark_split(args)}; view={args.evaluation_view}; "
        f"rows={len(cases)}; prompt_tokens[min/max]={min(counts)}/{max(counts)}; "
        f"model={identity.model_id}@{model_revision}"
    )
    if args.validate_only:
        return
    warehouse, parent_revision = load_warehouse(args, token)
    pending, resumed = select_pending(cases, warehouse, identity, model_revision, args)
    print(f"Warehouse resume: completed={resumed}; pending={len(pending)}")
    if not len(pending):
        print("Không còn row cần infer; warehouse đã đủ.")
        return
    prompts, counts = prepare_prompts(pending, identity, tokenizer, args)
    decoding = decoding_config(args, tokenizer.eos_token_id)
    request_outputs = run_vllm_generation(
        prompts, identity, model_revision, args, token, tokenizer.eos_token_id
    )
    try:
        vllm_version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        vllm_version = "unknown"
    incoming = materialize_predictions(
        pending,
        prompts,
        counts,
        request_outputs,
        identity,
        model_revision,
        decoding,
        vllm_version,
        args,
    )
    audit = validate_predictions(incoming, pending, identity, model_revision, args)
    merged, merge_stats = merge_predictions(warehouse, incoming)
    push_warehouse(
        merged,
        incoming,
        args,
        identity,
        model_revision,
        adapter_config,
        audit,
        parent_revision,
        merge_stats,
        token,
    )


if __name__ == "__main__":
    main()
