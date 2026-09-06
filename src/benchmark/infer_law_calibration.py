"""Chạy LAW calibration inference bằng vLLM trên golden-context view V1-G.

Mỗi invocation nhận đúng một Hugging Face LoRA ``--model-id``. Các prediction
được upsert theo row vào warehouse long-format duy nhất
``strongpear/vi_raft_predictions_v1[law_calibration]``. Warehouse không lặp
golden context/reference; ``benchmark_id`` là khóa join với golden benchmark.

CPU preflight (không import/load vLLM)::

    HF_TOKEN=... python src/benchmark/infer_law_calibration.py \
      --model-id strongpear/<LAW-adapter> --validate-only

Inference trên GPU và push private output::

    HF_TOKEN=... CUDA_VISIBLE_DEVICES=0 python \
      src/benchmark/infer_law_calibration.py \
      --model-id strongpear/<LAW-adapter> --push-to-hub
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

from datasets import (
    Dataset,
    Features,
    Value,
    get_dataset_split_names,
    load_dataset,
    load_from_disk,
)
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from transformers import AutoTokenizer


PROTOCOL_VERSION = "law_calibration_v1_g_v1"
BENCHMARK_DATASET_ID = "strongpear/vi_raft_golden_benchmark_v1"
BENCHMARK_REVISION = "8037679f6333fd7478e6ede0de95eb235b2634b1"
BENCHMARK_SPLIT = "law_calibration"
BENCHMARK_VERSION = "vi_raft_golden_benchmark_v1"
EXPECTED_CALIBRATION_ROWS = 200
PREDICTION_WAREHOUSE_ID = "strongpear/vi_raft_predictions_v1"
PREDICTION_WAREHOUSE_SPLIT = BENCHMARK_SPLIT

BASE_MODEL_ID = "meta-llama/Llama-3.1-8B"
BASE_MODEL_REVISION = "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"
EXPECTED_LORA_RANK = 64
EXPECTED_LORA_ALPHA = 256

DEFAULT_MAX_MODEL_LEN = 8_192
DEFAULT_MAX_TOKENS = 1_024
DEFAULT_MAX_NUM_SEQS = 8
DEFAULT_GPU_MEMORY_UTILIZATION = 0.9
DEFAULT_SEED = 20_260_905

LAW_INSTRUCTION_INTRO = (
    "Bạn là một chuyên gia pháp luật với khả năng phân tích và suy luận dựa "
    "trên các điều khoản pháp lý. Nhiệm vụ của bạn là đọc kỹ ngữ cảnh, xem "
    "xét các thông tin liên quan đến luật pháp, và trả lời câu hỏi một cách "
    "chi tiết và chính xác theo quy định hiện hành."
)

COT_ANSWER_TARGET_FORMAT = "cot_answer"
ANSWER_ONLY_TARGET_FORMAT = "answer_only"

SCENARIO_MARKERS = (
    ("RAFT_PMIX_P80_5DOCS_CoT_A", "S6-PMIX-P80-5DOCS", "s6_p80d5", COT_ANSWER_TARGET_FORMAT),
    ("RAFT_PMIX_P80_5DOCS_A", "S7-PMIX-P80-5DOCS-A", "s7_p80d5a", ANSWER_ONLY_TARGET_FORMAT),
    ("RAFT_P100_5DOCS_CoT_A", "S5-P100-5DOCS", "s5_p100d5", COT_ANSWER_TARGET_FORMAT),
    ("RAFT_PMIX_P40_3DOCS_CoT_A", "S4-PMIX-P40-3DOCS", "s4_p40d3", COT_ANSWER_TARGET_FORMAT),
    ("RAFT_PMIX_P60_3DOCS_CoT_A", "S3-PMIX-P60-3DOCS", "s3_p60d3", COT_ANSWER_TARGET_FORMAT),
    ("RAFT_PMIX_P80_3DOCS_CoT_A", "S2-PMIX-P80-3DOCS", "s2_p80d3", COT_ANSWER_TARGET_FORMAT),
    ("Q_G_D1_D2_CoT_A", "S1-P100-3DOCS", "s1_p100d3", COT_ANSWER_TARGET_FORMAT),
    ("Q_G_CoT_A", "L0-QG", "l0_qg", COT_ANSWER_TARGET_FORMAT),
    ("QA_CoT", "L0-QG", "l0_qg", COT_ANSWER_TARGET_FORMAT),
)

GOLDEN_REQUIRED_COLUMNS = {
    "benchmark_id",
    "source_row_id",
    "domain",
    "benchmark_subset",
    "question",
    "golden_context",
    "qg_identity_sha256",
    "qa_fingerprint_sha256",
    "benchmark_version",
    "canonical_dataset_id",
    "canonical_revision",
}

PREDICTION_REQUIRED_COLUMNS = {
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
    "base_model_id",
    "base_model_revision",
    "benchmark_dataset_id",
    "benchmark_revision",
    "protocol_version",
    "inference_run_id",
    "prompt_sha256",
    "decoding_config_sha256",
    "raw_output",
    "parsed_reasoning",
    "parsed_answer",
    "parse_status",
    "generation_status",
    "input_token_count",
    "output_token_count",
    "finish_reason",
    "stop_reason",
    "output_text_sha256",
    "vllm_version",
}

# Khóa schema ngay từ row đầu để S7 (parsed_reasoning luôn None) vẫn concat
# được với các scenario CoT. Hugging Face Value("string") chấp nhận None.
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
        "benchmark_dataset_id": Value("string"),
        "benchmark_revision": Value("string"),
        "protocol_version": Value("string"),
        "inference_run_id": Value("string"),
        "prompt_sha256": Value("string"),
        "decoding_config_sha256": Value("string"),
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
    "golden_context",
    "reference_cot",
    "reference_answer",
    "question",
    "prompt",
}

ANSWER_MARKER = re.compile(
    r"(?:Câu\s*trả\s*lời|##\s*Answer|Answer)\s*:", re.IGNORECASE
)
DOMAIN_MARKER = re.compile(r"(?:^|[-_])(LAW|MEDICAL|WIKI)(?:[-_]|$)")


@dataclass(frozen=True)
class ModelIdentity:
    model_id: str
    domain: str
    scenario_id: str
    scenario_slug: str
    checkpoint_role: str
    checkpoint_slug: str
    target_format: str
    uses_lora: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Infer một LAW LoRA trên golden calibration bằng vLLM và upsert "
            "prediction rows vào strongpear/vi_raft_predictions_v1."
        )
    )
    parser.add_argument("--model-id", required=True)
    parser.add_argument(
        "--model-revision",
        default=None,
        help="Exact model SHA. Nếu bỏ trống, script resolve HEAD rồi ghi exact SHA.",
    )
    parser.add_argument("--domain", default="law", choices=["law"])
    parser.add_argument("--benchmark-dataset-id", default=BENCHMARK_DATASET_ID)
    parser.add_argument("--benchmark-revision", default=BENCHMARK_REVISION)
    parser.add_argument(
        "--benchmark-file",
        default=None,
        help="Dataset save_to_disk hoặc parquet local cho test/offline preflight.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Chỉ dùng N row đầu của calibration để smoke; mặc định đủ 200.",
    )
    parser.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--max-num-seqs", type=int, default=DEFAULT_MAX_NUM_SEQS)
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=DEFAULT_GPU_MEMORY_UTILIZATION,
        help="Tỷ lệ VRAM vLLM được phép dùng; mặc định 0.9 và cần điều chỉnh tùy vào server sử dụng.",
    )
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="Tắt CUDA graph nếu cần giảm phần memory/compile phụ.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="CPU preflight dataset/model/token length; không import vLLM.",
    )
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help=(
            "Bắt buộc khi inference thật: upsert trực tiếp vào private "
            f"{PREDICTION_WAREHOUSE_ID}[{PREDICTION_WAREHOUSE_SPLIT}]."
        ),
    )
    return parser.parse_args()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def stable_json_hash(value: Mapping) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return sha256_text(payload)


def parse_model_identity(model_id: str, expected_domain: str = "law") -> ModelIdentity:
    if not isinstance(model_id, str) or "/" not in model_id:
        raise ValueError("--model-id phải là Hugging Face repo dạng namespace/name.")
    if model_id == BASE_MODEL_ID:
        return ModelIdentity(
            model_id=model_id,
            domain=expected_domain,
            scenario_id="B0-BASE",
            scenario_slug="b0_base",
            checkpoint_role="base-model",
            checkpoint_slug="base",
            target_format=COT_ANSWER_TARGET_FORMAT,
            uses_lora=False,
        )
    repo_name = model_id.rsplit("/", 1)[-1]
    domains = set(DOMAIN_MARKER.findall(repo_name))
    if len(domains) != 1:
        raise ValueError(
            "Không xác định duy nhất domain LAW/MEDICAL/WIKI từ model name: "
            f"{model_id}"
        )
    domain = next(iter(domains)).casefold()
    if domain != expected_domain:
        raise ValueError(
            f"Domain mismatch: script chạy {expected_domain.upper()} nhưng model "
            f"là {domain.upper()}: {model_id}"
        )

    scenario = next(
        (item for item in SCENARIO_MARKERS if item[0] in repo_name), None
    )
    if scenario is None:
        raise ValueError(
            "Model name không thuộc L0 hoặc một trong bảy scenario S1–S7."
        )
    _, scenario_id, scenario_slug, target_format = scenario

    if repo_name.endswith("-best-eval-loss"):
        checkpoint_role, checkpoint_slug = "best-eval-loss", "best"
    elif repo_name.endswith("-last-full-epoch"):
        checkpoint_role, checkpoint_slug = "last-full-epoch", "last"
    elif scenario_id == "L0-QG":
        checkpoint_role, checkpoint_slug = "legacy-final", "legacy"
    else:
        raise ValueError(
            "Scenario S1–S7 phải truyền repo có hậu tố "
            "-best-eval-loss hoặc -last-full-epoch."
        )
    return ModelIdentity(
        model_id=model_id,
        domain=domain,
        scenario_id=scenario_id,
        scenario_slug=scenario_slug,
        checkpoint_role=checkpoint_role,
        checkpoint_slug=checkpoint_slug,
        target_format=target_format,
        uses_lora=True,
    )


def validate_runtime_args(args: argparse.Namespace) -> None:
    if args.model_revision is not None and not re.fullmatch(
        r"[0-9a-f]{40}", args.model_revision
    ):
        raise ValueError("--model-revision phải là exact 40-char commit SHA.")
    if not re.fullmatch(r"[0-9a-f]{40}", args.benchmark_revision):
        raise ValueError("--benchmark-revision phải là exact 40-char commit SHA.")
    if args.limit is not None and not 1 <= args.limit <= EXPECTED_CALIBRATION_ROWS:
        raise ValueError("--limit phải nằm trong khoảng 1..200.")
    if args.max_tokens <= 0 or args.max_model_len <= args.max_tokens:
        raise ValueError("Cần 0 < max-tokens < max-model-len.")
    if args.max_num_seqs <= 0 or args.tensor_parallel_size <= 0:
        raise ValueError("max-num-seqs và tensor-parallel-size phải > 0.")
    if not 0 < args.gpu_memory_utilization < 1:
        raise ValueError("gpu-memory-utilization phải nằm trong khoảng (0, 1).")
    if args.benchmark_dataset_id != BENCHMARK_DATASET_ID and not args.benchmark_file:
        raise ValueError(
            "Phase pilot khóa benchmark dataset mặc định; chỉ override khi dùng "
            "--benchmark-file local để test."
        )
    if not args.benchmark_file and args.benchmark_revision != BENCHMARK_REVISION:
        raise ValueError(
            "Benchmark Hub đã freeze; phải dùng đúng BENCHMARK_REVISION của script."
        )
    if not args.validate_only and not args.push_to_hub:
        raise ValueError(
            "Inference thật phải có --push-to-hub; flow mới không lưu prediction local."
        )
    if args.push_to_hub and args.benchmark_file:
        raise ValueError(
            "--benchmark-file chỉ dành cho validate-only test; không được ghi row "
            "test/local vào warehouse chính thức."
        )
    if args.push_to_hub and (
        args.max_tokens != DEFAULT_MAX_TOKENS or args.seed != DEFAULT_SEED
    ):
        raise ValueError(
            "Warehouse protocol đang khóa max_tokens/seed. Muốn đổi decoding phải "
            "tạo protocol version mới thay vì trộn row không đồng nhất."
        )


def resolve_and_validate_model(
    identity: ModelIdentity,
    requested_revision: str | None,
    token: str,
) -> tuple[str, dict]:
    api = HfApi(token=token)
    requested = requested_revision
    if not identity.uses_lora and requested is None:
        requested = BASE_MODEL_REVISION
    info = api.model_info(repo_id=identity.model_id, revision=requested)
    revision = info.sha
    if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
        raise ValueError("Không resolve được exact model commit SHA.")
    if not identity.uses_lora:
        if revision != BASE_MODEL_REVISION:
            raise ValueError(
                "B0 phải dùng đúng base revision đã khóa: "
                f"{BASE_MODEL_REVISION}; nhận được {revision}."
            )
        return revision, {}
    config_path = hf_hub_download(
        repo_id=identity.model_id,
        filename="adapter_config.json",
        revision=revision,
        token=token,
    )
    adapter_config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    expected = {
        "base_model_name_or_path": BASE_MODEL_ID,
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": EXPECTED_LORA_RANK,
        "lora_alpha": EXPECTED_LORA_ALPHA,
    }
    mismatches = {
        key: {"actual": adapter_config.get(key), "expected": value}
        for key, value in expected.items()
        if adapter_config.get(key) != value
    }
    if mismatches:
        raise ValueError(f"Adapter config không đúng contract: {mismatches}")
    return revision, adapter_config


def load_golden_calibration(args: argparse.Namespace, token: str) -> Dataset:
    if args.benchmark_file:
        path = Path(args.benchmark_file)
        if path.is_dir():
            loaded = load_from_disk(path)
            if hasattr(loaded, "keys") and BENCHMARK_SPLIT in loaded:
                dataset = loaded[BENCHMARK_SPLIT]
            elif isinstance(loaded, Dataset):
                dataset = loaded
            else:
                raise ValueError(
                    f"Dataset local không có split {BENCHMARK_SPLIT!r}."
                )
        else:
            dataset = Dataset.from_parquet(str(path))
    else:
        dataset = load_dataset(
            args.benchmark_dataset_id,
            split=BENCHMARK_SPLIT,
            revision=args.benchmark_revision,
            token=token,
        )
    validate_golden_calibration(dataset)
    return dataset


def validate_golden_calibration(dataset: Dataset) -> None:
    missing = sorted(GOLDEN_REQUIRED_COLUMNS - set(dataset.column_names))
    if missing:
        raise ValueError("Golden calibration thiếu cột: " + ", ".join(missing))
    if len(dataset) != EXPECTED_CALIBRATION_ROWS:
        raise ValueError(
            f"LAW calibration phải có đúng 200 row, thực tế {len(dataset)}."
        )
    ids = set()
    for index, row in enumerate(dataset):
        label = f"LAW calibration row {index}"
        if row["domain"] != "law" or row["benchmark_subset"] != "calibration":
            raise ValueError(f"{label}: domain/subset không đúng.")
        if row["benchmark_version"] != BENCHMARK_VERSION:
            raise ValueError(f"{label}: benchmark_version không đúng.")
        for field in ("benchmark_id", "question", "golden_context"):
            value = row[field]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{label}: {field} rỗng.")
        if row["benchmark_id"] in ids:
            raise ValueError(f"benchmark_id bị trùng: {row['benchmark_id']}")
        ids.add(row["benchmark_id"])


def build_prompt(context: str, question: str, target_format: str) -> str:
    if target_format == ANSWER_ONLY_TARGET_FORMAT:
        return f"""{LAW_INSTRUCTION_INTRO} Hãy:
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
    return f"""{LAW_INSTRUCTION_INTRO} Hãy:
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


def configure_inference_tokenizer(token: str):
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID,
        revision=BASE_MODEL_REVISION,
        token=token,
        use_fast=True,
    )
    # Training dùng right padding + finetune pad token. Decoder-only batch
    # inference dùng left padding; vLLM tự continuous-batch từng sequence và
    # không nhận tensor đã pad từ script này.
    tokenizer.padding_side = "left"
    if tokenizer.eos_token is None or tokenizer.eos_token_id is None:
        raise ValueError("Base tokenizer không có EOS token.")
    tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.padding_side != "left":
        raise AssertionError("Inference tokenizer phải dùng left padding.")
    return tokenizer


def prepare_prompts(
    cases: Dataset,
    identity: ModelIdentity,
    tokenizer,
    max_model_len: int,
    max_tokens: int,
) -> tuple[list[str], list[int]]:
    prompts, token_counts = [], []
    prompt_budget = max_model_len - max_tokens
    for row in cases:
        prompt = build_prompt(
            context=row["golden_context"],
            question=row["question"],
            target_format=identity.target_format,
        )
        token_count = len(
            tokenizer(prompt, add_special_tokens=True, truncation=False)["input_ids"]
        )
        if token_count > prompt_budget:
            raise ValueError(
                f"{row['benchmark_id']}: prompt={token_count} token vượt budget "
                f"{prompt_budget}; từ chối truncate golden context."
            )
        prompts.append(prompt)
        token_counts.append(token_count)
    return prompts, token_counts


def decoding_config(args: argparse.Namespace, eos_token_id: int) -> dict:
    return {
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": -1,
        "n": 1,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "stop_token_ids": [int(eos_token_id)],
        "skip_special_tokens": True,
    }


def vllm_engine_config(identity: ModelIdentity, args: argparse.Namespace) -> dict:
    config = {
        "model": BASE_MODEL_ID,
        "revision": BASE_MODEL_REVISION,
        "tokenizer": BASE_MODEL_ID,
        "tokenizer_revision": BASE_MODEL_REVISION,
        "dtype": "bfloat16",
        "tensor_parallel_size": args.tensor_parallel_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "seed": args.seed,
        "trust_remote_code": False,
        "enable_lora": identity.uses_lora,
        "enforce_eager": args.enforce_eager,
    }
    if identity.uses_lora:
        config["max_lora_rank"] = EXPECTED_LORA_RANK
    return config


def run_vllm_generation(
    prompts: Sequence[str],
    identity: ModelIdentity,
    model_revision: str,
    args: argparse.Namespace,
    token: str,
    eos_token_id: int,
):
    try:
        import torch
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest
    except ImportError as error:
        raise RuntimeError(
            "GPU environment chưa có vLLM. Cài vLLM tương thích CUDA/Python "
            "trên server rồi chạy lại; --validate-only không cần vLLM."
        ) from error
    if not torch.cuda.is_available():
        raise RuntimeError("vLLM inference cần CUDA GPU.")

    adapter_path = None
    if identity.uses_lora:
        adapter_path = snapshot_download(
            repo_id=identity.model_id,
            revision=model_revision,
            token=token,
            allow_patterns=[
                "adapter_config.json",
                "adapter_model*.safetensors",
                "adapter_model*.bin",
            ],
        )

    llm = LLM(**vllm_engine_config(identity, args))
    config = decoding_config(args, eos_token_id)
    params = SamplingParams(**config)
    if not identity.uses_lora:
        return llm.generate(list(prompts), params, use_tqdm=True)

    assert adapter_path is not None
    return llm.generate(
        list(prompts),
        params,
        lora_request=LoRARequest(identity.scenario_slug, 1, adapter_path),
        use_tqdm=True,
    )


def parse_generation(raw_output: str, target_format: str) -> tuple[str | None, str | None, str]:
    text = (raw_output or "").strip()
    if not text:
        return None, None, "failed_empty"
    matches = list(ANSWER_MARKER.finditer(text))
    if matches:
        marker = matches[-1]
        answer = text[marker.end() :].strip()
        if not answer:
            return None, None, "failed_empty_answer"
        reasoning = text[: marker.start()].strip() or None
        if reasoning and reasoning.casefold().startswith("suy luận:"):
            reasoning = reasoning.split(":", 1)[1].strip() or None
        if target_format == ANSWER_ONLY_TARGET_FORMAT:
            reasoning = None
        return reasoning, answer, "marker"
    if target_format == ANSWER_ONLY_TARGET_FORMAT:
        return None, text, "fallback_answer_only"
    return None, text, "fallback_raw_cot"


def prediction_id(
    benchmark_id: str,
    model_id: str,
    model_revision: str,
    prompt_hash: str,
    decoding_hash: str,
) -> str:
    return sha256_text(
        f"{PROTOCOL_VERSION}:{benchmark_id}:{model_id}:{model_revision}:"
        f"{prompt_hash}:{decoding_hash}"
    )


def model_key(identity: ModelIdentity) -> str:
    """Nhãn ngắn để filter; không thay cho model_id + exact revision."""
    return f"{identity.scenario_slug}:{identity.checkpoint_slug}"


def inference_run_id(
    identity: ModelIdentity,
    model_revision: str,
    benchmark_revision: str,
    decoding_hash: str,
) -> str:
    return sha256_text(
        f"{PROTOCOL_VERSION}:{identity.model_id}:{model_revision}:"
        f"{benchmark_revision}:{decoding_hash}"
    )


def materialize_predictions(
    cases: Dataset,
    prompts: Sequence[str],
    fallback_input_token_counts: Sequence[int],
    request_outputs: Sequence,
    identity: ModelIdentity,
    model_revision: str,
    benchmark_revision: str,
    decoding: Mapping,
    vllm_version: str,
) -> Dataset:
    if not (
        len(cases)
        == len(prompts)
        == len(fallback_input_token_counts)
        == len(request_outputs)
    ):
        raise ValueError("Số cases/prompts/token counts/vLLM outputs không khớp.")
    decoding_hash = stable_json_hash(decoding)
    run_id = inference_run_id(
        identity, model_revision, benchmark_revision, decoding_hash
    )
    rows = []
    for case, prompt, fallback_count, request_output in zip(
        cases, prompts, fallback_input_token_counts, request_outputs
    ):
        if getattr(request_output, "prompt", prompt) != prompt:
            raise ValueError(
                f"vLLM output order/prompt mismatch tại {case['benchmark_id']}."
            )
        candidates = getattr(request_output, "outputs", None)
        if not candidates or len(candidates) != 1:
            raise ValueError(
                f"{case['benchmark_id']}: cần đúng một vLLM completion."
            )
        completion = candidates[0]
        raw_output = str(getattr(completion, "text", ""))
        reasoning, answer, parse_status = parse_generation(
            raw_output, identity.target_format
        )
        if parse_status.startswith("failed"):
            raise ValueError(
                f"{case['benchmark_id']}: output rỗng/không parse được."
            )
        prompt_hash = sha256_text(prompt)
        prompt_token_ids = getattr(request_output, "prompt_token_ids", None)
        output_token_ids = getattr(completion, "token_ids", None)
        rows.append(
            {
                "prediction_id": prediction_id(
                    case["benchmark_id"],
                    identity.model_id,
                    model_revision,
                    prompt_hash,
                    decoding_hash,
                ),
                "benchmark_id": case["benchmark_id"],
                "model_key": model_key(identity),
                "domain": "law",
                "benchmark_subset": "calibration",
                "evaluation_view": "V1-G",
                "scenario_id": identity.scenario_id,
                "checkpoint_role": identity.checkpoint_role,
                "target_format": identity.target_format,
                "model_id": identity.model_id,
                "model_revision": model_revision,
                "base_model_id": BASE_MODEL_ID,
                "base_model_revision": BASE_MODEL_REVISION,
                "benchmark_dataset_id": BENCHMARK_DATASET_ID,
                "benchmark_revision": benchmark_revision,
                "protocol_version": PROTOCOL_VERSION,
                "inference_run_id": run_id,
                "prompt_sha256": prompt_hash,
                "decoding_config_sha256": decoding_hash,
                "raw_output": raw_output,
                "parsed_reasoning": reasoning,
                "parsed_answer": answer,
                "parse_status": parse_status,
                "generation_status": "completed",
                "input_token_count": len(prompt_token_ids)
                if prompt_token_ids is not None
                else int(fallback_count),
                "output_token_count": len(output_token_ids)
                if output_token_ids is not None
                else None,
                "finish_reason": str(getattr(completion, "finish_reason", "")),
                "stop_reason": None
                if getattr(completion, "stop_reason", None) is None
                else str(completion.stop_reason),
                "output_text_sha256": sha256_text(raw_output),
                "vllm_version": vllm_version,
            }
        )
    return Dataset.from_list(rows, features=PREDICTION_FEATURES)


def validate_prediction_dataset(
    predictions: Dataset,
    cases: Dataset,
    prompts: Sequence[str],
    identity: ModelIdentity,
    model_revision: str,
    benchmark_revision: str,
    decoding: Mapping,
) -> dict:
    missing = sorted(PREDICTION_REQUIRED_COLUMNS - set(predictions.column_names))
    if missing:
        raise AssertionError("Prediction dataset thiếu cột: " + ", ".join(missing))
    leaked = sorted(FORBIDDEN_PREDICTION_COLUMNS & set(predictions.column_names))
    if leaked:
        raise AssertionError("Prediction dataset làm lặp golden data: " + ", ".join(leaked))
    if len(predictions) != len(cases) or len(prompts) != len(cases):
        raise AssertionError("Prediction row count không khớp selected cases.")

    decoding_hash = stable_json_hash(decoding)
    prediction_ids = set()
    parse_counts: dict[str, int] = {}
    length_finishes = 0
    for index, (row, case, prompt) in enumerate(zip(predictions, cases, prompts)):
        label = f"prediction row {index}"
        prompt_hash = sha256_text(prompt)
        expected_prediction_id = prediction_id(
            case["benchmark_id"],
            identity.model_id,
            model_revision,
            prompt_hash,
            decoding_hash,
        )
        expected = {
            "prediction_id": expected_prediction_id,
            "benchmark_id": case["benchmark_id"],
            "model_key": model_key(identity),
            "domain": "law",
            "benchmark_subset": "calibration",
            "evaluation_view": "V1-G",
            "scenario_id": identity.scenario_id,
            "checkpoint_role": identity.checkpoint_role,
            "target_format": identity.target_format,
            "model_id": identity.model_id,
            "model_revision": model_revision,
            "base_model_id": BASE_MODEL_ID,
            "base_model_revision": BASE_MODEL_REVISION,
            "benchmark_dataset_id": BENCHMARK_DATASET_ID,
            "benchmark_revision": benchmark_revision,
            "protocol_version": PROTOCOL_VERSION,
            "inference_run_id": inference_run_id(
                identity, model_revision, benchmark_revision, decoding_hash
            ),
            "prompt_sha256": prompt_hash,
            "decoding_config_sha256": decoding_hash,
            "generation_status": "completed",
        }
        for field, expected_value in expected.items():
            if row[field] != expected_value:
                raise AssertionError(f"{label}: {field} không đúng provenance.")
        if expected_prediction_id in prediction_ids:
            raise AssertionError(f"prediction_id bị trùng: {expected_prediction_id}")
        prediction_ids.add(expected_prediction_id)
        if not row["raw_output"] or not row["parsed_answer"]:
            raise AssertionError(f"{label}: output/parsed_answer rỗng.")
        if row["output_text_sha256"] != sha256_text(row["raw_output"]):
            raise AssertionError(f"{label}: output_text_sha256 không khớp.")
        if int(row["input_token_count"]) <= 0:
            raise AssertionError(f"{label}: input_token_count không hợp lệ.")
        parse_counts[row["parse_status"]] = parse_counts.get(row["parse_status"], 0) + 1
        length_finishes += int(row["finish_reason"] == "length")

    return {
        "rows": len(predictions),
        "parse_status": dict(sorted(parse_counts.items())),
        "length_finish_rows": length_finishes,
        "membership_sha256": sha256_text(
            "\n".join(predictions["benchmark_id"])
        ),
        "outputs_sha256": sha256_text(
            "\n".join(predictions["output_text_sha256"])
        ),
    }


def empty_prediction_dataset() -> Dataset:
    return Dataset.from_dict(
        {column: [] for column in PREDICTION_FEATURES},
        features=PREDICTION_FEATURES,
    )


def warehouse_key(row: Mapping) -> tuple[str, str, str, str, str]:
    """Unique key của một prediction row trong warehouse long-format."""
    return (
        row["benchmark_id"],
        row["model_id"],
        row["model_revision"],
        row["evaluation_view"],
        row["protocol_version"],
    )


def load_warehouse_split(
    token: str,
    api: HfApi | None = None,
) -> tuple[Dataset, str | None]:
    """Load target split ở exact HEAD; repo/split chưa có được xem là rỗng."""
    api = api or HfApi(token=token)
    if not api.repo_exists(repo_id=PREDICTION_WAREHOUSE_ID, repo_type="dataset"):
        return empty_prediction_dataset(), None
    revision = api.dataset_info(PREDICTION_WAREHOUSE_ID).sha
    if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
        raise ValueError("Không resolve được exact prediction warehouse revision.")
    split_names = get_dataset_split_names(
        PREDICTION_WAREHOUSE_ID,
        revision=revision,
        token=token,
    )
    if PREDICTION_WAREHOUSE_SPLIT not in split_names:
        return empty_prediction_dataset(), revision
    dataset = load_dataset(
        PREDICTION_WAREHOUSE_ID,
        split=PREDICTION_WAREHOUSE_SPLIT,
        revision=revision,
        token=token,
    )
    actual_columns = set(dataset.column_names)
    if actual_columns != set(PREDICTION_FEATURES):
        raise ValueError(
            "Warehouse schema khác contract; từ chối cast/drop cột: "
            f"missing={sorted(set(PREDICTION_FEATURES) - actual_columns)}, "
            f"unexpected={sorted(actual_columns - set(PREDICTION_FEATURES))}."
        )
    # Cast through the explicit schema, including nullable string/int fields.
    dataset = Dataset.from_list(dataset.to_list(), features=PREDICTION_FEATURES)
    return dataset, revision


def validate_warehouse_split(
    warehouse: Dataset,
    golden_cases: Dataset,
) -> dict:
    missing = sorted(PREDICTION_REQUIRED_COLUMNS - set(warehouse.column_names))
    if missing:
        raise AssertionError("Warehouse thiếu cột: " + ", ".join(missing))
    unexpected = sorted(set(warehouse.column_names) - PREDICTION_REQUIRED_COLUMNS)
    if unexpected:
        raise AssertionError("Warehouse có cột ngoài contract: " + ", ".join(unexpected))
    leaked = sorted(FORBIDDEN_PREDICTION_COLUMNS & set(warehouse.column_names))
    if leaked:
        raise AssertionError("Warehouse làm lặp golden data: " + ", ".join(leaked))

    golden_ids = set(golden_cases["benchmark_id"])
    keys = set()
    prediction_ids = set()
    model_counts: dict[str, int] = {}
    for index, row in enumerate(warehouse):
        label = f"warehouse row {index}"
        if row["benchmark_id"] not in golden_ids:
            raise AssertionError(f"{label}: benchmark_id không thuộc golden split.")
        if row["domain"] != "law" or row["benchmark_subset"] != "calibration":
            raise AssertionError(f"{label}: domain/subset không đúng.")
        if row["evaluation_view"] != "V1-G":
            raise AssertionError(f"{label}: evaluation_view không đúng.")
        if (
            row["benchmark_dataset_id"] != BENCHMARK_DATASET_ID
            or row["benchmark_revision"] != BENCHMARK_REVISION
            or row["protocol_version"] != PROTOCOL_VERSION
        ):
            raise AssertionError(f"{label}: benchmark/protocol provenance không đúng.")
        if row["base_model_id"] != BASE_MODEL_ID or row["base_model_revision"] != BASE_MODEL_REVISION:
            raise AssertionError(f"{label}: base model provenance không đúng.")
        if not re.fullmatch(r"[0-9a-f]{40}", row["model_revision"] or ""):
            raise AssertionError(f"{label}: model_revision không phải exact SHA.")

        identity = parse_model_identity(row["model_id"], expected_domain="law")
        expected_values = {
            "model_key": model_key(identity),
            "scenario_id": identity.scenario_id,
            "checkpoint_role": identity.checkpoint_role,
            "target_format": identity.target_format,
            "generation_status": "completed",
        }
        for field, expected in expected_values.items():
            if row[field] != expected:
                raise AssertionError(f"{label}: {field} không đúng model contract.")

        expected_prediction_id = prediction_id(
            row["benchmark_id"],
            row["model_id"],
            row["model_revision"],
            row["prompt_sha256"],
            row["decoding_config_sha256"],
        )
        if row["prediction_id"] != expected_prediction_id:
            raise AssertionError(f"{label}: prediction_id không đúng.")
        expected_run_id = inference_run_id(
            identity,
            row["model_revision"],
            row["benchmark_revision"],
            row["decoding_config_sha256"],
        )
        if row["inference_run_id"] != expected_run_id:
            raise AssertionError(f"{label}: inference_run_id không đúng.")
        if not row["raw_output"] or not row["parsed_answer"]:
            raise AssertionError(f"{label}: output/parsed_answer rỗng.")
        if row["output_text_sha256"] != sha256_text(row["raw_output"]):
            raise AssertionError(f"{label}: output_text_sha256 không khớp.")
        if int(row["input_token_count"]) <= 0:
            raise AssertionError(f"{label}: input_token_count không hợp lệ.")

        key = warehouse_key(row)
        if key in keys:
            raise AssertionError(f"Warehouse key bị trùng: {key}")
        keys.add(key)
        if row["prediction_id"] in prediction_ids:
            raise AssertionError(f"prediction_id bị trùng: {row['prediction_id']}")
        prediction_ids.add(row["prediction_id"])
        model_counts[row["model_key"]] = model_counts.get(row["model_key"], 0) + 1
    return {"rows": len(warehouse), "rows_by_model_key": dict(sorted(model_counts.items()))}


def select_pending_cases(
    cases: Dataset,
    warehouse: Dataset,
    identity: ModelIdentity,
    model_revision: str,
) -> tuple[Dataset, int]:
    completed_ids = {
        row["benchmark_id"]
        for row in warehouse
        if row["model_id"] == identity.model_id
        and row["model_revision"] == model_revision
        and row["evaluation_view"] == "V1-G"
        and row["protocol_version"] == PROTOCOL_VERSION
    }
    pending_indices = [
        index
        for index, benchmark_id in enumerate(cases["benchmark_id"])
        if benchmark_id not in completed_ids
    ]
    return cases.select(pending_indices), len(cases) - len(pending_indices)


def merge_prediction_datasets(
    current: Dataset,
    incoming: Dataset,
) -> tuple[Dataset, dict]:
    """Append row mới; identical row là no-op, conflicting row thì fail."""
    current_rows = current.to_list()
    current_by_key = {warehouse_key(row): row for row in current_rows}
    added = idempotent = 0
    for row in incoming:
        row = dict(row)
        key = warehouse_key(row)
        old = current_by_key.get(key)
        if old is None:
            current_rows.append(row)
            current_by_key[key] = row
            added += 1
        elif old == row:
            idempotent += 1
        else:
            raise RuntimeError(
                "Warehouse conflict: cùng unique key nhưng payload khác; "
                f"không ghi đè âm thầm: {key}"
            )
    merged = Dataset.from_list(current_rows, features=PREDICTION_FEATURES)
    return merged, {
        "rows_before": len(current),
        "incoming_rows": len(incoming),
        "rows_added": added,
        "idempotent_rows": idempotent,
        "rows_after": len(merged),
    }


def build_manifest(
    args: argparse.Namespace,
    identity: ModelIdentity,
    model_revision: str,
    adapter_config: Mapping,
    cases: Dataset,
    decoding: Mapping,
    audit: Mapping,
    parent_warehouse_revision: str | None,
    merge_stats: Mapping,
) -> dict:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_scope": {
            "domain": "law",
            "subset": "calibration",
            "view": "V1-G",
            "generated_rows": len(cases),
            "final_test_used": False,
        },
        "model": {
            "model_id": identity.model_id,
            "revision": model_revision,
            "scenario_id": identity.scenario_id,
            "checkpoint_role": identity.checkpoint_role,
            "target_format": identity.target_format,
            "base_model_id": BASE_MODEL_ID,
            "base_model_revision": BASE_MODEL_REVISION,
            "uses_lora": identity.uses_lora,
            "adapter_rank": adapter_config.get("r"),
            "adapter_alpha": adapter_config.get("lora_alpha"),
        },
        "benchmark": {
            "dataset_id": BENCHMARK_DATASET_ID,
            "revision": args.benchmark_revision,
            "split": BENCHMARK_SPLIT,
        },
        "prompt": {
            "version": PROTOCOL_VERSION,
            "training_prompt_contract_reused": True,
            "reference_answer_or_cot_in_prompt": False,
            "tokenizer_padding_side": "left",
            "prompt_truncation": False,
        },
        "engine": {
            "name": "vllm",
            "dtype": "bfloat16",
            "tensor_parallel_size": args.tensor_parallel_size,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "max_model_len": args.max_model_len,
            "max_num_seqs": args.max_num_seqs,
            "enable_lora": identity.uses_lora,
            "max_lora_rank": EXPECTED_LORA_RANK if identity.uses_lora else None,
            "enforce_eager": args.enforce_eager,
        },
        "decoding": dict(decoding),
        "warehouse": {
            "dataset_id": PREDICTION_WAREHOUSE_ID,
            "split": PREDICTION_WAREHOUSE_SPLIT,
            "parent_revision": parent_warehouse_revision,
            "layout": "long_format_one_row_per_model_case",
            "unique_key": [
                "benchmark_id",
                "model_id",
                "model_revision",
                "evaluation_view",
                "protocol_version",
            ],
            "merge": dict(merge_stats),
        },
        "join_key_to_gold": "benchmark_id",
        "prediction_dataset_contains_gold_fields": False,
        "audit": dict(audit),
}


def push_predictions_to_warehouse(
    predictions: Dataset,
    args: argparse.Namespace,
    identity: ModelIdentity,
    model_revision: str,
    adapter_config: Mapping,
    cases: Dataset,
    golden_cases: Dataset,
    decoding: Mapping,
    prediction_audit: Mapping,
    token: str,
    max_rebase_attempts: int = 3,
) -> str:
    """Re-load latest HEAD, merge safely, push one split, then exact-reload."""
    api = HfApi(token=token)
    final_merge_stats = None
    run_id = predictions[0]["inference_run_id"]
    for attempt in range(1, max_rebase_attempts + 1):
        current, parent_revision = load_warehouse_split(token, api)
        validate_warehouse_split(current, golden_cases)
        merged, merge_stats = merge_prediction_datasets(current, predictions)
        validate_warehouse_split(merged, golden_cases)

        if merge_stats["rows_added"] == 0:
            print("Warehouse đã có toàn bộ row giống hệt; không tạo commit mới.")
            return parent_revision or ""

        # Guard against a writer that committed while this process was merging.
        if api.repo_exists(repo_id=PREDICTION_WAREHOUSE_ID, repo_type="dataset"):
            latest_revision = api.dataset_info(PREDICTION_WAREHOUSE_ID).sha
            if latest_revision != parent_revision:
                print(
                    f"Warehouse HEAD đổi trong lúc merge (attempt {attempt}); rebase."
                )
                continue

        merged.push_to_hub(
            PREDICTION_WAREHOUSE_ID,
            split=PREDICTION_WAREHOUSE_SPLIT,
            private=True,
            token=token,
            commit_message=(
                f"Upsert {len(predictions)} {PROTOCOL_VERSION} rows: "
                f"{model_key(identity)}"
            ),
        )
        final_merge_stats = merge_stats
        manifest = build_manifest(
            args,
            identity,
            model_revision,
            adapter_config,
            cases,
            decoding,
            prediction_audit,
            parent_revision,
            merge_stats,
        )
        with tempfile.TemporaryDirectory(prefix="inference-manifest-") as directory:
            path = Path(directory) / "inference_manifest.json"
            path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            api.upload_file(
                path_or_fileobj=path,
                path_in_repo=(
                    f"runs/{run_id}/"
                    f"{prediction_audit['membership_sha256'][:12]}.json"
                ),
                repo_id=PREDICTION_WAREHOUSE_ID,
                repo_type="dataset",
                commit_message=f"Add inference manifest: {model_key(identity)}",
            )
        break
    else:
        raise RuntimeError(
            "Warehouse liên tục đổi HEAD sau 3 lần rebase. Không chạy nhiều writer "
            "song song; hãy chạy lại tuần tự."
        )

    revision = api.dataset_info(PREDICTION_WAREHOUSE_ID).sha
    reloaded = load_dataset(
        PREDICTION_WAREHOUSE_ID,
        split=PREDICTION_WAREHOUSE_SPLIT,
        revision=revision,
        token=token,
    )
    reloaded = Dataset.from_list(reloaded.to_list(), features=PREDICTION_FEATURES)
    warehouse_audit = validate_warehouse_split(reloaded, golden_cases)
    reloaded_keys = {warehouse_key(row) for row in reloaded}
    missing_after_push = [
        warehouse_key(row) for row in predictions if warehouse_key(row) not in reloaded_keys
    ]
    if missing_after_push:
        raise AssertionError(
            f"Post-push reload thiếu {len(missing_after_push)} incoming row."
        )
    print(
        "Post-push exact-revision warehouse audit: PASS; "
        f"dataset={PREDICTION_WAREHOUSE_ID}@{revision}; "
        f"merge={final_merge_stats}; warehouse={warehouse_audit}."
    )
    return revision


def main() -> None:
    args = parse_args()
    validate_runtime_args(args)
    identity = parse_model_identity(args.model_id, expected_domain=args.domain)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise ValueError("Cần HF_TOKEN để đọc private model/benchmark.")

    model_revision, adapter_config = resolve_and_validate_model(
        identity, args.model_revision, token
    )
    golden_cases = load_golden_calibration(args, token)
    warehouse, warehouse_revision = load_warehouse_split(token)
    validate_warehouse_split(warehouse, golden_cases)
    selected_cases = (
        golden_cases.select(range(args.limit))
        if args.limit is not None
        else golden_cases
    )
    cases, skipped_rows = select_pending_cases(
        selected_cases, warehouse, identity, model_revision
    )
    print(
        f"Warehouse preflight: {PREDICTION_WAREHOUSE_ID}"
        f"@{warehouse_revision or '<new-repo>'}; existing_rows={len(warehouse)}; "
        f"selected_rows={len(selected_cases)}; completed_for_model={skipped_rows}; "
        f"pending={len(cases)}."
    )
    if len(cases) == 0:
        print("Không còn row pending cho exact model/protocol này; không inference/push.")
        return
    tokenizer = configure_inference_tokenizer(token)
    prompts, input_token_counts = prepare_prompts(
        cases,
        identity,
        tokenizer,
        max_model_len=args.max_model_len,
        max_tokens=args.max_tokens,
    )
    decoding = decoding_config(args, tokenizer.eos_token_id)
    print(
        f"Preflight PASS: {identity.scenario_id}/{identity.checkpoint_role}; "
        f"model={identity.model_id}@{model_revision}; rows={len(cases)}."
    )
    print(
        f"Prompt contract: target={identity.target_format}; view=V1-G; "
        f"padding_side={tokenizer.padding_side}; truncate=False; "
        f"input_tokens min/max={min(input_token_counts)}/{max(input_token_counts)}."
    )
    print(
        "vLLM config: dtype=bfloat16; "
        f"gpu_memory_utilization={args.gpu_memory_utilization}; "
        f"max_model_len={args.max_model_len}; max_tokens={args.max_tokens}; "
        f"max_num_seqs={args.max_num_seqs}; tensor_parallel={args.tensor_parallel_size}."
    )
    if args.validate_only:
        print("Validation only: không import model weights/vLLM và không ghi Hub.")
        return

    request_outputs = run_vllm_generation(
        prompts,
        identity,
        model_revision,
        args,
        token,
        tokenizer.eos_token_id,
    )
    vllm_version = importlib.metadata.version("vllm")
    predictions = materialize_predictions(
        cases,
        prompts,
        input_token_counts,
        request_outputs,
        identity,
        model_revision,
        args.benchmark_revision,
        decoding,
        vllm_version,
    )
    audit = validate_prediction_dataset(
        predictions,
        cases,
        prompts,
        identity,
        model_revision,
        args.benchmark_revision,
        decoding,
    )
    print(f"Prediction validation: PASS; {audit}")
    push_predictions_to_warehouse(
        predictions=predictions,
        args=args,
        identity=identity,
        model_revision=model_revision,
        adapter_config=adapter_config,
        cases=cases,
        golden_cases=golden_cases,
        decoding=decoding,
        prediction_audit=audit,
        token=token,
    )


if __name__ == "__main__":
    main()
