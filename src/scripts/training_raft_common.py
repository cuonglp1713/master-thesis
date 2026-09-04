"""Các hàm dùng chung để train các scenario RAFT.

Mỗi domain chỉ cần khai báo prompt và các giá trị khác biệt trong file training
riêng. Module này giữ chung data cleaning, deterministic document shuffling,
IQR, tokenization, QLoRA và Trainer. ``document_mode`` tách riêng đường dữ liệu
P100 (G+D1+D2), family PMIX ba-docs với tỷ lệ P do config khai báo, P100
năm-docs (G+D1+D2+D3+D4), và PMIX năm-docs (G+D1..D4 hoặc D1..D5);
recipe train giữ nguyên. ``target_format`` tách opt-in S7 Answer-only
khỏi target CoT+Answer mặc định; các config cũ không khai báo field này nên
vẫn đi qua đúng code path và prompt trước đây. Legacy mode name của P80
ba-docs vẫn được hỗ trợ để không đổi config hoặc artifact manifest của
các run đã hoàn thành.
"""

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import unicodedata
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import partial
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset
from transformers import AutoTokenizer, DataCollatorForLanguageModeling


MODEL_BASE = "meta-llama/Llama-3.1-8B"
MODEL_REVISION = "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"
LORA_RANK = 64
LORA_ALPHA = 256
SHUFFLE_SEED = 17
IQR_MULTIPLIER = 1.5
EOS_TOKEN = "<|end_of_text|>"
TRAIN_BATCH_SIZE = 2
EVAL_BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 2
LEARNING_RATE = 2e-5
EVAL_STEPS = 1_000
SAVE_STEPS = 500
SAVE_TOTAL_LIMIT = 3
NUM_TRAIN_EPOCHS = 1
MIN_EVAL_SIZE = 1_000
ATTN_IMPLEMENTATION = "sdpa"
# SFT/causal-LM training dùng right padding. Với batched model.generate(), tạo
# tokenizer inference riêng và chuyển sang left padding.
TRAINING_PADDING_SIDE = "right"
DOCUMENT_COLUMNS = ["golden_context", "distractor_1", "distractor_2"]
REQUIRED_SOURCE_COLUMNS = ["source_row_id"] + DOCUMENT_COLUMNS + [
    "question",
    "CoT",
    "answer",
]
PMIX_DOCUMENT_COLUMNS = DOCUMENT_COLUMNS + ["distractor_3"]
PMIX_REQUIRED_SOURCE_COLUMNS = ["source_row_id"] + PMIX_DOCUMENT_COLUMNS + [
    "has_gold",
    "question",
    "CoT",
    "answer",
]
PMIX_3DOCS_DOCUMENT_MODES = {"raft_pmix_3docs", "raft_pmix_p80_3docs"}
PMIX_5DOCS_DOCUMENT_MODE = "raft_pmix_5docs"
PMIX_DOCUMENT_MODES = {*PMIX_3DOCS_DOCUMENT_MODES, PMIX_5DOCS_DOCUMENT_MODE}
P100_5DOCS_DOCUMENT_MODE = "raft_p100_5docs"
P100_5DOCS_DOCUMENT_COLUMNS = PMIX_DOCUMENT_COLUMNS + ["distractor_4"]
P100_5DOCS_ORDER_LABELS = ("G", "D1", "D2", "D3", "D4")
P100_5DOCS_REQUIRED_SOURCE_COLUMNS = [
    "source_row_id",
    *P100_5DOCS_DOCUMENT_COLUMNS,
    "context",
    "has_gold",
    "gold_percent",
    "document_count",
    "document_order",
    "gold_position",
    "target_unchanged_from_source",
    "target_may_reference_removed_gold",
    "scenario",
    "question",
    "CoT",
    "answer",
]
PMIX_5DOCS_DOCUMENT_COLUMNS = P100_5DOCS_DOCUMENT_COLUMNS + ["distractor_5"]
PMIX_5DOCS_REQUIRED_SOURCE_COLUMNS = [
    "source_row_id",
    *PMIX_5DOCS_DOCUMENT_COLUMNS,
    "context",
    "has_gold",
    "gold_percent",
    "document_count",
    "document_order",
    "parent_document_order",
    "gold_position",
    "replacement_position",
    "target_unchanged_from_source",
    "target_may_reference_removed_gold",
    "scenario",
    "question",
    "CoT",
    "answer",
]
COT_ANSWER_TARGET_FORMAT = "cot_answer"
ANSWER_ONLY_TARGET_FORMAT = "answer_only"
SUPPORTED_TARGET_FORMATS = {
    COT_ANSWER_TARGET_FORMAT,
    ANSWER_ONLY_TARGET_FORMAT,
}
ANSWER_ONLY_PMIX_5DOCS_REQUIRED_SOURCE_COLUMNS = [
    column for column in PMIX_5DOCS_REQUIRED_SOURCE_COLUMNS if column != "CoT"
] + [
    "answer_unchanged_from_source",
    "target_format",
    "cot_in_target",
    "cot_removed_from_parent",
    "target_format_changed_from_parent",
    "parent_scenario",
    "parent_dataset",
    "parent_revision",
    "source_cot_sha256",
    "parent_target_sha256",
    "parent_row_sha256",
]
REQUIRED_COLUMNS = ["context", "question", "CoT", "answer"]
TRAINING_COLUMNS = REQUIRED_COLUMNS + ["max_length"]
ANSWER_ONLY_REQUIRED_COLUMNS = ["context", "question", "answer"]
INVALID_TARGET_VALUES = {
    "",
    "null",
    "none",
    "nan",
    "-",
    "n/a",
    "na",
    "ngữ cảnh không giá trị",
}


@dataclass(frozen=True)
class DomainTrainingConfig:
    domain: str
    dataset_id: str
    dataset_revision: str | None
    train_size: int
    instruction_intro: str
    benchmark_dataset_id: str | None = None
    benchmark_dataset_revision: str | None = None
    min_question_chars: int = 10
    document_mode: str = "q_g_d1_d2"
    scenario_name: str = "Q_G_D1_D2_CoT_A"
    version_prefix: str = "Q_G_D1_D2_CoT_A"
    mix_gold_percent: int | None = None
    require_complete_canonical_train: bool = True
    train_batch_size: int = TRAIN_BATCH_SIZE
    eval_batch_size: int = EVAL_BATCH_SIZE
    gradient_accumulation_steps: int = GRADIENT_ACCUMULATION_STEPS
    expected_records_after_deduplication: int | None = None
    target_format: str = COT_ANSWER_TARGET_FORMAT
    parent_dataset_id: str | None = None
    parent_dataset_revision: str | None = None
    expected_gold_records_after_deduplication: int | None = None
    expected_no_gold_records_after_deduplication: int | None = None

    @property
    def version(self):
        return f"{self.version_prefix}-{self.domain}-Instruct"

    @property
    def output_dir(self):
        return f"models/Llama3.1-8B-{self.version}"

    @property
    def hub_model_id(self):
        return f"strongpear/Llama3.1-8B-{self.version}-r{LORA_RANK}"

    @property
    def wandb_run_name(self):
        return f"Llama3.1-8B-{self.version}-r{LORA_RANK}"

    @property
    def artifact_slug(self):
        return self.domain.casefold()

    @property
    def artifact_scenario_slug(self):
        if self.document_mode == "q_g_d1_d2":
            return "q_g_d1_d2"
        return self.scenario_name.casefold()


def target_columns_for_config(config):
    """Return the causal-LM text columns without changing legacy constants."""
    if config.target_format == ANSWER_ONLY_TARGET_FORMAT:
        return ANSWER_ONLY_REQUIRED_COLUMNS
    return REQUIRED_COLUMNS


def training_columns_for_config(config):
    return target_columns_for_config(config) + ["max_length"]


def parse_args(config):
    parser = argparse.ArgumentParser(
        description=(
            f"QLoRA Llama 3.1 8B cho {config.domain}, scenario "
            f"{config.scenario_name}."
        )
    )
    parser.add_argument("--dataset-id", default=config.dataset_id)
    parser.add_argument("--dataset-revision", default=config.dataset_revision)
    parser.add_argument("--dataset-split", default="train")
    parser.add_argument(
        "--benchmark-dataset-id",
        default=config.benchmark_dataset_id,
        help=(
            "Canonical benchmark DatasetDict. Split train quyết định sample "
            "được phép train; split test được dùng để audit leakage."
        ),
    )
    parser.add_argument(
        "--benchmark-dataset-revision",
        default=config.benchmark_dataset_revision,
    )
    parser.add_argument("--benchmark-train-split", default="train")
    parser.add_argument("--benchmark-test-split", default="test")
    parser.add_argument(
        "--dataset-file",
        default=None,
        help="Parquet local thay cho Hub dataset; chủ yếu dùng với --validate-only.",
    )
    parser.add_argument("--model-base", default=MODEL_BASE)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--output-dir", default=config.output_dir)
    parser.add_argument("--hub-model-id", default=config.hub_model_id)
    parser.add_argument(
        "--max-length",
        type=int,
        default=None,
        help=(
            "Override thủ công max_length. Mặc định lấy upper fence "
            "Q3 + 1.5*IQR; nếu chưa đủ fixed train/eval budget thì tự nâng "
            "đến threshold nhỏ nhất phù hợp (theo từng stratum với PMIX)."
        ),
    )
    parser.add_argument(
        "--iqr-multiplier",
        type=float,
        default=IQR_MULTIPLIER,
        help="Hệ số k trong upper fence Q3 + k*IQR; mặc định 1.5.",
    )
    parser.add_argument(
        "--artifacts-dir",
        default=None,
        help="Nơi lưu histogram và JSON thống kê; mặc định <output-dir>/data_stats.",
    )
    parser.add_argument("--train-size", type=int, default=config.train_size)
    parser.add_argument(
        "--min-eval-size",
        type=int,
        default=MIN_EVAL_SIZE,
        help="Số validation record tối thiểu sau cleaning/IQR; mặc định 1.000.",
    )
    parser.add_argument(
        "--min-question-chars",
        type=int,
        default=config.min_question_chars,
        help="Loại câu hỏi ngắn bất thường; mặc định 10 ký tự.",
    )
    parser.add_argument(
        "--deduplicate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mặc định loại exact duplicate trước khi chia train/eval.",
    )
    parser.add_argument(
        "--shuffle-documents",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Dùng document order deterministic của scenario. Tắt cờ để giữ "
            "thứ tự canonical G,D1,... (chủ yếu phục vụ ablation/debug)."
        ),
    )
    parser.add_argument(
        "--train-batch-size",
        type=int,
        default=config.train_batch_size,
        help="Micro-batch training mỗi GPU; lấy mặc định theo domain/length.",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=config.eval_batch_size,
        help="Batch evaluation mỗi GPU; lấy mặc định theo domain/length.",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=config.gradient_accumulation_steps,
        help="Điều chỉnh cùng micro-batch để giữ effective batch bằng 4.",
    )
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--eval-steps", type=int, default=EVAL_STEPS)
    parser.add_argument("--save-steps", type=int, default=SAVE_STEPS)
    parser.add_argument("--save-total-limit", type=int, default=SAVE_TOTAL_LIMIT)
    parser.add_argument(
        "--attn-implementation",
        default=ATTN_IMPLEMENTATION,
        choices=["eager", "sdpa", "flash_attention_2"],
        help="Mặc định SDPA; không cần cài flash-attn riêng trên PyTorch/H200.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Chỉ đọc N record đầu để smoke test; không dùng cho training chính.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Kiểm tra schema, IQR, tokenization và collator mà không load weights 8B.",
    )
    parser.add_argument(
        "--push-to-hub",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Mặc định chỉ đẩy hai adapter cuối best-eval-loss/last-full-epoch; "
            "rolling checkpoint chỉ lưu local để tránh upload ở mỗi save step."
        ),
    )
    parser.add_argument(
        "--hub-private-repo",
        action="store_true",
        help="Tạo model repo private; notebook gốc dùng public.",
    )
    parser.add_argument(
        "--wandb",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mặc định ghi log W&B giống notebook gốc.",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Đường dẫn checkpoint Trainer nếu cần chạy tiếp.",
    )
    parser.add_argument(
        "--best-output-dir",
        default=None,
        help="Mặc định <output-dir>-best-eval-loss.",
    )
    parser.add_argument(
        "--last-output-dir",
        default=None,
        help="Mặc định <output-dir>-last-full-epoch.",
    )
    parser.add_argument(
        "--hub-best-model-id",
        default=None,
        help="Mặc định <hub-model-id>-best-eval-loss.",
    )
    parser.add_argument(
        "--hub-last-model-id",
        default=None,
        help="Mặc định <hub-model-id>-last-full-epoch.",
    )
    parser.add_argument(
        "--wandb-run-name",
        default=None,
        help="Mặc định thêm hậu tố full-epoch-bs2-ga2-bf16 vào tên domain run.",
    )
    return parser.parse_args()


def get_hf_token():
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def finalize_runtime_args(args, config):
    supported_document_modes = {
        "q_g_d1_d2",
        P100_5DOCS_DOCUMENT_MODE,
        *PMIX_DOCUMENT_MODES,
    }
    if config.document_mode not in supported_document_modes:
        raise ValueError(f"document_mode không hỗ trợ: {config.document_mode}")
    if config.target_format not in SUPPORTED_TARGET_FORMATS:
        raise ValueError(f"target_format không hỗ trợ: {config.target_format}")
    if config.target_format == ANSWER_ONLY_TARGET_FORMAT:
        if config.document_mode != PMIX_5DOCS_DOCUMENT_MODE:
            raise ValueError(
                "Answer-only hiện chỉ hỗ trợ S7 document_mode=raft_pmix_5docs."
            )
        if not config.parent_dataset_id or not re.fullmatch(
            r"[0-9a-f]{40}", str(config.parent_dataset_revision or "")
        ):
            raise ValueError(
                "S7 Answer-only phải pin parent_dataset_id và exact 40-char "
                "parent_dataset_revision."
            )
        expected_strata = (
            config.expected_gold_records_after_deduplication,
            config.expected_no_gold_records_after_deduplication,
        )
        if config.expected_records_after_deduplication is None or any(
            value is None or value <= 0 for value in expected_strata
        ):
            raise ValueError(
                "S7 Answer-only phải khóa exact total/gold/no-gold counts sau dedup."
            )
        if sum(expected_strata) != config.expected_records_after_deduplication:
            raise ValueError(
                "S7 Answer-only expected gold/no-gold không khớp total sau dedup."
            )
    if config.document_mode in PMIX_DOCUMENT_MODES:
        if config.mix_gold_percent is None or not 0 < config.mix_gold_percent < 100:
            raise ValueError(
                "PMIX cần mix_gold_percent nằm trong khoảng (0, 100)."
            )
    elif config.mix_gold_percent is not None:
        raise ValueError("mix_gold_percent chỉ dùng cho document_mode PMIX.")

    positive_integer_fields = [
        "train_batch_size",
        "eval_batch_size",
        "gradient_accumulation_steps",
        "eval_steps",
        "save_steps",
        "save_total_limit",
        "train_size",
        "min_eval_size",
    ]
    for field_name in positive_integer_fields:
        if getattr(args, field_name) <= 0:
            raise ValueError(f"--{field_name.replace('_', '-')} phải lớn hơn 0.")
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate phải lớn hơn 0.")
    if args.model_base != MODEL_BASE and args.model_revision == MODEL_REVISION:
        # Revision mặc định chỉ thuộc official Meta repo. Cho phép smoke test
        # với model-base khác mà không vô tình gửi SHA không tồn tại.
        args.model_revision = None
    if args.eval_steps % args.save_steps != 0:
        raise ValueError(
            "--eval-steps phải chia hết cho --save-steps để mọi best eval step "
            "đều có checkpoint tương ứng."
        )
    if args.save_total_limit < 2:
        raise ValueError(
            "--save-total-limit phải >= 2 để giữ được best checkpoint và recent checkpoint."
        )

    args.best_output_dir = args.best_output_dir or f"{args.output_dir}-best-eval-loss"
    args.last_output_dir = args.last_output_dir or f"{args.output_dir}-last-full-epoch"
    args.hub_best_model_id = (
        args.hub_best_model_id or f"{args.hub_model_id}-best-eval-loss"
    )
    args.hub_last_model_id = (
        args.hub_last_model_id or f"{args.hub_model_id}-last-full-epoch"
    )
    args.wandb_run_name = args.wandb_run_name or (
        f"{config.wandb_run_name}-full-epoch-"
        f"bs{args.train_batch_size}-ga{args.gradient_accumulation_steps}-bf16"
    )

    artifact_paths = {
        Path(args.output_dir).resolve(),
        Path(args.best_output_dir).resolve(),
        Path(args.last_output_dir).resolve(),
    }
    if len(artifact_paths) != 3:
        raise ValueError("output-dir, best-output-dir và last-output-dir phải khác nhau.")
    if args.hub_best_model_id == args.hub_last_model_id:
        raise ValueError("hub-best-model-id và hub-last-model-id phải khác nhau.")
    return args


def validate_final_artifact_targets(args):
    """Fail sớm để không train nhiều giờ rồi mới phát hiện đè artifact cũ."""
    rolling_dir = Path(args.output_dir)
    old_checkpoints = (
        sorted(rolling_dir.glob("checkpoint-*")) if rolling_dir.is_dir() else []
    )
    if old_checkpoints and not args.resume_from_checkpoint:
        preview = ", ".join(path.name for path in old_checkpoints[:3])
        raise FileExistsError(
            f"Rolling output còn checkpoint cũ ({preview}) nhưng không truyền "
            "--resume-from-checkpoint. Hãy chủ động di chuyển/xóa run cũ hoặc "
            "resume từ đúng checkpoint để tránh trộn hai run."
        )
    if args.resume_from_checkpoint and not Path(args.resume_from_checkpoint).is_dir():
        raise FileNotFoundError(
            f"Không tìm thấy --resume-from-checkpoint: {args.resume_from_checkpoint}"
        )

    for role, directory in (
        ("best-eval-loss", args.best_output_dir),
        ("last-full-epoch", args.last_output_dir),
    ):
        path = Path(directory)
        if path.exists() and any(path.iterdir()):
            raise FileExistsError(
                f"Thư mục artifact {role} đã có dữ liệu: {path}. "
                "Hãy đổi đường dẫn hoặc chủ động di chuyển/xóa bản cũ trước khi train."
            )


def require_hf_token_for_upload(args, token):
    if args.push_to_hub and not token:
        raise ValueError(
            "--push-to-hub đang bật nhưng chưa có HF_TOKEN hoặc "
            "HUGGING_FACE_HUB_TOKEN."
        )


def validate_hub_revision_pins(args):
    """Never train from a mutable dataset HEAD or an ambiguous benchmark revision."""
    if args.dataset_file:
        return
    revisions = {
        "dataset-revision": args.dataset_revision,
        "benchmark-dataset-revision": args.benchmark_dataset_revision,
    }
    invalid = {
        name: value
        for name, value in revisions.items()
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value)
    }
    if invalid:
        raise ValueError(
            "Hub training bắt buộc pin exact 40-char revisions; "
            f"invalid={invalid}. Sau data processing, truyền "
            "--dataset-revision <SHA> rồi mới validate/train."
        )


def validate_gpu_runtime(args):
    """Fail sớm trước data preprocessing nếu CUDA/BF16/QLoRA chưa sẵn sàng."""
    import torch

    gpu_count = torch.cuda.device_count()
    if gpu_count == 0:
        raise RuntimeError("Không tìm thấy GPU CUDA; chỉ dùng --validate-only trên CPU.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU/PyTorch hiện tại không hỗ trợ BF16 training.")

    try:
        import bitsandbytes
        import peft
        import transformers
    except ImportError as error:
        raise RuntimeError(
            "Thiếu dependency QLoRA: transformers/peft/bitsandbytes."
        ) from error

    print(
        "Runtime versions: "
        f"torch={torch.__version__}, transformers={transformers.__version__}, "
        f"peft={peft.__version__}, bitsandbytes={bitsandbytes.__version__}"
    )
    for index in range(gpu_count):
        properties = torch.cuda.get_device_properties(index)
        total_memory_mb = properties.total_memory // (1024 * 1024)
        print(
            f"GPU {index}: {properties.name}; VRAM={total_memory_mb:,} MiB; "
            f"capability={properties.major}.{properties.minor}"
        )


def validate_training_schedule(train_records, args):
    """Khóa update/eval/save schedule trước khi load model 8B."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 0:
        raise ValueError("WORLD_SIZE phải lớn hơn 0.")
    effective_global_batch = (
        args.train_batch_size
        * args.gradient_accumulation_steps
        * world_size
    )
    if train_records % effective_global_batch != 0:
        raise ValueError(
            f"train_records={train_records:,} không chia hết effective global "
            f"batch={effective_global_batch}; hãy chốt lại train_size để số "
            "optimizer steps deterministic."
        )
    update_steps = train_records // effective_global_batch
    evaluation_count = update_steps // args.eval_steps
    if evaluation_count == 0:
        raise ValueError(
            f"Chỉ có {update_steps:,} update steps nhưng eval_steps="
            f"{args.eval_steps:,}; sẽ không có best-eval-loss checkpoint."
        )
    print(
        "Training schedule: "
        f"records={train_records:,}, effective_global_batch="
        f"{effective_global_batch}, update_steps={update_steps:,}, "
        f"scheduled_evaluations={evaluation_count:,}, "
        f"save_every={args.save_steps:,}."
    )
    return update_steps


def load_source_dataset(args, token, config):
    if args.dataset_file:
        dataset_path = Path(args.dataset_file)
        if not dataset_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy dataset file: {dataset_path}")
        dataset = load_dataset(
            "parquet",
            data_files={"train": str(dataset_path)},
            split="train",
        )
    else:
        dataset = load_dataset(
            args.dataset_id,
            split=args.dataset_split,
            revision=args.dataset_revision,
            token=token,
        )
        if args.benchmark_dataset_id:
            benchmark_train = load_dataset(
                args.benchmark_dataset_id,
                split=args.benchmark_train_split,
                revision=args.benchmark_dataset_revision,
                token=token,
            )
            benchmark_test = load_dataset(
                args.benchmark_dataset_id,
                split=args.benchmark_test_split,
                revision=args.benchmark_dataset_revision,
                token=token,
            )
            dataset = align_scenario_to_canonical_train(
                dataset,
                benchmark_train,
                benchmark_test,
                args.benchmark_dataset_id,
                require_complete_canonical_train=(
                    config.require_complete_canonical_train
                ),
            )

    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit phải lớn hơn 0.")
        dataset = dataset.select(range(min(args.limit, len(dataset))))
    return dataset


def normalize_identity_text(value):
    text = unicodedata.normalize("NFC", str(value or ""))
    return " ".join(text.split()).strip().casefold()


def qg_identity(context, question):
    payload = json.dumps(
        [normalize_identity_text(context), normalize_identity_text(question)],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def canonical_qg_by_source_id(dataset, benchmark_id, split_name):
    required = {"source_row_id", "context", "question"}
    missing = sorted(required - set(dataset.column_names))
    if missing:
        raise ValueError(
            f"{benchmark_id}[{split_name}] thiếu cột canonical: "
            + ", ".join(missing)
        )
    if len(dataset) == 0:
        raise ValueError(f"{benchmark_id}[{split_name}] rỗng.")

    identities = {}
    for source_row_id, context, question in zip(
        dataset["source_row_id"], dataset["context"], dataset["question"]
    ):
        source_row_id = int(source_row_id)
        if source_row_id in identities:
            raise ValueError(
                f"{benchmark_id}[{split_name}] có source_row_id trùng: "
                f"{source_row_id}."
            )
        identities[source_row_id] = qg_identity(context, question)
    return identities


def align_scenario_to_canonical_train(
    dataset,
    benchmark_train,
    benchmark_test,
    benchmark_id,
    require_complete_canonical_train=True,
):
    """Whitelist scenario rows bằng canonical train và audit test leakage."""
    scenario_required = {"source_row_id", "golden_context", "question"}
    missing_scenario = sorted(scenario_required - set(dataset.column_names))
    if missing_scenario:
        raise ValueError(
            "Training dataset không thể áp dụng canonical holdout vì thiếu cột: "
            + ", ".join(missing_scenario)
        )

    train_qg_by_source_id = canonical_qg_by_source_id(
        benchmark_train, benchmark_id, "train"
    )
    test_qg_by_source_id = canonical_qg_by_source_id(
        benchmark_test, benchmark_id, "test"
    )
    train_source_ids = set(train_qg_by_source_id)
    test_source_ids = set(test_qg_by_source_id)
    overlapping_source_ids = train_source_ids & test_source_ids
    if overlapping_source_ids:
        raise ValueError(
            f"{benchmark_id} có {len(overlapping_source_ids):,} source_row_id "
            "xuất hiện ở cả train và test."
        )
    train_qg = set(train_qg_by_source_id.values())
    test_qg = set(test_qg_by_source_id.values())
    overlapping_qg = train_qg & test_qg
    if overlapping_qg:
        raise ValueError(
            f"{benchmark_id} có {len(overlapping_qg):,} normalized Q+G "
            "xuất hiện ở cả train và test."
        )

    scenario_source_ids = {int(value) for value in dataset["source_row_id"]}
    missing_train_ids = train_source_ids - scenario_source_ids
    if missing_train_ids and require_complete_canonical_train:
        preview = ", ".join(str(value) for value in sorted(missing_train_ids)[:5])
        raise ValueError(
            f"Training scenario thiếu {len(missing_train_ids):,} canonical train "
            f"source_row_id (ví dụ: {preview}). Dataset/revision không cùng nguồn "
            "hoặc scenario view chưa được dựng đầy đủ."
        )

    before = len(dataset)

    def keep_training_row(source_row_id, golden_context, question):
        source_row_id = int(source_row_id)
        sample_qg = qg_identity(golden_context, question)
        return train_qg_by_source_id.get(source_row_id) == sample_qg

    dataset = dataset.filter(
        keep_training_row,
        input_columns=["source_row_id", "golden_context", "question"],
        desc="Aligning scenario to canonical train",
    )
    expected_rows = len(benchmark_train) if require_complete_canonical_train else before
    if len(dataset) != expected_rows:
        raise AssertionError(
            "Scenario sau canonical whitelist sai số lượng: "
            f"expected={expected_rows:,}, actual={len(dataset):,}."
        )

    remaining_source_ids = {int(value) for value in dataset["source_row_id"]}
    if remaining_source_ids & test_source_ids:
        raise AssertionError("Canonical test source_row_id lọt vào training pool.")
    remaining_qg = {
        qg_identity(context, question)
        for context, question in zip(
            dataset["golden_context"], dataset["question"]
        )
    }
    if remaining_qg & test_qg:
        raise AssertionError("Canonical test Q+G lọt vào training pool.")

    removed = before - len(dataset)
    print(
        f"Canonical alignment: giữ đúng {len(dataset):,}/{before:,} scenario "
        f"row thuộc {benchmark_id}[train], loại {removed:,}; audit "
        f"{len(benchmark_test):,} test row: PASS; canonical train coverage="
        f"{len(scenario_source_ids & train_source_ids):,}/{len(train_source_ids):,}."
    )
    return dataset


def source_columns_for_config(config):
    if config.document_mode == PMIX_5DOCS_DOCUMENT_MODE:
        if config.target_format == ANSWER_ONLY_TARGET_FORMAT:
            return ANSWER_ONLY_PMIX_5DOCS_REQUIRED_SOURCE_COLUMNS
        return PMIX_5DOCS_REQUIRED_SOURCE_COLUMNS
    if config.document_mode == P100_5DOCS_DOCUMENT_MODE:
        return P100_5DOCS_REQUIRED_SOURCE_COLUMNS
    if config.document_mode in PMIX_3DOCS_DOCUMENT_MODES:
        return PMIX_REQUIRED_SOURCE_COLUMNS
    return REQUIRED_SOURCE_COLUMNS


def validate_source_schema(dataset, config):
    required_columns = source_columns_for_config(config)
    missing = [
        column for column in required_columns if column not in dataset.column_names
    ]
    if missing:
        raise ValueError("Dataset thiếu các cột dùng để train: " + ", ".join(missing))
    if (
        config.target_format == ANSWER_ONLY_TARGET_FORMAT
        and "CoT" in dataset.column_names
    ):
        raise ValueError("S7 Answer-only training dataset không được chứa cột CoT.")
    if len(dataset) == 0:
        raise ValueError("Dataset không có record nào.")


def create_instruction_from_values(context, question, cot, answer, config):
    """Phần sau đoạn mở đầu giống hệt các notebook WIKI và MEDICAL."""
    if config.target_format == ANSWER_ONLY_TARGET_FORMAT:
        return f"""{config.instruction_intro} Hãy:
- Phân tích và sử dụng thông tin phù hợp từ các ngữ cảnh để trả lời câu hỏi
- Trả lời trực tiếp, ngắn gọn và đầy đủ
- Trích dẫn nguồn cụ thể khi cần thiết
- Thừa nhận khi ngữ cảnh không đủ thông tin
- Không trình bày chuỗi suy luận nội bộ

Hãy tuân theo format:
Câu trả lời: <câu trả lời cuối cùng>

Ngữ cảnh: {context}
Câu hỏi: {question}
Câu trả lời: {answer}"""
    return f"""{config.instruction_intro} Hãy:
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
Suy luận: {cot}
Câu trả lời: {answer}"""


def create_instruction(row, config):
    return create_instruction_from_values(
        row.context,
        row.question,
        getattr(row, "CoT", None),
        row.answer,
        config,
    )


def configure_tokenizer(model_base, model_revision, token):
    tokenizer = AutoTokenizer.from_pretrained(
        model_base,
        revision=model_revision,
        token=token,
    )
    tokenizer.padding_side = TRAINING_PADDING_SIDE
    tokenizer.add_eos_token = True
    tokenizer.pad_token = "<|finetune_right_pad_id|>"
    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer không nhận diện được <|finetune_right_pad_id|>.")
    return tokenizer


def calculate_length_statistics(
    lengths,
    iqr_multiplier,
    manual_max_length=None,
    minimum_records_to_keep=None,
    minimum_pool_max_length=None,
):
    if iqr_multiplier <= 0:
        raise ValueError("--iqr-multiplier phải lớn hơn 0.")
    if manual_max_length is not None and manual_max_length <= 0:
        raise ValueError("--max-length phải lớn hơn 0.")

    q1 = float(lengths.quantile(0.25))
    median = float(lengths.quantile(0.50))
    q3 = float(lengths.quantile(0.75))
    iqr = q3 - q1
    upper_fence = q3 + iqr_multiplier * iqr
    iqr_max_length = math.ceil(upper_fence)
    if minimum_records_to_keep is not None:
        if minimum_records_to_keep <= 0:
            raise ValueError("minimum_records_to_keep phải lớn hơn 0.")
        if minimum_records_to_keep > len(lengths):
            raise ValueError(
                f"Cần giữ tối thiểu {minimum_records_to_keep:,} record nhưng "
                f"pool trước IQR chỉ có {len(lengths):,}."
            )
        if minimum_pool_max_length is None:
            # Nth order statistic: threshold nhỏ nhất có thể giữ tối thiểu đúng
            # train_size + min_eval_size. Ties tại threshold có thể giữ thêm rows.
            minimum_pool_max_length = int(
                lengths.nsmallest(minimum_records_to_keep).max()
            )
        elif minimum_pool_max_length <= 0:
            raise ValueError("minimum_pool_max_length phải lớn hơn 0.")
    automatic_max_length = max(
        iqr_max_length,
        minimum_pool_max_length or iqr_max_length,
    )
    selected_max_length = (
        manual_max_length if manual_max_length is not None else automatic_max_length
    )
    if manual_max_length is not None:
        method = "manual"
    elif automatic_max_length > iqr_max_length:
        method = "iqr_upper_fence_with_minimum_pool_floor"
    else:
        method = "iqr_upper_fence"
    return {
        "method": method,
        "formula": (
            f"max(ceil(Q3 + {iqr_multiplier} * (Q3 - Q1)), "
            "minimum length threshold retaining train_size + min_eval_size)"
        ),
        "iqr_multiplier": iqr_multiplier,
        "min": int(lengths.min()),
        "q1": q1,
        "median": median,
        "q3": q3,
        "max": int(lengths.max()),
        "iqr": iqr,
        "iqr_upper_fence": upper_fence,
        "iqr_max_length": iqr_max_length,
        "minimum_records_to_keep": minimum_records_to_keep,
        "minimum_pool_max_length": minimum_pool_max_length,
        "automatic_max_length": automatic_max_length,
        "selected_max_length": selected_max_length,
    }


def save_length_artifacts(
    lengths,
    statistics,
    artifacts_dir,
    config,
    dataset_source,
    train_size,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    artifacts_path = Path(artifacts_dir)
    artifacts_path.mkdir(parents=True, exist_ok=True)
    prefix = f"{config.artifact_slug}_{config.artifact_scenario_slug}"
    histogram_path = artifacts_path / f"{prefix}_token_length_histogram.png"
    statistics_path = artifacts_path / f"{prefix}_token_length_stats.json"

    figure, axis = plt.subplots(figsize=(12, 6))
    sns.histplot(x=lengths, bins=50, kde=True, ax=axis)
    axis.axvline(
        statistics["selected_max_length"],
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"MAX_LENGTH = {statistics['selected_max_length']}",
    )
    axis.set_xlabel("training_sequence_token_length")
    axis.set_ylabel("Count")
    axis.set_title(
        f"{config.domain} {config.scenario_name} token-length distribution"
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(histogram_path, dpi=160)
    plt.close(figure)

    statistics["domain"] = config.domain
    statistics["dataset"] = dataset_source
    statistics["train_size"] = train_size
    statistics_path.write_text(
        json.dumps(statistics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Đã lưu histogram: {histogram_path}")
    print(f"Đã lưu thống kê: {statistics_path}")


def normalize_quality_value(value):
    return " ".join(str(value or "").split()).strip().casefold().rstrip(".")


def combine_documents(documents):
    return "\n\n".join(
        f"[Tài liệu {index}]\n{document}"
        for index, document in enumerate(documents, start=1)
    )


def _clean_q_g_d1_d2_dataframe(dataset, args):
    """Lọc record lỗi, deduplicate và tránh để golden luôn ở vị trí đầu."""
    if args.min_question_chars <= 0:
        raise ValueError("--min-question-chars phải lớn hơn 0.")
    dataframe = dataset.select_columns(REQUIRED_SOURCE_COLUMNS).to_pandas()
    initial_records = len(dataframe)

    empty_mask = dataframe[REQUIRED_SOURCE_COLUMNS[1:]].isna().any(axis=1)
    for column in REQUIRED_SOURCE_COLUMNS[1:]:
        empty_mask |= dataframe[column].astype(str).str.strip().eq("")

    cot_normalized = dataframe["CoT"].map(normalize_quality_value)
    answer_normalized = dataframe["answer"].map(normalize_quality_value)
    placeholder_mask = cot_normalized.isin(INVALID_TARGET_VALUES) | answer_normalized.isin(
        INVALID_TARGET_VALUES
    )
    short_question_mask = (
        dataframe["question"].astype(str).str.strip().str.len()
        < args.min_question_chars
    )
    invalid_mask = empty_mask | placeholder_mask | short_question_mask

    cleaning_statistics = {
        "records_initial": initial_records,
        "records_with_empty_required_field": int(empty_mask.sum()),
        "records_with_placeholder_target": int(placeholder_mask.sum()),
        "records_with_short_question": int(short_question_mask.sum()),
        "records_removed_by_quality_rules": int(invalid_mask.sum()),
        "min_question_chars": args.min_question_chars,
    }
    dataframe = dataframe.loc[~invalid_mask].reset_index(drop=True)

    records_before_deduplication = len(dataframe)
    if args.deduplicate:
        dataframe = dataframe.drop_duplicates(
            subset=DOCUMENT_COLUMNS + ["question", "CoT", "answer"],
            keep="first",
        ).reset_index(drop=True)
    cleaning_statistics["deduplicate_enabled"] = args.deduplicate
    cleaning_statistics["exact_duplicates_removed"] = (
        records_before_deduplication - len(dataframe)
    )

    combined_contexts = []
    golden_positions = []
    for row in dataframe.itertuples(index=False):
        documents = [row.golden_context, row.distractor_1, row.distractor_2]
        order = [0, 1, 2]
        if args.shuffle_documents:
            random.Random(SHUFFLE_SEED + int(row.source_row_id)).shuffle(order)
        ordered_documents = [documents[index] for index in order]
        combined_contexts.append(combine_documents(ordered_documents))
        golden_positions.append(order.index(0) + 1)

    dataframe["context"] = combined_contexts
    dataframe["golden_position"] = golden_positions
    position_counts = Counter(golden_positions)
    cleaning_statistics["shuffle_documents_enabled"] = args.shuffle_documents
    cleaning_statistics["golden_position_counts"] = {
        str(position): position_counts.get(position, 0) for position in (1, 2, 3)
    }
    cleaning_statistics["records_after_cleaning"] = len(dataframe)

    # Từ đây chỉ cần 4 cột giống input của notebook. Bỏ source_row_id và ba
    # context thành phần để không giữ đồng thời cả G/D1/D2 lẫn context đã ghép
    # trong RAM (đặc biệt đáng kể với WIKI ~150k record).
    dataframe = dataframe[REQUIRED_COLUMNS].copy()

    print(
        "Data cleaning: "
        f"{initial_records:,} -> {len(dataframe):,} records; "
        f"quality removed={cleaning_statistics['records_removed_by_quality_rules']:,}, "
        f"exact duplicates removed={cleaning_statistics['exact_duplicates_removed']:,}."
    )
    print(f"Golden document positions: {cleaning_statistics['golden_position_counts']}")
    return dataframe, cleaning_statistics


def _clean_raft_pmix_dataframe(dataset, args, config):
    """Dựng ba slots cho mọi PMIX P: có/không G, target luôn giữ nguyên."""
    if args.min_question_chars <= 0:
        raise ValueError("--min-question-chars phải lớn hơn 0.")

    dataframe = dataset.select_columns(PMIX_REQUIRED_SOURCE_COLUMNS).to_pandas()
    initial_records = len(dataframe)
    common_required = [
        "golden_context",
        "distractor_1",
        "distractor_2",
        "question",
        "CoT",
        "answer",
    ]
    empty_mask = dataframe[common_required].isna().any(axis=1)
    for column in common_required:
        empty_mask |= dataframe[column].astype(str).str.strip().eq("")

    valid_has_gold_mask = dataframe["has_gold"].notna() & dataframe[
        "has_gold"
    ].isin([True, False])
    no_gold_mask = valid_has_gold_mask & ~dataframe["has_gold"].astype(bool)
    missing_d3_mask = no_gold_mask & (
        dataframe["distractor_3"].isna()
        | dataframe["distractor_3"].astype(str).str.strip().eq("")
    )
    invalid_has_gold_mask = ~valid_has_gold_mask

    cot_normalized = dataframe["CoT"].map(normalize_quality_value)
    answer_normalized = dataframe["answer"].map(normalize_quality_value)
    placeholder_mask = cot_normalized.isin(INVALID_TARGET_VALUES) | answer_normalized.isin(
        INVALID_TARGET_VALUES
    )
    short_question_mask = (
        dataframe["question"].astype(str).str.strip().str.len()
        < args.min_question_chars
    )
    invalid_mask = (
        empty_mask
        | missing_d3_mask
        | invalid_has_gold_mask
        | placeholder_mask
        | short_question_mask
    )
    cleaning_statistics = {
        "records_initial": initial_records,
        "records_with_empty_common_field": int(empty_mask.sum()),
        "no_gold_records_with_missing_d3": int(missing_d3_mask.sum()),
        "records_with_invalid_has_gold": int(invalid_has_gold_mask.sum()),
        "records_with_placeholder_target": int(placeholder_mask.sum()),
        "records_with_short_question": int(short_question_mask.sum()),
        "records_removed_by_quality_rules": int(invalid_mask.sum()),
        "min_question_chars": args.min_question_chars,
    }
    dataframe = dataframe.loc[~invalid_mask].reset_index(drop=True)
    dataframe["has_gold"] = dataframe["has_gold"].astype(bool)

    # Duplicate identity phải dựa trên đúng ba documents nhìn thấy trong prompt.
    dataframe["selected_document_1"] = dataframe["golden_context"].where(
        dataframe["has_gold"], dataframe["distractor_1"]
    )
    dataframe["selected_document_2"] = dataframe["distractor_1"].where(
        dataframe["has_gold"], dataframe["distractor_2"]
    )
    dataframe["selected_document_3"] = dataframe["distractor_2"].where(
        dataframe["has_gold"], dataframe["distractor_3"]
    )

    records_before_deduplication = len(dataframe)
    mix_before_deduplication = dataframe["has_gold"].value_counts().to_dict()
    if args.deduplicate:
        deduplication_columns = [
            "selected_document_1",
            "selected_document_2",
            "selected_document_3",
            "question",
            "CoT",
            "answer",
        ]
        normalized_identity = dataframe[deduplication_columns].copy()
        for column in deduplication_columns:
            normalized_identity[column] = normalized_identity[column].map(
                normalize_identity_text
            )
        duplicate_mask = normalized_identity.duplicated(keep="first")
        dataframe = dataframe.loc[~duplicate_mask].reset_index(drop=True)
        del normalized_identity, duplicate_mask
    cleaning_statistics["deduplicate_enabled"] = args.deduplicate
    cleaning_statistics["exact_duplicates_removed"] = (
        records_before_deduplication - len(dataframe)
    )
    cleaning_statistics["mix_before_deduplication"] = {
        "gold": int(mix_before_deduplication.get(True, 0)),
        "no_gold": int(mix_before_deduplication.get(False, 0)),
    }

    combined_contexts = []
    golden_positions = []
    for row in dataframe.itertuples(index=False):
        documents = [
            row.selected_document_1,
            row.selected_document_2,
            row.selected_document_3,
        ]
        order = [0, 1, 2]
        if args.shuffle_documents:
            random.Random(SHUFFLE_SEED + int(row.source_row_id)).shuffle(order)
        ordered_documents = [documents[index] for index in order]
        combined_contexts.append(combine_documents(ordered_documents))
        golden_positions.append(order.index(0) + 1 if row.has_gold else 0)

    dataframe["context"] = combined_contexts
    dataframe["golden_position"] = golden_positions
    position_counts = Counter(golden_positions)
    mix_after_deduplication = dataframe["has_gold"].value_counts().to_dict()
    cleaning_statistics["shuffle_documents_enabled"] = args.shuffle_documents
    cleaning_statistics["golden_position_counts"] = {
        str(position): position_counts.get(position, 0) for position in (0, 1, 2, 3)
    }
    cleaning_statistics["mix_after_deduplication"] = {
        "gold": int(mix_after_deduplication.get(True, 0)),
        "no_gold": int(mix_after_deduplication.get(False, 0)),
    }
    cleaning_statistics["records_after_cleaning"] = len(dataframe)
    dataframe = dataframe[REQUIRED_COLUMNS + ["has_gold"]].copy()

    print(
        "Data cleaning PMIX: "
        f"{initial_records:,} -> {len(dataframe):,} records; "
        f"quality removed={cleaning_statistics['records_removed_by_quality_rules']:,}, "
        f"exact duplicates removed={cleaning_statistics['exact_duplicates_removed']:,}."
    )
    print(f"Golden/no-gold sau dedup: {cleaning_statistics['mix_after_deduplication']}")
    print(f"Golden document positions (0=no-gold): {cleaning_statistics['golden_position_counts']}")
    return dataframe, cleaning_statistics


def _parse_p100_5docs_order(value):
    order = tuple(part.strip() for part in str(value).split(","))
    if len(order) != 5 or set(order) != set(P100_5DOCS_ORDER_LABELS):
        raise ValueError(
            "S5 document_order phải là một hoán vị đúng của G,D1,D2,D3,D4; "
            f"nhận {value!r}."
        )
    return order


def _clean_raft_p100_5docs_dataframe(dataset, args, config):
    """Validate contract S5 rồi deduplicate theo components trước khi split.

    ``context`` đã được data-processing shuffle theo ``source_row_id``. Hai
    source row trùng nội dung có thể có document order khác nhau, vì vậy dùng
    chuỗi context để deduplicate sẽ bỏ sót semantic duplicates. Identity S5
    phải dựa trên tập{G,D1,D2,D3,D4} + Q/CoT/Answer và hoàn toàn độc lập
    với cả document order lẫn tên role/slot trong source metadata. Model chỉ
    nhìn thấy năm khối ``[Tài liệu n]``, không nhìn thấy nhãn G/D.
    """
    if args.min_question_chars <= 0:
        raise ValueError("--min-question-chars phải lớn hơn 0.")

    dataframe = dataset.select_columns(
        P100_5DOCS_REQUIRED_SOURCE_COLUMNS
    ).to_pandas()
    initial_records = len(dataframe)
    if dataframe["source_row_id"].duplicated().any():
        raise ValueError("S5 có source_row_id trùng trước data cleaning.")

    expected_scenario = config.scenario_name
    invalid_contract = {
        "scenario": ~dataframe["scenario"].eq(expected_scenario),
        "has_gold": ~dataframe["has_gold"].eq(True),
        "gold_percent": ~dataframe["gold_percent"].eq(100),
        "document_count": ~dataframe["document_count"].eq(5),
        "target_unchanged_from_source": ~dataframe[
            "target_unchanged_from_source"
        ].eq(True),
        "target_may_reference_removed_gold": ~dataframe[
            "target_may_reference_removed_gold"
        ].eq(False),
    }
    contract_failures = {
        name: int(mask.sum())
        for name, mask in invalid_contract.items()
        if int(mask.sum())
    }
    if contract_failures:
        raise ValueError(f"S5 metadata contract không hợp lệ: {contract_failures}.")

    quality_columns = P100_5DOCS_DOCUMENT_COLUMNS + [
        "context",
        "document_order",
        "question",
        "CoT",
        "answer",
    ]
    empty_mask = dataframe[quality_columns].isna().any(axis=1)
    for column in quality_columns:
        empty_mask |= dataframe[column].astype(str).str.strip().eq("")
    cot_normalized = dataframe["CoT"].map(normalize_quality_value)
    answer_normalized = dataframe["answer"].map(normalize_quality_value)
    placeholder_mask = cot_normalized.isin(
        INVALID_TARGET_VALUES
    ) | answer_normalized.isin(INVALID_TARGET_VALUES)
    short_question_mask = (
        dataframe["question"].astype(str).str.strip().str.len()
        < args.min_question_chars
    )
    invalid_quality_mask = empty_mask | placeholder_mask | short_question_mask
    cleaning_statistics = {
        "records_initial": initial_records,
        "records_with_empty_required_field": int(empty_mask.sum()),
        "records_with_placeholder_target": int(placeholder_mask.sum()),
        "records_with_short_question": int(short_question_mask.sum()),
        "records_removed_by_quality_rules": int(invalid_quality_mask.sum()),
        "min_question_chars": args.min_question_chars,
    }
    dataframe = dataframe.loc[~invalid_quality_mask].copy()

    label_to_column = {
        "G": "golden_context",
        "D1": "distractor_1",
        "D2": "distractor_2",
        "D3": "distractor_3",
        "D4": "distractor_4",
    }
    validated_orders = []
    for row in dataframe.itertuples(index=False):
        order = _parse_p100_5docs_order(row.document_order)
        documents_by_label = {
            label: getattr(row, column)
            for label, column in label_to_column.items()
        }
        normalized_documents = [
            normalize_identity_text(documents_by_label[label])
            for label in P100_5DOCS_ORDER_LABELS
        ]
        if len(set(normalized_documents)) != 5:
            raise ValueError(
                f"S5 source_row_id={row.source_row_id} có document trùng nhau."
            )
        expected_context = combine_documents(
            [documents_by_label[label] for label in order]
        )
        if row.context != expected_context:
            raise ValueError(
                f"S5 context/document_order lệch tại source_row_id={row.source_row_id}."
            )
        expected_gold_position = order.index("G") + 1
        if int(row.gold_position) != expected_gold_position:
            raise ValueError(
                f"S5 gold_position sai tại source_row_id={row.source_row_id}: "
                f"expected={expected_gold_position}, actual={row.gold_position}."
            )
        validated_orders.append(order)
    dataframe["validated_document_order"] = validated_orders

    # Sort trước khi keep='first' để canonical representative luôn là row có
    # source_row_id nhỏ nhất, không phụ thuộc Arrow shard/order khi reload Hub.
    dataframe = dataframe.sort_values("source_row_id", kind="stable")
    records_before_deduplication = len(dataframe)
    duplicate_mask = None
    if args.deduplicate:
        # Prompt không biểu diễn role G/D: cả năm documents chỉ mang nhãn
        # [Tài liệu 1..5]. Một số source duplicate đổi cả G role hoặc D slot,
        # nên identity phải dùng visible document set thay vì metadata roles.
        normalized_identity = dataframe[["question", "CoT", "answer"]].copy()
        for column in normalized_identity.columns:
            normalized_identity[column] = normalized_identity[column].map(
                normalize_identity_text
            )
        normalized_identity["visible_document_set"] = dataframe[
            P100_5DOCS_DOCUMENT_COLUMNS
        ].apply(
            lambda row: tuple(
                sorted(normalize_identity_text(value) for value in row)
            ),
            axis=1,
        )
        duplicate_mask = normalized_identity.duplicated(keep="first")
        dataframe = dataframe.loc[~duplicate_mask].copy()
        del normalized_identity
    duplicates_removed = records_before_deduplication - len(dataframe)
    cleaning_statistics["deduplicate_enabled"] = args.deduplicate
    cleaning_statistics["deduplication_identity"] = (
        "set(G,D1,D2,D3,D4)+question+CoT+answer "
        "(normalized; visible context order and source roles ignored)"
    )
    cleaning_statistics["component_duplicates_removed"] = duplicates_removed
    # Giữ key cũ để downstream stats/dashboard không phải có special case S5.
    cleaning_statistics["exact_duplicates_removed"] = duplicates_removed

    full_remote_run = (
        hasattr(args, "dataset_file")
        and args.dataset_file is None
        and getattr(args, "limit", None) is None
    )
    expected_after_dedup = config.expected_records_after_deduplication
    if (
        full_remote_run
        and args.deduplicate
        and expected_after_dedup is not None
        and len(dataframe) != expected_after_dedup
    ):
        raise AssertionError(
            "S5 component-level dedup count drifted: "
            f"expected={expected_after_dedup:,}, actual={len(dataframe):,}."
        )

    combined_contexts = []
    golden_positions = []
    for row in dataframe.itertuples(index=False):
        documents_by_label = {
            label: getattr(row, column)
            for label, column in label_to_column.items()
        }
        order = (
            row.validated_document_order
            if args.shuffle_documents
            else P100_5DOCS_ORDER_LABELS
        )
        combined_contexts.append(
            combine_documents([documents_by_label[label] for label in order])
        )
        golden_positions.append(order.index("G") + 1)

    dataframe["context"] = combined_contexts
    position_counts = Counter(golden_positions)
    cleaning_statistics["shuffle_documents_enabled"] = args.shuffle_documents
    cleaning_statistics["golden_position_counts"] = {
        str(position): position_counts.get(position, 0) for position in range(1, 6)
    }
    cleaning_statistics["records_after_cleaning"] = len(dataframe)
    dataframe = dataframe[REQUIRED_COLUMNS].reset_index(drop=True)

    print(
        "Data cleaning S5 P100-5DOCS: "
        f"{initial_records:,} -> {len(dataframe):,} records; "
        f"quality removed={cleaning_statistics['records_removed_by_quality_rules']:,}, "
        f"component duplicates removed={duplicates_removed:,}."
    )
    print(f"Golden document positions: {cleaning_statistics['golden_position_counts']}")
    return dataframe, cleaning_statistics


def _clean_raft_pmix_5docs_dataframe(dataset, args, config):
    """Validate và clean PMIX năm documents mà không đổi hai mode cũ.

    Gold rows nhìn thấy G+D1+D2+D3+D4. No-gold rows nhìn thấy D1..D5, trong
    đó D5 thay G tại đúng vị trí của parent P100-5DOCS. Identity dedup dựa trên
    đúng tập năm documents model nhìn thấy cùng Q/CoT/Answer, không dựa vào
    role ẩn hoặc thứ tự render.
    """
    if args.min_question_chars <= 0:
        raise ValueError("--min-question-chars phải lớn hơn 0.")
    if config.mix_gold_percent is None or not 0 < config.mix_gold_percent < 100:
        raise ValueError("PMIX-5DOCS cần mix_gold_percent trong khoảng (0, 100).")

    answer_only = config.target_format == ANSWER_ONLY_TARGET_FORMAT
    dataframe = dataset.select_columns(source_columns_for_config(config)).to_pandas()
    initial_records = len(dataframe)
    if dataframe["source_row_id"].duplicated().any():
        raise ValueError("PMIX-5DOCS có source_row_id trùng trước data cleaning.")

    common_required = [
        "golden_context",
        "distractor_1",
        "distractor_2",
        "distractor_3",
        "distractor_4",
        "context",
        "document_order",
        "parent_document_order",
        "question",
        "answer",
    ]
    if not answer_only:
        common_required.insert(-1, "CoT")
    empty_mask = dataframe[common_required].isna().any(axis=1)
    for column in common_required:
        empty_mask |= dataframe[column].astype(str).str.strip().eq("")

    valid_has_gold_mask = dataframe["has_gold"].notna() & dataframe[
        "has_gold"
    ].isin([True, False])
    no_gold_mask = valid_has_gold_mask & ~dataframe["has_gold"].astype(bool)
    gold_mask = valid_has_gold_mask & dataframe["has_gold"].astype(bool)
    missing_d5_mask = no_gold_mask & (
        dataframe["distractor_5"].isna()
        | dataframe["distractor_5"].astype(str).str.strip().eq("")
    )
    unexpected_gold_d5_mask = gold_mask & dataframe["distractor_5"].notna()
    invalid_has_gold_mask = ~valid_has_gold_mask

    answer_normalized = dataframe["answer"].map(normalize_quality_value)
    placeholder_mask = answer_normalized.isin(INVALID_TARGET_VALUES)
    if not answer_only:
        cot_normalized = dataframe["CoT"].map(normalize_quality_value)
        placeholder_mask |= cot_normalized.isin(INVALID_TARGET_VALUES)
    short_question_mask = (
        dataframe["question"].astype(str).str.strip().str.len()
        < args.min_question_chars
    )
    invalid_quality_mask = (
        empty_mask
        | missing_d5_mask
        | unexpected_gold_d5_mask
        | invalid_has_gold_mask
        | placeholder_mask
        | short_question_mask
    )
    cleaning_statistics = {
        "records_initial": initial_records,
        "records_with_empty_common_field": int(empty_mask.sum()),
        "no_gold_records_with_missing_d5": int(missing_d5_mask.sum()),
        "gold_records_with_unexpected_d5": int(unexpected_gold_d5_mask.sum()),
        "records_with_invalid_has_gold": int(invalid_has_gold_mask.sum()),
        "records_with_placeholder_target": int(placeholder_mask.sum()),
        "records_with_short_question": int(short_question_mask.sum()),
        "records_removed_by_quality_rules": int(invalid_quality_mask.sum()),
        "min_question_chars": args.min_question_chars,
    }
    dataframe = dataframe.loc[~invalid_quality_mask].copy()
    dataframe["has_gold"] = dataframe["has_gold"].astype(bool)

    expected_scenario = config.scenario_name
    invalid_contract = {
        "scenario": ~dataframe["scenario"].eq(expected_scenario),
        "gold_percent": ~dataframe["gold_percent"].eq(config.mix_gold_percent),
        "document_count": ~dataframe["document_count"].eq(5),
        "target_may_reference_removed_gold": ~dataframe[
            "target_may_reference_removed_gold"
        ].eq(~dataframe["has_gold"]),
    }
    if answer_only:
        sha256_pattern = r"[0-9a-f]{64}"
        invalid_contract.update(
            {
                "target_unchanged_from_source": ~dataframe[
                    "target_unchanged_from_source"
                ].eq(False),
                "answer_unchanged_from_source": ~dataframe[
                    "answer_unchanged_from_source"
                ].eq(True),
                "target_format": ~dataframe["target_format"].eq(
                    ANSWER_ONLY_TARGET_FORMAT
                ),
                "cot_in_target": ~dataframe["cot_in_target"].eq(False),
                "cot_removed_from_parent": ~dataframe[
                    "cot_removed_from_parent"
                ].eq(True),
                "target_format_changed_from_parent": ~dataframe[
                    "target_format_changed_from_parent"
                ].eq(True),
                "parent_scenario": ~dataframe["parent_scenario"].eq(
                    "RAFT_PMIX_P80_5DOCS_CoT_A"
                ),
                "parent_dataset": ~dataframe["parent_dataset"].eq(
                    config.parent_dataset_id
                ),
                "parent_revision": ~dataframe["parent_revision"].eq(
                    config.parent_dataset_revision
                ),
                "source_cot_sha256": ~dataframe["source_cot_sha256"]
                .astype(str)
                .str.fullmatch(sha256_pattern, na=False),
                "parent_target_sha256": ~dataframe["parent_target_sha256"]
                .astype(str)
                .str.fullmatch(sha256_pattern, na=False),
                "parent_row_sha256": ~dataframe["parent_row_sha256"]
                .astype(str)
                .str.fullmatch(sha256_pattern, na=False),
            }
        )
    else:
        invalid_contract["target_unchanged_from_source"] = ~dataframe[
            "target_unchanged_from_source"
        ].eq(True)
    contract_failures = {
        name: int(mask.sum())
        for name, mask in invalid_contract.items()
        if int(mask.sum())
    }
    if contract_failures:
        raise ValueError(
            f"PMIX-5DOCS metadata contract không hợp lệ: {contract_failures}."
        )

    expected_no_gold = round(
        len(dataframe) * (100 - config.mix_gold_percent) / 100
    )
    actual_no_gold = int((~dataframe["has_gold"]).sum())
    if actual_no_gold != expected_no_gold:
        raise ValueError(
            "PMIX-5DOCS raw mix sai trước dedup: "
            f"expected no-gold={expected_no_gold:,}, actual={actual_no_gold:,}."
        )

    validated_orders = []
    visible_document_sets = []
    for row in dataframe.itertuples(index=False):
        parent_order = _parse_p100_5docs_order(row.parent_document_order)
        if row.has_gold:
            order = _parse_p100_5docs_order(row.document_order)
            if order != parent_order:
                raise ValueError(
                    "PMIX-5DOCS gold row không giữ parent order tại "
                    f"source_row_id={row.source_row_id}."
                )
            if int(row.gold_position) != order.index("G") + 1:
                raise ValueError(
                    "PMIX-5DOCS gold_position sai tại "
                    f"source_row_id={row.source_row_id}."
                )
            if row.replacement_position is not None and not math.isnan(
                float(row.replacement_position)
            ):
                raise ValueError(
                    "PMIX-5DOCS gold row có replacement_position tại "
                    f"source_row_id={row.source_row_id}."
                )
            documents_by_label = {
                "G": row.golden_context,
                **{
                    f"D{number}": getattr(row, f"distractor_{number}")
                    for number in range(1, 5)
                },
            }
        else:
            order = tuple(
                part.strip() for part in str(row.document_order).split(",")
            )
            if len(order) != 5 or set(order) != {"D1", "D2", "D3", "D4", "D5"}:
                raise ValueError(
                    "PMIX-5DOCS no-gold document_order phải là hoán vị của "
                    f"D1..D5; nhận {row.document_order!r}."
                )
            expected_order = tuple(
                "D5" if label == "G" else label for label in parent_order
            )
            if order != expected_order:
                raise ValueError(
                    "PMIX-5DOCS D5 không thay G tại đúng parent order ở "
                    f"source_row_id={row.source_row_id}."
                )
            if int(row.gold_position) != 0:
                raise ValueError(
                    "PMIX-5DOCS no-gold gold_position phải bằng 0 tại "
                    f"source_row_id={row.source_row_id}."
                )
            if (
                math.isnan(float(row.replacement_position))
                or int(row.replacement_position) != parent_order.index("G") + 1
            ):
                raise ValueError(
                    "PMIX-5DOCS replacement_position sai tại "
                    f"source_row_id={row.source_row_id}."
                )
            documents_by_label = {
                f"D{number}": getattr(row, f"distractor_{number}")
                for number in range(1, 6)
            }

        visible_documents = [documents_by_label[label] for label in order]
        normalized_visible = [
            normalize_identity_text(value) for value in visible_documents
        ]
        if len(set(normalized_visible)) != 5:
            raise ValueError(
                f"PMIX-5DOCS source_row_id={row.source_row_id} có document trùng."
            )
        if row.context != combine_documents(visible_documents):
            raise ValueError(
                "PMIX-5DOCS context/document_order lệch tại "
                f"source_row_id={row.source_row_id}."
            )
        if not row.has_gold and normalize_identity_text(row.golden_context) in set(
            normalized_visible
        ):
            raise ValueError(
                f"PMIX-5DOCS no-gold context vẫn chứa G tại {row.source_row_id}."
            )
        validated_orders.append(order)
        if answer_only:
            # S7 can collapse more rows after removing CoT.  Keep only a
            # fixed-size semantic digest instead of a second in-memory copy of
            # five normalized documents per row; this materially lowers peak
            # RAM for WIKI while leaving the legacy CoT path byte-for-byte.
            identity_payload = json.dumps(
                [
                    normalize_identity_text(row.question),
                    sorted(normalized_visible),
                    normalize_identity_text(row.answer),
                ],
                ensure_ascii=False,
                separators=(",", ":"),
            )
            visible_document_sets.append(
                hashlib.sha256(identity_payload.encode("utf-8")).digest()
            )
        else:
            visible_document_sets.append(tuple(sorted(normalized_visible)))

    dataframe["validated_document_order"] = validated_orders
    dataframe["visible_document_set"] = visible_document_sets
    dataframe = dataframe.sort_values("source_row_id", kind="stable")
    records_before_deduplication = len(dataframe)
    mix_before_deduplication = dataframe["has_gold"].value_counts().to_dict()
    duplicate_gold = 0
    duplicate_no_gold = 0
    if args.deduplicate:
        if answer_only:
            duplicate_mask = dataframe["visible_document_set"].duplicated(
                keep="first"
            )
            normalized_identity = None
        else:
            normalized_identity = dataframe[["question", "CoT", "answer"]].copy()
            for column in normalized_identity.columns:
                normalized_identity[column] = normalized_identity[column].map(
                    normalize_identity_text
                )
            normalized_identity["visible_document_set"] = dataframe[
                "visible_document_set"
            ]
            duplicate_mask = normalized_identity.duplicated(keep="first")
        duplicate_gold = int((duplicate_mask & dataframe["has_gold"]).sum())
        duplicate_no_gold = int((duplicate_mask & ~dataframe["has_gold"]).sum())
        dataframe = dataframe.loc[~duplicate_mask].copy()
        del duplicate_mask
        if normalized_identity is not None:
            del normalized_identity

    duplicates_removed = records_before_deduplication - len(dataframe)
    cleaning_statistics["deduplicate_enabled"] = args.deduplicate
    cleaning_statistics["deduplication_identity"] = (
        "visible_document_set(5)+question+"
        + ("answer " if answer_only else "CoT+answer ")
        + "(NFC/casefold; order and source roles ignored)"
    )
    cleaning_statistics["component_duplicates_removed"] = duplicates_removed
    cleaning_statistics["exact_duplicates_removed"] = duplicates_removed
    cleaning_statistics["duplicate_gold_removed"] = duplicate_gold
    cleaning_statistics["duplicate_no_gold_removed"] = duplicate_no_gold
    cleaning_statistics["mix_before_deduplication"] = {
        "gold": int(mix_before_deduplication.get(True, 0)),
        "no_gold": int(mix_before_deduplication.get(False, 0)),
    }

    full_remote_run = (
        hasattr(args, "dataset_file")
        and args.dataset_file is None
        and getattr(args, "limit", None) is None
    )
    expected_after_dedup = config.expected_records_after_deduplication
    if (
        full_remote_run
        and args.deduplicate
        and expected_after_dedup is not None
        and len(dataframe) != expected_after_dedup
    ):
        raise AssertionError(
            "PMIX-5DOCS component-level dedup count drifted: "
            f"expected={expected_after_dedup:,}, actual={len(dataframe):,}."
        )
    if full_remote_run and args.deduplicate and answer_only:
        actual_gold_after_dedup = int(dataframe["has_gold"].sum())
        actual_no_gold_after_dedup = len(dataframe) - actual_gold_after_dedup
        expected_strata = (
            config.expected_gold_records_after_deduplication,
            config.expected_no_gold_records_after_deduplication,
        )
        actual_strata = (actual_gold_after_dedup, actual_no_gold_after_dedup)
        if actual_strata != expected_strata:
            raise AssertionError(
                "S7 Answer-only dedup strata drifted: "
                f"expected gold/no-gold={expected_strata}, actual={actual_strata}."
            )

    combined_contexts = []
    golden_positions = []
    for row in dataframe.itertuples(index=False):
        if row.has_gold:
            documents_by_label = {
                "G": row.golden_context,
                **{
                    f"D{number}": getattr(row, f"distractor_{number}")
                    for number in range(1, 5)
                },
            }
            canonical_order = P100_5DOCS_ORDER_LABELS
        else:
            documents_by_label = {
                f"D{number}": getattr(row, f"distractor_{number}")
                for number in range(1, 6)
            }
            canonical_order = ("D1", "D2", "D3", "D4", "D5")
        order = (
            row.validated_document_order
            if args.shuffle_documents
            else canonical_order
        )
        combined_contexts.append(
            combine_documents([documents_by_label[label] for label in order])
        )
        golden_positions.append(order.index("G") + 1 if row.has_gold else 0)

    dataframe["context"] = combined_contexts
    dataframe["golden_position"] = golden_positions
    position_counts = Counter(golden_positions)
    mix_after_deduplication = dataframe["has_gold"].value_counts().to_dict()
    cleaning_statistics["shuffle_documents_enabled"] = args.shuffle_documents
    cleaning_statistics["golden_position_counts"] = {
        str(position): position_counts.get(position, 0) for position in range(0, 6)
    }
    cleaning_statistics["mix_after_deduplication"] = {
        "gold": int(mix_after_deduplication.get(True, 0)),
        "no_gold": int(mix_after_deduplication.get(False, 0)),
    }
    cleaning_statistics["records_after_cleaning"] = len(dataframe)
    dataframe = dataframe[
        target_columns_for_config(config) + ["has_gold"]
    ].reset_index(drop=True)

    print(
        "Data cleaning PMIX-5DOCS: "
        f"{initial_records:,} -> {len(dataframe):,} records; "
        f"quality removed={cleaning_statistics['records_removed_by_quality_rules']:,}, "
        f"component duplicates removed={duplicates_removed:,}."
    )
    print(f"Golden/no-gold sau dedup: {cleaning_statistics['mix_after_deduplication']}")
    print(
        "Golden document positions (0=no-gold): "
        f"{cleaning_statistics['golden_position_counts']}"
    )
    return dataframe, cleaning_statistics


def clean_and_shuffle_dataframe(dataset, args, config):
    if config.document_mode == PMIX_5DOCS_DOCUMENT_MODE:
        return _clean_raft_pmix_5docs_dataframe(dataset, args, config)
    if config.document_mode == P100_5DOCS_DOCUMENT_MODE:
        return _clean_raft_p100_5docs_dataframe(dataset, args, config)
    if config.document_mode in PMIX_3DOCS_DOCUMENT_MODES:
        return _clean_raft_pmix_dataframe(dataset, args, config)
    return _clean_q_g_d1_d2_dataframe(dataset, args)


# Backward-compatible import surface for notebooks/tests written before the PMIX
# family was generalized. New scenario code must use _clean_raft_pmix_dataframe.
_clean_raft_pmix_p80_dataframe = _clean_raft_pmix_dataframe


def count_token_lengths(dataframe, tokenizer, config, batch_size=256):
    """Dựng prompt và đếm token theo batch để không giữ cột instruct trong RAM."""
    lengths = []
    total = len(dataframe)
    for start in range(0, total, batch_size):
        rows = dataframe.iloc[start : start + batch_size].itertuples(index=False)
        batch = [f"{create_instruction(row, config)}{EOS_TOKEN}" for row in rows]
        encoded = tokenizer(
            batch,
            truncation=False,
            add_special_tokens=True,
            return_length=True,
        )
        batch_lengths = encoded.get("length")
        if batch_lengths is None:
            batch_lengths = [len(input_ids) for input_ids in encoded["input_ids"]]
        lengths.extend(batch_lengths)
        if start and start % 20_480 == 0:
            print(f"Token count progress: {min(start + batch_size, total):,}/{total:,}")
    return lengths


def balance_pmix_pool(dataframe, mix_gold_percent):
    """Giữ subset lớn nhất có tỷ lệ P chính xác sau dedup và IQR."""
    if "has_gold" not in dataframe.columns:
        raise ValueError("PMIX balancing cần cột has_gold.")
    ratio = Fraction(int(mix_gold_percent), 100)
    gold_per_unit = ratio.numerator
    no_gold_per_unit = ratio.denominator - ratio.numerator
    if gold_per_unit <= 0 or no_gold_per_unit <= 0:
        raise ValueError("mix_gold_percent phải nằm trong khoảng (0, 100).")

    gold_frame = dataframe[dataframe["has_gold"]]
    no_gold_frame = dataframe[~dataframe["has_gold"]]
    complete_units = min(
        len(gold_frame) // gold_per_unit,
        len(no_gold_frame) // no_gold_per_unit,
    )
    target_gold = complete_units * gold_per_unit
    target_no_gold = complete_units * no_gold_per_unit
    if target_gold == 0 or target_no_gold == 0:
        raise ValueError("Không đủ dữ liệu để cân PMIX pool theo tỷ lệ đã chọn.")

    selected_gold_indices = gold_frame.sample(
        n=target_gold, random_state=SHUFFLE_SEED
    ).index
    selected_no_gold_indices = no_gold_frame.sample(
        n=target_no_gold, random_state=SHUFFLE_SEED + 1
    ).index
    selected_indices = selected_gold_indices.union(selected_no_gold_indices)
    balanced = dataframe.loc[selected_indices].sort_index().reset_index(drop=True)
    statistics = {
        "gold_percent": mix_gold_percent,
        "before": {
            "gold": len(gold_frame),
            "no_gold": len(no_gold_frame),
            "total": len(dataframe),
        },
        "after": {
            "gold": target_gold,
            "no_gold": target_no_gold,
            "total": len(balanced),
        },
        "removed": len(dataframe) - len(balanced),
    }
    return balanced, statistics


def calculate_pmix_minimum_pool_max_length(
    dataframe,
    minimum_records_to_keep,
    mix_gold_percent,
):
    """Smallest token threshold retaining an exact-ratio PMIX budget."""
    if (
        "has_gold" not in dataframe.columns
        or "max_length" not in dataframe.columns
    ):
        raise ValueError("PMIX length floor cần cột has_gold và max_length.")
    if not 0 < mix_gold_percent < 100:
        raise ValueError("mix_gold_percent phải nằm trong khoảng (0, 100).")
    if minimum_records_to_keep <= 0:
        raise ValueError("minimum_records_to_keep phải lớn hơn 0.")
    if minimum_records_to_keep * mix_gold_percent % 100 != 0:
        raise ValueError(
            "train_size + min_eval_size phải biểu diễn exact PMIX ratio: "
            f"total={minimum_records_to_keep:,}, P={mix_gold_percent}."
        )

    minimum_gold = minimum_records_to_keep * mix_gold_percent // 100
    minimum_no_gold = minimum_records_to_keep - minimum_gold
    gold_lengths = dataframe.loc[dataframe["has_gold"], "max_length"]
    no_gold_lengths = dataframe.loc[~dataframe["has_gold"], "max_length"]
    if len(gold_lengths) < minimum_gold or len(no_gold_lengths) < minimum_no_gold:
        raise ValueError(
            "PMIX pool trước IQR không đủ fixed train/eval budget theo "
            f"stratum: cần gold/no-gold={minimum_gold:,}/{minimum_no_gold:,}, "
            f"hiện có={len(gold_lengths):,}/{len(no_gold_lengths):,}."
        )
    return max(
        int(gold_lengths.nsmallest(minimum_gold).max()),
        int(no_gold_lengths.nsmallest(minimum_no_gold).max()),
    )


def prepare_dataframe(dataset, tokenizer, args, config):
    dataframe, cleaning_statistics = clean_and_shuffle_dataframe(
        dataset, args, config
    )
    print(f"Đang đếm token cho {len(dataframe):,} record...")
    dataframe["max_length"] = count_token_lengths(
        dataframe, tokenizer, config
    )

    before_filter = len(dataframe)
    lengths = dataframe["max_length"]
    minimum_records_to_keep = args.train_size + args.min_eval_size
    minimum_pool_max_length = None
    if config.mix_gold_percent is not None:
        # PMIX còn được balance về exact P/(100-P) sau length filtering. Nth
        # threshold của toàn pool có thể đủ 90k rows nhưng thiếu một stratum,
        # khiến balance loại pool xuống dưới train+eval budget (đã xảy ra ở
        # LAW P40: IQR 2.482 giữ 90.127 nhưng balanced pool chỉ còn 89.950).
        minimum_pool_max_length = calculate_pmix_minimum_pool_max_length(
            dataframe,
            minimum_records_to_keep,
            config.mix_gold_percent,
        )
    statistics = calculate_length_statistics(
        lengths,
        iqr_multiplier=args.iqr_multiplier,
        manual_max_length=args.max_length,
        minimum_records_to_keep=minimum_records_to_keep,
        minimum_pool_max_length=minimum_pool_max_length,
    )
    selected_max_length = statistics["selected_max_length"]
    print(
        "Token length trước lọc (min/Q1/median/Q3/max): "
        f"{statistics['min']}/{statistics['q1']:.2f}/{statistics['median']:.2f}/"
        f"{statistics['q3']:.2f}/{statistics['max']}"
    )
    print(
        f"IQR upper fence = {statistics['q3']:.2f} + {args.iqr_multiplier} * "
        f"{statistics['iqr']:.2f} = {statistics['iqr_upper_fence']:.2f}"
    )
    if statistics["method"] == "iqr_upper_fence_with_minimum_pool_floor":
        print(
            "IQR thuần không đủ fixed train/eval budget cho toàn pool hoặc "
            "PMIX strata; nâng threshold tối thiểu để giữ >= "
            f"{statistics['minimum_records_to_keep']:,} record: "
            f"{statistics['minimum_pool_max_length']:,} token."
        )
    print(f"MAX_LENGTH được chọn: {selected_max_length} ({statistics['method']}).")

    dataframe = dataframe[
        dataframe["max_length"] <= selected_max_length
    ].reset_index(drop=True)
    records_after_iqr = len(dataframe)
    statistics["records_before_filter"] = before_filter
    statistics["records_after_iqr"] = records_after_iqr
    statistics["records_removed_by_iqr"] = before_filter - records_after_iqr
    statistics["data_cleaning"] = cleaning_statistics
    if config.mix_gold_percent is not None:
        mix_after_iqr = dataframe["has_gold"].value_counts().to_dict()
        statistics["mix_after_iqr"] = {
            "gold": int(mix_after_iqr.get(True, 0)),
            "no_gold": int(mix_after_iqr.get(False, 0)),
            "gold_percent": (
                100.0 * int(mix_after_iqr.get(True, 0)) / len(dataframe)
            ),
        }
        dataframe, balance_statistics = balance_pmix_pool(
            dataframe, config.mix_gold_percent
        )
        statistics["pmix_pool_balance"] = balance_statistics
        print(
            "PMIX pool sau IQR được cân exact "
            f"{config.mix_gold_percent}/{100 - config.mix_gold_percent}: "
            f"{balance_statistics['before']} -> {balance_statistics['after']}; "
            f"loại {balance_statistics['removed']:,} excess rows."
        )
    statistics["records_after_filter"] = len(dataframe)
    statistics["records_removed"] = before_filter - len(dataframe)
    statistics["retention_rate"] = len(dataframe) / before_filter
    statistics["dataset_revision"] = (
        None if args.dataset_file else args.dataset_revision
    )
    statistics["canonical_benchmark_dataset"] = (
        None if args.dataset_file else args.benchmark_dataset_id
    )
    statistics["canonical_benchmark_revision"] = (
        None if args.dataset_file else args.benchmark_dataset_revision
    )
    statistics["target_format"] = config.target_format
    statistics["parent_dataset"] = config.parent_dataset_id
    statistics["parent_dataset_revision"] = config.parent_dataset_revision
    artifacts_dir = args.artifacts_dir or str(Path(args.output_dir) / "data_stats")
    save_length_artifacts(
        lengths,
        statistics,
        artifacts_dir,
        config,
        dataset_source=args.dataset_file or args.dataset_id,
        train_size=args.train_size,
    )
    print(
        f"Giữ lại {len(dataframe):,}/{before_filter:,} record có độ dài <= "
        f"{selected_max_length:,} token."
    )
    return dataframe, selected_max_length


def split_dataset(
    dataframe,
    train_size,
    min_eval_size=1,
    mix_gold_percent=None,
    training_columns=None,
):
    selected_training_columns = training_columns or TRAINING_COLUMNS
    validate_split_size(len(dataframe), train_size, min_eval_size)
    if mix_gold_percent is None:
        dataframe = dataframe.sample(
            frac=1, random_state=SHUFFLE_SEED
        ).reset_index(drop=True)
        train_frame = dataframe.iloc[:train_size][selected_training_columns]
        eval_frame = dataframe.iloc[train_size:][selected_training_columns]
    else:
        import pandas as pd

        if "has_gold" not in dataframe.columns:
            raise ValueError("PMIX split cần cột has_gold sau data cleaning.")
        if not 0 < mix_gold_percent < 100:
            raise ValueError("mix_gold_percent phải nằm trong khoảng (0, 100).")

        gold_train_size, no_gold_train_size = validate_pmix_split_size(
            dataframe, train_size, mix_gold_percent
        )
        gold_frame = dataframe[dataframe["has_gold"]]
        no_gold_frame = dataframe[~dataframe["has_gold"]]

        selected_gold = gold_frame.sample(
            n=gold_train_size, random_state=SHUFFLE_SEED
        )
        selected_no_gold = no_gold_frame.sample(
            n=no_gold_train_size, random_state=SHUFFLE_SEED
        )
        selected_indices = selected_gold.index.union(selected_no_gold.index)
        train_frame = (
            pd.concat([selected_gold, selected_no_gold], ignore_index=True)
            .sample(frac=1, random_state=SHUFFLE_SEED)
            .reset_index(drop=True)
        )
        eval_frame = (
            dataframe.loc[~dataframe.index.isin(selected_indices)]
            .sample(frac=1, random_state=SHUFFLE_SEED)
            .reset_index(drop=True)
        )
        print(
            "PMIX train composition: "
            f"gold={gold_train_size:,} ({mix_gold_percent}%); "
            f"no_gold={no_gold_train_size:,} ({100 - mix_gold_percent}%)."
        )
        eval_mix = eval_frame["has_gold"].value_counts().to_dict()
        expected_eval_gold = len(eval_frame) * mix_gold_percent // 100
        actual_eval_gold = int(eval_mix.get(True, 0))
        if (
            len(eval_frame) * mix_gold_percent % 100 != 0
            or actual_eval_gold != expected_eval_gold
        ):
            raise AssertionError(
                "PMIX eval không giữ exact ratio sau stratified split: "
                f"gold={actual_eval_gold:,}/{len(eval_frame):,}."
            )
        print(
            "PMIX eval composition: "
            f"gold={actual_eval_gold:,}; "
            f"no_gold={int(eval_mix.get(False, 0)):,}."
        )
        train_frame = train_frame[selected_training_columns]
        eval_frame = eval_frame[selected_training_columns]
    return DatasetDict(
        {
            "train": Dataset.from_pandas(train_frame, preserve_index=False),
            "test": Dataset.from_pandas(eval_frame, preserve_index=False),
        }
    )


def validate_split_size(record_count, train_size, min_eval_size=1):
    eval_size = record_count - train_size
    if eval_size < min_eval_size:
        raise ValueError(
            f"Sau lọc còn {record_count:,} record: {train_size:,} train chỉ để "
            f"lại {max(eval_size, 0):,} eval, nhỏ hơn min_eval_size="
            f"{min_eval_size:,}. Hãy xem histogram/JSON trước khi điều chỉnh."
        )
    return eval_size


def validate_pmix_split_size(dataframe, train_size, mix_gold_percent):
    if "has_gold" not in dataframe.columns:
        raise ValueError("PMIX split cần cột has_gold sau data cleaning.")
    if train_size * mix_gold_percent % 100 != 0:
        raise ValueError(
            f"train_size={train_size:,} không biểu diễn exact P="
            f"{mix_gold_percent}; hãy dùng bội số phù hợp."
        )
    gold_train_size = train_size * mix_gold_percent // 100
    no_gold_train_size = train_size - gold_train_size
    available_gold = int(dataframe["has_gold"].sum())
    available_no_gold = len(dataframe) - available_gold
    if available_gold < gold_train_size or available_no_gold < no_gold_train_size:
        raise ValueError(
            "Không đủ từng stratum để dựng train PMIX: cần "
            f"gold/no_gold={gold_train_size:,}/{no_gold_train_size:,}, "
            f"hiện có={available_gold:,}/{available_no_gold:,}."
        )
    eval_size = len(dataframe) - train_size
    eval_gold = available_gold - gold_train_size
    if eval_gold * 100 != eval_size * mix_gold_percent:
        raise ValueError(
            "Pool PMIX không cho train và eval cùng exact ratio sau IQR: "
            f"eval gold={eval_gold:,}/{eval_size:,}."
        )
    return gold_train_size, no_gold_train_size


def preprocess_batch(batch, tokenizer, max_length, config):
    if config.target_format == ANSWER_ONLY_TARGET_FORMAT:
        texts = [
            f"{create_instruction_from_values(context, question, None, answer, config)}"
            f"{EOS_TOKEN}"
            for context, question, answer in zip(
                batch["context"], batch["question"], batch["answer"]
            )
        ]
        return tokenizer(texts, max_length=max_length, truncation=True)
    texts = [
        f"{create_instruction_from_values(context, question, cot, answer, config)}"
        f"{EOS_TOKEN}"
        for context, question, cot, answer in zip(
            batch["context"], batch["question"], batch["CoT"], batch["answer"]
        )
    ]
    return tokenizer(texts, max_length=max_length, truncation=True)


def tokenize_dataset(dataset, tokenizer, max_length, config):
    preprocess_function = partial(
        preprocess_batch,
        tokenizer=tokenizer,
        max_length=max_length,
        config=config,
    )

    def tokenize_split(split_name, split_dataset):
        return split_dataset.map(
            preprocess_function,
            batched=True,
            batch_size=256,
            writer_batch_size=256,
            remove_columns=split_dataset.column_names,
            desc=f"Tokenizing {split_name} dataset",
        )

    # DatasetDict.column_names là dict dạng {"train": [...], "test": [...]}.
    # Nếu truyền thẳng dict này vào remove_columns, datasets sẽ hiểu nhầm hai
    # key "train" và "test" là tên cột. Map từng split để luôn truyền đúng list
    # column_names của Dataset tương ứng.
    if isinstance(dataset, DatasetDict):
        return DatasetDict(
            {
                split_name: tokenize_split(split_name, split_dataset)
                for split_name, split_dataset in dataset.items()
            }
        )
    return tokenize_split("dataset", dataset)


def validate_without_gpu(dataframe, tokenizer, max_length, args, config):
    if dataframe.empty:
        raise ValueError("Không còn record nào sau bước lọc max_length.")
    training_columns = training_columns_for_config(config)
    sample_frame = dataframe.iloc[: min(4, len(dataframe))][training_columns]
    if len(sample_frame) < 2:
        raise ValueError("Cần ít nhất 2 record để validate train/test preprocessing.")
    split_point = len(sample_frame) - 1
    # Đi qua đúng split_dataset() như đường training thật để validate luôn giao
    # diện DataFrame -> DatasetDict -> tokenization cho cả train và test.
    sample_dataset = split_dataset(
        sample_frame,
        split_point,
        training_columns=training_columns,
    )
    tokenized = tokenize_dataset(sample_dataset, tokenizer, max_length, config)
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    tokenized_records = [
        record
        for split_dataset in tokenized.values()
        for record in split_dataset
    ]
    batch = collator(tokenized_records)

    if batch["input_ids"].shape != batch["labels"].shape:
        raise AssertionError("input_ids và labels có shape khác nhau.")
    if batch["input_ids"].shape[1] > max_length:
        raise AssertionError("Tokenized batch vượt quá max_length.")
    padding_positions = batch["attention_mask"].eq(0)
    if padding_positions.any().item():
        if not batch["labels"][padding_positions].eq(-100).all().item():
            raise AssertionError("Padding token chưa được mask thành label -100.")
    content_positions = batch["attention_mask"].eq(1)
    if not batch["labels"][content_positions].eq(
        batch["input_ids"][content_positions]
    ).all().item():
        raise AssertionError("Labels nội dung không khớp input_ids cho causal LM loss.")
    print("Validation thành công, không load model weights và không cần GPU.")
    print(
        f"Domain: {config.domain}; scenario={config.scenario_name}; "
        f"target_format={config.target_format}; "
        f"schema train: {target_columns_for_config(config)}"
    )
    print(f"Tokenizer padding_side: {tokenizer.padding_side}")
    print(f"Batch shape: {tuple(batch['input_ids'].shape)}")
    print(f"Pad token: {tokenizer.pad_token} (id={tokenizer.pad_token_id})")
    print(
        "Training config: Llama-3.1-8B, NF4 double quant, LoRA "
        f"r=64/alpha=256/dropout=0.1, max_length={max_length}, "
        "full-sequence causal LM loss."
    )
    print(
        "Runtime policy: "
        f"micro-batch={args.train_batch_size}, "
        f"gradient_accumulation={args.gradient_accumulation_steps}, "
        "precision=bf16, "
        f"attention={args.attn_implementation}, lr={args.learning_rate:g}, "
        f"eval_steps={args.eval_steps}, save_steps={args.save_steps}, "
        "early_stopping=False."
    )
    print(
        "Final artifacts: "
        f"best={args.best_output_dir}; last={args.last_output_dir}."
    )


def find_all_linear_names(model, bitsandbytes):
    module_names = set()
    for name, module in model.named_modules():
        if isinstance(module, bitsandbytes.nn.Linear4bit):
            parts = name.split(".")
            module_names.add(parts[0] if len(parts) == 1 else parts[-1])
    module_names.discard("lm_head")
    return sorted(module_names)


def build_qlora_model(args, tokenizer, token):
    import bitsandbytes as bnb
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    gpu_count = torch.cuda.device_count()
    if gpu_count == 0:
        raise RuntimeError("Training cần GPU CUDA; máy CPU chỉ chạy --validate-only.")
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_base,
        revision=args.model_revision,
        quantization_config=quantization_config,
        device_map="auto",
        attn_implementation=args.attn_implementation,
        token=token,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model)

    target_modules = find_all_linear_names(model, bnb)
    if not target_modules:
        raise RuntimeError("Không tìm thấy Linear4bit module để gắn LoRA.")
    print(f"LoRA target modules: {target_modules}")
    lora_config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        target_modules=target_modules,
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


def build_training_arguments(args):
    from transformers import TrainingArguments

    kwargs = {
        "output_dir": args.output_dir,
        "eval_strategy": "steps",
        "eval_steps": args.eval_steps,
        # Stage này chỉ dùng eval loss để chọn checkpoint. Không giữ logits
        # [batch, sequence, vocabulary] trong RAM/VRAM khi evaluate.
        "prediction_loss_only": True,
        "logging_strategy": "steps",
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": args.save_total_limit,
        # Phải giữ optimizer/scheduler/RNG trong rolling checkpoint để
        # --resume-from-checkpoint tiếp tục đúng trạng thái nếu process bị kill.
        "save_only_model": False,
        "per_device_train_batch_size": args.train_batch_size,
        "per_device_eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "gradient_checkpointing": True,
        "learning_rate": args.learning_rate,
        "weight_decay": 0.01,
        "bf16": True,
        "fp16": False,
        "tf32": True,
        "max_grad_norm": 1.0,
        "logging_steps": 10,
        "logging_nan_inf_filter": False,
        "optim": "paged_adamw_8bit",
        "lr_scheduler_type": "cosine",
        "warmup_steps": 100,
        "num_train_epochs": NUM_TRAIN_EPOCHS,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "load_best_model_at_end": False,
        "push_to_hub": False,
        "run_name": args.wandb_run_name,
        "report_to": "wandb" if args.wandb else "none",
    }
    return TrainingArguments(**kwargs)


def checkpoint_step(checkpoint_path):
    suffix = Path(checkpoint_path).name.rsplit("-", maxsplit=1)[-1]
    if not suffix.isdigit():
        raise ValueError(f"Không đọc được global step từ checkpoint: {checkpoint_path}")
    return int(suffix)


def find_log_at_step(log_history, step):
    for record in reversed(log_history):
        if record.get("step") == step:
            return record
    return {}


def find_latest_eval_log(log_history):
    for record in reversed(log_history):
        if "eval_loss" in record:
            return record
    return {}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file_handle:
        for block in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def collect_artifact_checksums(directory):
    checksums = {}
    for path in sorted(Path(directory).iterdir()):
        if path.is_file() and path.name != "artifact_manifest.json":
            checksums[path.name] = sha256_file(path)
    return checksums


def copy_best_adapter_checkpoint(checkpoint_path, output_dir):
    source = Path(checkpoint_path)
    destination = Path(output_dir)
    if not source.is_dir():
        raise FileNotFoundError(f"Không tìm thấy best checkpoint: {source}")
    destination.mkdir(parents=True, exist_ok=True)

    copied_files = []
    for path in source.iterdir():
        if not path.is_file():
            continue
        if (
            path.name.startswith("adapter_")
            or path.name in {"README.md", "training_args.bin"}
        ):
            shutil.copy2(path, destination / path.name)
            copied_files.append(path.name)

    has_config = "adapter_config.json" in copied_files
    has_weights = any(
        name in copied_files
        for name in ("adapter_model.safetensors", "adapter_model.bin")
    )
    if not has_config or not has_weights:
        raise RuntimeError(
            f"Checkpoint {source} không có đủ adapter_config và adapter weights."
        )


def write_artifact_manifest(directory, manifest):
    directory = Path(directory)
    manifest["sha256"] = collect_artifact_checksums(directory)
    manifest_path = directory / "artifact_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest_path


def save_dual_final_artifacts(trainer, tokenizer, args, config):
    """Lưu best theo eval loss và đúng weights ở cuối full epoch."""
    state = trainer.state
    final_step = int(state.global_step)
    expected_step = int(state.max_steps)
    if final_step != expected_step:
        raise RuntimeError(
            "Training chưa đi hết lịch nhưng đang chuẩn bị lưu last-full-epoch: "
            f"global_step={final_step:,}, expected={expected_step:,}."
        )
    if not state.best_model_checkpoint or state.best_metric is None:
        raise RuntimeError(
            "Trainer không ghi nhận best checkpoint/eval_loss; không thể tạo "
            "artifact best-eval-loss."
        )

    best_step = int(
        getattr(state, "best_global_step", None)
        or checkpoint_step(state.best_model_checkpoint)
    )
    best_log = find_log_at_step(state.log_history, best_step)
    latest_eval_log = find_latest_eval_log(state.log_history)
    common_manifest = {
        "domain": config.domain,
        "scenario": config.scenario_name,
        "document_mode": config.document_mode,
        "target_format": config.target_format,
        "mix_gold_percent": config.mix_gold_percent,
        "base_model": args.model_base,
        "base_model_revision": args.model_revision,
        "dataset": args.dataset_file or args.dataset_id,
        "dataset_revision": None if args.dataset_file else args.dataset_revision,
        "parent_dataset": config.parent_dataset_id,
        "parent_dataset_revision": config.parent_dataset_revision,
        "canonical_benchmark_dataset": (
            None if args.dataset_file else args.benchmark_dataset_id
        ),
        "canonical_benchmark_revision": (
            None if args.dataset_file else args.benchmark_dataset_revision
        ),
        "canonical_benchmark_train_split": (
            None if args.dataset_file else args.benchmark_train_split
        ),
        "canonical_benchmark_test_split": (
            None if args.dataset_file else args.benchmark_test_split
        ),
        "max_length": args.max_length,
        "train_batch_size_per_device": args.train_batch_size,
        "eval_batch_size_per_device": args.eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "effective_batch_size_per_device": (
            args.train_batch_size * args.gradient_accumulation_steps
        ),
        "learning_rate": args.learning_rate,
        "precision": "bf16",
        "attention_implementation": args.attn_implementation,
        "num_train_epochs": NUM_TRAIN_EPOCHS,
        "train_size": args.train_size,
        "min_eval_size": args.min_eval_size,
    }

    last_dir = Path(args.last_output_dir)
    last_dir.mkdir(parents=True, exist_ok=True)
    # load_best_model_at_end=False nên model trong RAM ở đây chính là weights
    # sau optimizer step cuối, kể cả khi final step không trùng save_steps.
    trainer.save_model(str(last_dir))
    tokenizer.save_pretrained(str(last_dir))
    last_manifest = {
        **common_manifest,
        "artifact_role": "last-full-epoch",
        "global_step": final_step,
        "expected_total_steps": expected_step,
        "epoch": float(state.epoch),
        "source": "in_memory_model_after_full_epoch",
        "last_recorded_eval_step": latest_eval_log.get("step"),
        "last_recorded_eval_loss": latest_eval_log.get("eval_loss"),
        "hub_model_id": args.hub_last_model_id,
    }
    last_manifest_path = write_artifact_manifest(last_dir, last_manifest)

    best_dir = Path(args.best_output_dir)
    copy_best_adapter_checkpoint(state.best_model_checkpoint, best_dir)
    tokenizer.save_pretrained(str(best_dir))
    best_manifest = {
        **common_manifest,
        "artifact_role": "best-eval-loss",
        "global_step": best_step,
        "epoch": best_log.get("epoch"),
        "metric_name": "eval_loss",
        "eval_loss": float(state.best_metric),
        "source_checkpoint": Path(state.best_model_checkpoint).name,
        "hub_model_id": args.hub_best_model_id,
    }
    best_manifest_path = write_artifact_manifest(best_dir, best_manifest)

    summary = {
        "training_completed": True,
        "final_global_step": final_step,
        "expected_total_steps": expected_step,
        "best_eval_loss": float(state.best_metric),
        "best_global_step": best_step,
        "best_artifact": str(best_dir.resolve()),
        "last_artifact": str(last_dir.resolve()),
        "best_manifest": str(best_manifest_path.resolve()),
        "last_manifest": str(last_manifest_path.resolve()),
    }
    summary_path = Path(args.output_dir) / "final_artifacts.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Đã lưu best-eval-loss adapter: {best_dir}")
    print(f"Đã lưu last-full-epoch adapter: {last_dir}")
    return summary


def upload_final_artifacts(args, token):
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    uploads = []
    for role, directory, repo_id in (
        ("best-eval-loss", args.best_output_dir, args.hub_best_model_id),
        ("last-full-epoch", args.last_output_dir, args.hub_last_model_id),
    ):
        api.create_repo(
            repo_id=repo_id,
            repo_type="model",
            private=args.hub_private_repo,
            exist_ok=True,
        )
        commit = api.upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=directory,
            commit_message=f"Upload {role} adapter after full-epoch training",
        )
        uploads.append(
            {
                "artifact_role": role,
                "repo_id": repo_id,
                "commit_oid": (
                    str(commit.oid) if getattr(commit, "oid", None) else None
                ),
                "commit_url": (
                    str(commit.commit_url)
                    if getattr(commit, "commit_url", None)
                    else None
                ),
            }
        )
        print(f"Đã upload {role}: https://huggingface.co/{repo_id}")
    return uploads


def train(args, dataset, tokenizer, token, config):
    from transformers import Trainer, TrainerCallback

    class FiniteLossCallback(TrainerCallback):
        """Dừng ngay nếu loss/grad norm NaN hoặc Inf thay vì chạy hết epoch."""

        def on_log(self, args, state, control, logs=None, **kwargs):
            for metric_name in ("loss", "eval_loss", "grad_norm"):
                metric_value = (logs or {}).get(metric_name)
                if metric_value is None:
                    continue
                if not math.isfinite(float(metric_value)):
                    raise FloatingPointError(
                        f"{metric_name} không hữu hạn tại global_step="
                        f"{state.global_step}: {metric_value}"
                    )
            return control

    tokenized_dataset = tokenize_dataset(dataset, tokenizer, args.max_length, config)
    del dataset
    gc.collect()
    model = build_qlora_model(args, tokenizer, token)
    training_args = build_training_arguments(args)

    wandb_module = None
    if args.wandb:
        import wandb

        wandb_module = wandb
        wandb.init(
            project="SUPER_CHATBOT",
            job_type="training",
            name=args.wandb_run_name,
            config={
                "domain": config.domain,
                "scenario": config.scenario_name,
                "document_mode": config.document_mode,
                "target_format": config.target_format,
                "mix_gold_percent": config.mix_gold_percent,
                "dataset": args.dataset_file or args.dataset_id,
                "base_model": args.model_base,
                "base_model_revision": args.model_revision,
                "dataset_revision": (
                    None if args.dataset_file else args.dataset_revision
                ),
                "parent_dataset": config.parent_dataset_id,
                "parent_dataset_revision": config.parent_dataset_revision,
                "canonical_benchmark_dataset": (
                    None if args.dataset_file else args.benchmark_dataset_id
                ),
                "canonical_benchmark_revision": (
                    None
                    if args.dataset_file
                    else args.benchmark_dataset_revision
                ),
                "canonical_benchmark_train_split": (
                    None if args.dataset_file else args.benchmark_train_split
                ),
                "canonical_benchmark_test_split": (
                    None if args.dataset_file else args.benchmark_test_split
                ),
                "max_length": args.max_length,
                "train_batch_size": args.train_batch_size,
                "eval_batch_size": args.eval_batch_size,
                "gradient_accumulation_steps": args.gradient_accumulation_steps,
                "effective_batch_size": (
                    args.train_batch_size * args.gradient_accumulation_steps
                ),
                "learning_rate": args.learning_rate,
                "precision": "bf16",
                "attention_implementation": args.attn_implementation,
                "early_stopping": False,
                "train_size": args.train_size,
                "min_eval_size": args.min_eval_size,
            },
        )

    trainer = Trainer(
        model=model,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["test"],
        args=training_args,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
        callbacks=[FiniteLossCallback()],
    )
    try:
        trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
        trainer.save_state()
        artifact_summary = save_dual_final_artifacts(
            trainer, tokenizer, args, config
        )
        if args.push_to_hub:
            artifact_summary["hub_uploads"] = upload_final_artifacts(args, token)
            summary_path = Path(args.output_dir) / "final_artifacts.json"
            summary_path.write_text(
                json.dumps(artifact_summary, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        if wandb_module is not None and wandb_module.run is not None:
            wandb_module.run.summary["best_eval_loss"] = artifact_summary[
                "best_eval_loss"
            ]
            wandb_module.run.summary["best_global_step"] = artifact_summary[
                "best_global_step"
            ]
            wandb_module.run.summary["final_global_step"] = artifact_summary[
                "final_global_step"
            ]
    finally:
        if wandb_module is not None:
            wandb_module.finish()


def run(config):
    args = finalize_runtime_args(parse_args(config), config)
    token = get_hf_token()
    validate_hub_revision_pins(args)
    if not args.dataset_file and not args.benchmark_dataset_id:
        raise ValueError(
            "Training từ Hub bắt buộc có --benchmark-dataset-id để loại "
            "canonical test và ngăn benchmark leakage."
        )
    if not args.validate_only:
        if not args.dataset_file and args.dataset_split.casefold() == "test":
            raise ValueError(
                "Từ chối training trên dataset split='test' để tránh benchmark "
                "leakage. Hãy dùng split='train'."
            )
        require_hf_token_for_upload(args, token)
        validate_final_artifact_targets(args)
        validate_gpu_runtime(args)
    print(f"Domain: {config.domain}")
    print(f"Target format: {config.target_format}")
    print(f"Dataset: {args.dataset_file or args.dataset_id}")
    if not args.dataset_file:
        print(f"Scenario revision: {args.dataset_revision}")
    if args.dataset_file:
        print("Canonical benchmark exclusion: skipped for local dataset-file smoke test")
    elif args.benchmark_dataset_id:
        print(
            "Canonical split authority: "
            f"{args.benchmark_dataset_id}[{args.benchmark_train_split}]; "
            f"leakage audit=[{args.benchmark_test_split}]; "
            f"revision={args.benchmark_dataset_revision}"
        )
    else:
        print("Canonical benchmark exclusion: DISABLED")
    print(f"Base model: {args.model_base}")
    print(f"Base model revision: {args.model_revision}")
    print(
        "Batch config: "
        f"micro={args.train_batch_size}, "
        f"gradient_accumulation={args.gradient_accumulation_steps}, "
        "effective_per_device="
        f"{args.train_batch_size * args.gradient_accumulation_steps}"
    )
    print(
        f"Precision/attention/LR: bf16/{args.attn_implementation}/"
        f"{args.learning_rate:g}"
    )
    print(f"Rolling checkpoints local: {args.output_dir}")
    print(f"Final best local/Hub: {args.best_output_dir} -> {args.hub_best_model_id}")
    print(f"Final last local/Hub: {args.last_output_dir} -> {args.hub_last_model_id}")

    source_dataset = load_source_dataset(args, token, config)
    validate_source_schema(source_dataset, config)
    tokenizer = configure_tokenizer(args.model_base, args.model_revision, token)
    dataframe, selected_max_length = prepare_dataframe(
        source_dataset, tokenizer, args, config
    )
    del source_dataset
    gc.collect()
    args.max_length = selected_max_length
    if args.validate_only:
        eval_size = validate_split_size(
            len(dataframe), args.train_size, args.min_eval_size
        )
        if config.mix_gold_percent is not None:
            gold_train_size, no_gold_train_size = validate_pmix_split_size(
                dataframe, args.train_size, config.mix_gold_percent
            )
            print(
                "PMIX train dự kiến: "
                f"gold={gold_train_size:,}; no_gold={no_gold_train_size:,}."
            )
        print(
            f"Split dự kiến: train={args.train_size:,}; eval={eval_size:,}; "
            f"total={len(dataframe):,}."
        )
        validate_training_schedule(args.train_size, args)
        validate_without_gpu(
            dataframe, tokenizer, selected_max_length, args, config
        )
        return

    dataset = split_dataset(
        dataframe,
        args.train_size,
        min_eval_size=args.min_eval_size,
        mix_gold_percent=config.mix_gold_percent,
        training_columns=training_columns_for_config(config),
    )
    del dataframe
    gc.collect()
    print(f"Train records: {len(dataset['train']):,}")
    print(f"Eval records: {len(dataset['test']):,}")
    validate_training_schedule(len(dataset["train"]), args)
    train(args, dataset, tokenizer, token, config)
