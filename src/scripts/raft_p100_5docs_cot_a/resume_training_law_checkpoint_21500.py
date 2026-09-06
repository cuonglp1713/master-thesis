"""Resume lần ba LAW S5-P100-5DOCS từ rolling checkpoint 21.500.

Script này cố ý không nhận các override training/dataset. Nó khóa lại đúng
recipe của ``training_law.py``, kiểm tra state cần thiết cho một exact Trainer
resume từ run ``v2``, rồi tạo W&B run mới với hậu tố ``v3``.

Preflight local (không load dataset/model):

    uv run --frozen python \
        src/scripts/raft_p100_5docs_cot_a/\
resume_training_law_checkpoint_21500.py --preflight-only

Resume trên một GPU:

    HF_TOKEN=... WANDB_API_KEY=... CUDA_VISIBLE_DEVICES=0 \
        uv run --frozen python \
        src/scripts/raft_p100_5docs_cot_a/\
resume_training_law_checkpoint_21500.py
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

try:
    from .training_law import CONFIG, DATASET_REVISION
    from ..training_raft_common import (
        ATTN_IMPLEMENTATION,
        EVAL_STEPS,
        LEARNING_RATE,
        MIN_EVAL_SIZE,
        MODEL_BASE,
        MODEL_REVISION,
        NUM_TRAIN_EPOCHS,
        SAVE_STEPS,
        SAVE_TOTAL_LIMIT,
        run,
    )
except ImportError:
    # Cho phép chạy trực tiếp file từ repository root giống các entrypoint cũ.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from raft_p100_5docs_cot_a.training_law import CONFIG, DATASET_REVISION
    from training_raft_common import (
        ATTN_IMPLEMENTATION,
        EVAL_STEPS,
        LEARNING_RATE,
        MIN_EVAL_SIZE,
        MODEL_BASE,
        MODEL_REVISION,
        NUM_TRAIN_EPOCHS,
        SAVE_STEPS,
        SAVE_TOTAL_LIMIT,
        run,
    )


EXPECTED_CHECKPOINT_STEP = 21_500
EXPECTED_FINAL_STEP = 22_250
EXPECTED_EFFECTIVE_BATCH_SIZE = 4
CHECKPOINT_DIR = Path(CONFIG.output_dir) / f"checkpoint-{EXPECTED_CHECKPOINT_STEP}"
ORIGINAL_WANDB_RUN_NAME = (
    f"{CONFIG.wandb_run_name}-full-epoch-"
    f"bs{CONFIG.train_batch_size}-ga{CONFIG.gradient_accumulation_steps}-bf16"
)
WANDB_V2_RUN_NAME = f"{ORIGINAL_WANDB_RUN_NAME}-v2"
WANDB_V3_RUN_NAME = f"{ORIGINAL_WANDB_RUN_NAME}-v3"

REQUIRED_CHECKPOINT_FILES = {
    "adapter_config.json",
    "optimizer.pt",
    "rng_state.pth",
    "scheduler.pt",
    "trainer_state.json",
    "training_args.bin",
}
ADAPTER_WEIGHT_FILES = {"adapter_model.safetensors", "adapter_model.bin"}

# Các field quyết định update schedule, sampler/data skip và numerical recipe.
# ``max_length`` cố ý không nằm ở đây: common trainer phải tính lại từ đúng
# full dataset revision thay vì hard-code một con số từ run trước.
EXPECTED_SAVED_TRAINING_ARGUMENTS = {
    "per_device_train_batch_size": CONFIG.train_batch_size,
    "per_device_eval_batch_size": CONFIG.eval_batch_size,
    "gradient_accumulation_steps": CONFIG.gradient_accumulation_steps,
    "num_train_epochs": float(NUM_TRAIN_EPOCHS),
    "max_steps": -1,
    "learning_rate": LEARNING_RATE,
    "warmup_steps": 100,
    "lr_scheduler_type": "cosine",
    "bf16": True,
    "fp16": False,
    "seed": 42,
    "data_seed": None,
    "dataloader_drop_last": False,
    "ignore_data_skip": False,
    "save_only_model": False,
    "output_dir": CONFIG.output_dir,
    # checkpoint-21500 được ghi bởi lần resume v2, không phải original run.
    "run_name": WANDB_V2_RUN_NAME,
}


def parse_resume_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Resume riêng LAW RAFT_P100_5DOCS_CoT_A từ checkpoint-21500; "
            "dataset/model/training recipe không cho phép override."
        )
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Chỉ audit checkpoint local, không load dataset/model và không train.",
    )
    return parser.parse_args(argv)


def _load_saved_training_arguments(path):
    """Load TrainingArguments từ checkpoint do chính project tạo ra."""
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # Tương thích PyTorch cũ chưa có ``weights_only``.
        return torch.load(path, map_location="cpu")


def _normalized_argument(value):
    return getattr(value, "value", value)


def _argument_matches(actual, expected):
    actual = _normalized_argument(actual)
    if isinstance(expected, float) and isinstance(actual, (int, float)):
        return math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=1e-12)
    return actual == expected


def validate_resume_checkpoint(checkpoint_dir=CHECKPOINT_DIR):
    """Fail closed nếu checkpoint không đủ state để resume đúng step/data."""
    checkpoint_path = Path(checkpoint_dir)
    if checkpoint_path.name != f"checkpoint-{EXPECTED_CHECKPOINT_STEP}":
        raise ValueError(
            f"Script này chỉ cho phép checkpoint-{EXPECTED_CHECKPOINT_STEP}, "
            "nhận được: "
            f"{checkpoint_path}"
        )
    if not checkpoint_path.is_dir():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {checkpoint_path}")

    present_files = {path.name for path in checkpoint_path.iterdir() if path.is_file()}
    missing_files = sorted(REQUIRED_CHECKPOINT_FILES - present_files)
    if missing_files:
        raise RuntimeError(
            "Checkpoint không đủ Trainer state để exact resume; thiếu: "
            f"{missing_files}"
        )
    empty_files = sorted(
        filename
        for filename in REQUIRED_CHECKPOINT_FILES
        if not (checkpoint_path / filename).stat().st_size
    )
    if empty_files:
        raise RuntimeError(f"Checkpoint có state file rỗng: {empty_files}")
    if not (present_files & ADAPTER_WEIGHT_FILES):
        raise RuntimeError(
            "Checkpoint thiếu adapter_model.safetensors hoặc adapter_model.bin."
        )
    if not any(
        (checkpoint_path / filename).stat().st_size
        for filename in present_files & ADAPTER_WEIGHT_FILES
    ):
        raise RuntimeError("Checkpoint có adapter weight file rỗng.")

    state_path = checkpoint_path / "trainer_state.json"
    try:
        trainer_state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Không đọc được Trainer state: {state_path}") from error

    global_step = trainer_state.get("global_step")
    max_steps = trainer_state.get("max_steps")
    if global_step != EXPECTED_CHECKPOINT_STEP:
        raise RuntimeError(
            "trainer_state/global_step không khớp checkpoint-21500: "
            f"{global_step!r}"
        )
    if max_steps != EXPECTED_FINAL_STEP:
        raise RuntimeError(
            "trainer_state/max_steps đã lệch lịch 1 epoch của 89.000 samples: "
            f"expected={EXPECTED_FINAL_STEP}, actual={max_steps!r}"
        )

    expected_epoch = EXPECTED_CHECKPOINT_STEP / EXPECTED_FINAL_STEP
    saved_epoch = trainer_state.get("epoch")
    if not isinstance(saved_epoch, (int, float)) or not math.isclose(
        float(saved_epoch), expected_epoch, rel_tol=0.0, abs_tol=1e-4
    ):
        raise RuntimeError(
            "trainer_state/epoch không tương ứng global_step=21500: "
            f"expected≈{expected_epoch:.6f}, actual={saved_epoch!r}"
        )

    try:
        saved_args = _load_saved_training_arguments(
            checkpoint_path / "training_args.bin"
        )
    except Exception as error:
        raise RuntimeError(
            "Không load được training_args.bin để đối chiếu exact recipe."
        ) from error

    mismatches = {}
    for field_name, expected_value in EXPECTED_SAVED_TRAINING_ARGUMENTS.items():
        actual_value = getattr(saved_args, field_name, "<missing>")
        if not _argument_matches(actual_value, expected_value):
            mismatches[field_name] = {
                "expected": expected_value,
                "actual": _normalized_argument(actual_value),
            }
    if mismatches:
        raise RuntimeError(
            "training_args.bin không khớp recipe gốc; từ chối resume để tránh "
            f"lệch batch/schedule: {mismatches}"
        )

    remaining_steps = EXPECTED_FINAL_STEP - EXPECTED_CHECKPOINT_STEP
    return {
        "checkpoint": str(checkpoint_path),
        "global_step": global_step,
        "max_steps": max_steps,
        "remaining_optimizer_steps": remaining_steps,
        "remaining_train_records": remaining_steps * EXPECTED_EFFECTIVE_BATCH_SIZE,
        "dataset": CONFIG.dataset_id,
        "dataset_revision": DATASET_REVISION,
        "base_model": MODEL_BASE,
        "base_model_revision": MODEL_REVISION,
        "source_wandb_run_name": WANDB_V2_RUN_NAME,
        "wandb_run_name": WANDB_V3_RUN_NAME,
    }


def build_common_training_argv(checkpoint_dir=CHECKPOINT_DIR):
    """Khóa toàn bộ identity/recipe, trừ max_length phải audit lại từ data."""
    return [
        "--dataset-id",
        CONFIG.dataset_id,
        "--dataset-revision",
        DATASET_REVISION,
        "--dataset-split",
        "train",
        "--benchmark-dataset-id",
        CONFIG.benchmark_dataset_id,
        "--benchmark-dataset-revision",
        CONFIG.benchmark_dataset_revision,
        "--model-base",
        MODEL_BASE,
        "--model-revision",
        MODEL_REVISION,
        "--output-dir",
        CONFIG.output_dir,
        "--train-size",
        str(CONFIG.train_size),
        "--min-eval-size",
        str(MIN_EVAL_SIZE),
        "--min-question-chars",
        str(CONFIG.min_question_chars),
        "--deduplicate",
        "--shuffle-documents",
        "--train-batch-size",
        str(CONFIG.train_batch_size),
        "--eval-batch-size",
        str(CONFIG.eval_batch_size),
        "--gradient-accumulation-steps",
        str(CONFIG.gradient_accumulation_steps),
        "--learning-rate",
        str(LEARNING_RATE),
        "--eval-steps",
        str(EVAL_STEPS),
        "--save-steps",
        str(SAVE_STEPS),
        "--save-total-limit",
        str(SAVE_TOTAL_LIMIT),
        "--attn-implementation",
        ATTN_IMPLEMENTATION,
        "--resume-from-checkpoint",
        str(checkpoint_dir),
        "--wandb-run-name",
        WANDB_V3_RUN_NAME,
        "--push-to-hub",
        "--wandb",
    ]


def _validate_single_process_resume():
    try:
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
    except ValueError as error:
        raise RuntimeError("WORLD_SIZE phải là số nguyên và bằng 1.") from error
    if world_size != 1:
        raise RuntimeError(
            "Run gốc dùng effective batch=micro1*GA4 trên một process; "
            f"WORLD_SIZE={world_size} sẽ làm lệch schedule."
        )


def _force_new_wandb_run():
    """Không cho W&B vô tình nối lại run id cũ từ environment."""
    removed = []
    for variable in ("WANDB_RUN_ID", "WANDB_RESUME", "WANDB_NAME"):
        if variable in os.environ:
            removed.append(variable)
            os.environ.pop(variable)
    if removed:
        print(f"Đã bỏ W&B resume environment cũ: {', '.join(removed)}")


def main(argv=None):
    resume_args = parse_resume_args(argv)
    _validate_single_process_resume()
    report = validate_resume_checkpoint(CHECKPOINT_DIR)
    print("Resume preflight OK:")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if resume_args.preflight_only:
        return

    _force_new_wandb_run()
    original_argv = sys.argv[:]
    try:
        sys.argv = [original_argv[0], *build_common_training_argv(CHECKPOINT_DIR)]
        run(CONFIG)
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    main()
