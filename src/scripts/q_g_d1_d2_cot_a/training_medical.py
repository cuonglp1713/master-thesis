"""Fine-tune Llama 3.1 8B cho MEDICAL: Q + G + D1 + D2 -> CoT + Answer.

Prompt, tokenizer, base model và LoRA bám theo
``MEDICAL_Training Llama3.1_120k_samples.ipynb``. Runtime ổn định/VRAM dùng
chung giữa ba domain; MAX_LENGTH được tính lại từ dataset mới theo upper fence
Q3 + 1.5*IQR và G/D1/D2 được xáo trộn deterministic.

Smoke test CPU:
    python src/scripts/q_g_d1_d2_cot_a/training_medical.py \
        --validate-only \
        --dataset-file /tmp/medical_q_g_d1_d2_test.parquet \
        --train-size 4 --min-eval-size 1 --max-length 4096

Training trên GPU server:
    HF_TOKEN=... WANDB_API_KEY=... python \
        src/scripts/q_g_d1_d2_cot_a/training_medical.py
"""

try:
    from ..training_raft_common import DomainTrainingConfig, run
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from training_raft_common import DomainTrainingConfig, run


CONFIG = DomainTrainingConfig(
    domain="MEDICAL",
    dataset_id="strongpear/medical_q_g_d1_d2_cot_a_bge_m3",
    dataset_revision="26e7815c141cccb56ae3a503097c583a460f8f35",
    benchmark_dataset_id=(
        "strongpear/medical_QA_with_context_120k_samples_benchmark_split_v1"
    ),
    benchmark_dataset_revision="83aabb4edeab1122730579f5453597ec5bcf0bd8",
    train_size=119_000,
    instruction_intro=(
        "Bạn là một chuyên gia y tế với khả năng suy luận lâm sàng và phân tích "
        "thông tin chính xác. Nhiệm vụ của bạn là đọc kỹ ngữ cảnh, đánh giá các "
        "triệu chứng hoặc thông tin y học được cung cấp, và trả lời câu hỏi một "
        "cách khoa học và đúng quy trình."
    ),
)


if __name__ == "__main__":
    run(CONFIG)
