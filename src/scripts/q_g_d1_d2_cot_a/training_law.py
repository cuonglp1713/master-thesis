"""Fine-tune Llama 3.1 8B cho LAW: Q + G + D1 + D2 -> CoT + Answer.

Prompt, tokenizer, base model và LoRA bám theo
``LAW_Training Llama3.1_90k_samples.ipynb``. Runtime dùng BF16, micro-batch 2
và gradient accumulation 2 để ổn định hơn và giảm peak VRAM. Pipeline dùng
chung sẽ lọc dữ liệu lỗi, deduplicate, xáo trộn vị trí G/D1/D2 và tự tính
MAX_LENGTH bằng IQR.

Smoke test CPU:
    python src/scripts/q_g_d1_d2_cot_a/training_law.py \
        --validate-only \
        --dataset-file /tmp/law_q_g_d1_d2_test_final.parquet \
        --train-size 4 --min-eval-size 1 --max-length 4096

Training trên GPU server:
    HF_TOKEN=... WANDB_API_KEY=... python \
        src/scripts/q_g_d1_d2_cot_a/training_law.py
"""

try:
    from ..training_raft_common import DomainTrainingConfig, run
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from training_raft_common import DomainTrainingConfig, run


CONFIG = DomainTrainingConfig(
    domain="LAW",
    dataset_id="strongpear/law_q_g_d1_d2_cot_a_bge_m3",
    dataset_revision="d9705d3141c5305703ac86dfb00eeae00ae17ad5",
    benchmark_dataset_id=(
        "strongpear/law_QA_with_context_95k_samples_benchmark_split_v1"
    ),
    benchmark_dataset_revision="b2455a28d66befa200ab4030440df1515d6e81e1",
    train_size=89_000,
    instruction_intro=(
        "Bạn là một chuyên gia pháp luật với khả năng phân tích và suy luận dựa "
        "trên các điều khoản pháp lý. Nhiệm vụ của bạn là đọc kỹ ngữ cảnh, xem "
        "xét các thông tin liên quan đến luật pháp, và trả lời câu hỏi một cách "
        "chi tiết và chính xác theo quy định hiện hành."
    ),
)


if __name__ == "__main__":
    run(CONFIG)
