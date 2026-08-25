"""Fine-tune Llama 3.1 8B cho LAW: Q + G + D1 + D2 -> CoT + Answer.

Prompt, tokenizer, base model và LoRA bám theo
``LAW_Training Llama3.1_90k_samples.ipynb``. Runtime dùng BF16, micro-batch 2
và gradient accumulation 2 để ổn định hơn và giảm peak VRAM. Pipeline dùng
chung sẽ lọc dữ liệu lỗi, deduplicate, xáo trộn vị trí G/D1/D2 và tự tính
MAX_LENGTH bằng IQR.

Smoke test CPU:
    python src/scripts/training_law_q_g_d1_d2_cot_a.py \
        --validate-only \
        --dataset-file /tmp/law_q_g_d1_d2_test_final.parquet

Training trên GPU server:
    HF_TOKEN=... WANDB_API_KEY=... python \
        src/scripts/training_law_q_g_d1_d2_cot_a.py
"""

try:
    from .training_q_g_d1_d2_cot_a_common import DomainTrainingConfig, run
except ImportError:
    from training_q_g_d1_d2_cot_a_common import DomainTrainingConfig, run


CONFIG = DomainTrainingConfig(
    domain="LAW",
    dataset_id="strongpear/law_q_g_d1_d2_cot_a_bge_m3",
    train_size=90_000,
    instruction_intro=(
        "Bạn là một chuyên gia pháp luật với khả năng phân tích và suy luận dựa "
        "trên các điều khoản pháp lý. Nhiệm vụ của bạn là đọc kỹ ngữ cảnh, xem "
        "xét các thông tin liên quan đến luật pháp, và trả lời câu hỏi một cách "
        "chi tiết và chính xác theo quy định hiện hành."
    ),
)


if __name__ == "__main__":
    run(CONFIG)
