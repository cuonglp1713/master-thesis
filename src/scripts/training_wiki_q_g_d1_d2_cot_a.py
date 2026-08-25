"""Fine-tune Llama 3.1 8B cho WIKI: Q + G + D1 + D2 -> CoT + Answer.

Prompt, tokenizer, base model và LoRA bám theo
``WIKI_Training Llama3.1_150k_samples.ipynb``. Runtime ổn định/VRAM dùng chung
giữa ba domain; MAX_LENGTH được tính lại từ dataset mới theo upper fence Q3 +
1.5*IQR và G/D1/D2 được xáo trộn deterministic.

Smoke test CPU:
    python src/scripts/training_wiki_q_g_d1_d2_cot_a.py \
        --validate-only \
        --dataset-file /tmp/wiki_q_g_d1_d2_test.parquet

Training trên GPU server:
    HF_TOKEN=... WANDB_API_KEY=... python \
        src/scripts/training_wiki_q_g_d1_d2_cot_a.py
"""

try:
    from .training_q_g_d1_d2_cot_a_common import DomainTrainingConfig, run
except ImportError:
    from training_q_g_d1_d2_cot_a_common import DomainTrainingConfig, run


CONFIG = DomainTrainingConfig(
    domain="WIKI",
    dataset_id="strongpear/wiki_q_g_d1_d2_cot_a_bge_m3",
    # Dataset vẫn mang nhãn 150k theo quy ước; sau clean + IQR còn 146,739 mẫu.
    # Dùng 145k train để giữ lại tập eval độc lập, tương tự LAW và MEDICAL.
    train_size=145_000,
    instruction_intro=(
        "Bạn là một chuyên gia kiến thức tổng hợp với khả năng suy luận logic. "
        "Nhiệm vụ của bạn là đọc kỹ ngữ cảnh, phân tích thông tin từ các lĩnh vực "
        "đa dạng, và trả lời câu hỏi một cách chính xác và khách quan."
    ),
)


if __name__ == "__main__":
    run(CONFIG)
