"""Fine-tune Llama 3.1 8B cho WIKI: Q + G + D1 + D2 -> CoT + Answer.

Prompt, tokenizer, base model và LoRA bám theo
``WIKI_Training Llama3.1_150k_samples.ipynb``. Runtime ổn định/VRAM dùng chung
giữa ba domain; MAX_LENGTH được tính lại từ dataset mới theo upper fence Q3 +
1.5*IQR và G/D1/D2 được xáo trộn deterministic.

Smoke test CPU:
    python src/scripts/q_g_d1_d2_cot_a/training_wiki.py \
        --validate-only \
        --dataset-file /tmp/wiki_q_g_d1_d2_test.parquet \
        --train-size 4 --min-eval-size 1 --max-length 4096

Training trên GPU server:
    HF_TOKEN=... WANDB_API_KEY=... python \
        src/scripts/q_g_d1_d2_cot_a/training_wiki.py
"""

try:
    from ..training_raft_common import DomainTrainingConfig, run
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from training_raft_common import DomainTrainingConfig, run


CONFIG = DomainTrainingConfig(
    domain="WIKI",
    dataset_id="strongpear/wiki_q_g_d1_d2_cot_a_bge_m3",
    dataset_revision="9cbea8bb61345603e43aa7dc0795900abf6388e7",
    benchmark_dataset_id=(
        "strongpear/wiki_QA_with_context_150k_samples_benchmark_split_v1"
    ),
    benchmark_dataset_revision="f360e2fd772baa64cd11415c2317caabdfb41388",
    # Sau canonical alignment + cleaning + IQR còn 145.749 mẫu. Dùng 144k
    # train để giữ 1.749 validation record và vượt min_eval_size=1.000.
    train_size=144_000,
    instruction_intro=(
        "Bạn là một chuyên gia kiến thức tổng hợp với khả năng suy luận logic. "
        "Nhiệm vụ của bạn là đọc kỹ ngữ cảnh, phân tích thông tin từ các lĩnh vực "
        "đa dạng, và trả lời câu hỏi một cách chính xác và khách quan."
    ),
)


if __name__ == "__main__":
    run(CONFIG)
