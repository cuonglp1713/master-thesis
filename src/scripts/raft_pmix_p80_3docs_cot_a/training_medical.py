"""Fine-tune MEDICAL theo RAFT PMIX P80, ba documents -> CoT + Answer.

80% record dùng G+D1+D2; 20% dùng D1+D2+D3 và giữ nguyên target gốc.
Recipe QLoRA, prompt, tokenizer và runtime dùng chung với baseline P100.

Validate CPU:
    HF_TOKEN=... python \
        src/scripts/raft_pmix_p80_3docs_cot_a/training_medical.py --validate-only

Training GPU:
    HF_TOKEN=... WANDB_API_KEY=... python \
        src/scripts/raft_pmix_p80_3docs_cot_a/training_medical.py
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
    dataset_id="strongpear/medical_raft_pmix_p80_3docs_cot_a_bge_m3",
    dataset_revision="4e8120a1d20ef76dab9d7855418ee5a9227dc1be",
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
    document_mode="raft_pmix_p80_3docs",
    scenario_name="RAFT_PMIX_P80_3DOCS_CoT_A",
    version_prefix="RAFT_PMIX_P80_3DOCS_CoT_A",
    mix_gold_percent=80,
    require_complete_canonical_train=False,
    # MAX_LENGTH=2.807 dài hơn LAW; giảm micro-batch để có VRAM headroom,
    # tăng GA tương ứng nên effective batch vẫn bằng 4.
    train_batch_size=1,
    eval_batch_size=1,
    gradient_accumulation_steps=4,
)


if __name__ == "__main__":
    run(CONFIG)
