"""Fine-tune MEDICAL S5 P100: Q+G+D1+D2+D3+D4 -> original CoT+Answer.

The pinned five-document dataset passed full remote schema/order, protected
target, retrieval-metadata and sealed-test leakage audits. Runtime starts at
micro-batch 1 / gradient accumulation 4.
"""

try:
    from ..training_raft_common import DomainTrainingConfig, run
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from training_raft_common import DomainTrainingConfig, run


DATASET_REVISION = "25fdaa7cf7f08fbf9178446a8191b617f77142b2"


CONFIG = DomainTrainingConfig(
    domain="MEDICAL",
    dataset_id="strongpear/medical_raft_p100_5docs_cot_a_bge_m3",
    dataset_revision=DATASET_REVISION,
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
    document_mode="raft_p100_5docs",
    scenario_name="RAFT_P100_5DOCS_CoT_A",
    version_prefix="RAFT_P100_5DOCS_CoT_A",
    require_complete_canonical_train=False,
    train_batch_size=1,
    eval_batch_size=1,
    gradient_accumulation_steps=4,
)


if __name__ == "__main__":
    run(CONFIG)
