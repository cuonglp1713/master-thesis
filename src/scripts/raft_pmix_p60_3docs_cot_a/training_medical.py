"""Fine-tune MEDICAL RAFT PMIX P60: three documents -> original CoT+Answer.

The dataset must be materialized, audited and pinned before this wrapper can
run.  ``DATASET_REVISION=None`` is intentional: mutable Hub HEAD is rejected.
After data processing prints the exact SHA, pin it below (preferred) or pass
``--dataset-revision <SHA>`` for the CPU preflight and final H200 run.
"""

try:
    from ..training_raft_common import DomainTrainingConfig, run
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from training_raft_common import DomainTrainingConfig, run


DATASET_REVISION = None


CONFIG = DomainTrainingConfig(
    domain="MEDICAL",
    dataset_id="strongpear/medical_raft_pmix_p60_3docs_cot_a_bge_m3",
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
    document_mode="raft_pmix_3docs",
    scenario_name="RAFT_PMIX_P60_3DOCS_CoT_A",
    version_prefix="RAFT_PMIX_P60_3DOCS_CoT_A",
    mix_gold_percent=60,
    require_complete_canonical_train=False,
)


if __name__ == "__main__":
    run(CONFIG)
