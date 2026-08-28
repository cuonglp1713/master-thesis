"""Fine-tune MEDICAL RAFT PMIX P40: three documents -> original CoT+Answer.

Fail-closed wrapper for the cross-domain replication queue.  Materialize and
audit the MEDICAL P40 dataset first, then pin its exact revision below or pass
``--dataset-revision <SHA>``.  MAX_LENGTH is derived by the common trainer from
the actual token distribution with a PMIX-aware train/eval budget floor.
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
    dataset_id="strongpear/medical_raft_pmix_p40_3docs_cot_a_bge_m3",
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
    scenario_name="RAFT_PMIX_P40_3DOCS_CoT_A",
    version_prefix="RAFT_PMIX_P40_3DOCS_CoT_A",
    mix_gold_percent=40,
    require_complete_canonical_train=False,
)


if __name__ == "__main__":
    run(CONFIG)
