"""Fine-tune MEDICAL RAFT PMIX P80 with exactly five visible documents.

80% rows expose G+D1+D2+D3+D4; 20% expose D1+D2+D3+D4+D5 and retain the
original CoT/answer. Runtime uses the shared five-document memory recipe.

CPU preflight::

    HF_TOKEN=... python \
      src/scripts/raft_pmix_p80_5docs_cot_a/training_medical.py --validate-only
"""

try:
    from ..training_raft_common import DomainTrainingConfig, run
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from training_raft_common import DomainTrainingConfig, run


DATASET_REVISION = "da771d5ac6e809757f99e07d2fdc8a3a344e937c"


CONFIG = DomainTrainingConfig(
    domain="MEDICAL",
    dataset_id="strongpear/medical_raft_pmix_p80_5docs_cot_a_bge_m3",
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
    document_mode="raft_pmix_5docs",
    scenario_name="RAFT_PMIX_P80_5DOCS_CoT_A",
    version_prefix="RAFT_PMIX_P80_5DOCS_CoT_A",
    mix_gold_percent=80,
    require_complete_canonical_train=False,
    # Exact-revision semantic audit: 121,205 raw -> 120,673 unique rows.
    expected_records_after_deduplication=120_673,
    train_batch_size=1,
    eval_batch_size=1,
    gradient_accumulation_steps=4,
)


if __name__ == "__main__":
    run(CONFIG)
