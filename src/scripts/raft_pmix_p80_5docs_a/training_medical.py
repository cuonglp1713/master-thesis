"""Fine-tune MEDICAL S7 RAFT PMIX P80 five-document Answer-only.

Answer-only semantic dedup leaves 117,836 records.  ``train_size=116,000`` is
the largest round experimental budget used here that preserves exact P80,
effective batch four, and at least 1,000 evaluation records after balancing.
``max_length`` remains data-derived at runtime.
"""

try:
    from ..training_raft_common import (
        ANSWER_ONLY_TARGET_FORMAT,
        DomainTrainingConfig,
        run,
    )
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from training_raft_common import (  # type: ignore
        ANSWER_ONLY_TARGET_FORMAT,
        DomainTrainingConfig,
        run,
    )


DATASET_REVISION = "633aa27ce157492af0970867c8cb69db83cba93e"
PARENT_DATASET_REVISION = "da771d5ac6e809757f99e07d2fdc8a3a344e937c"


CONFIG = DomainTrainingConfig(
    domain="MEDICAL",
    dataset_id="strongpear/medical_raft_pmix_p80_5docs_a_bge_m3",
    dataset_revision=DATASET_REVISION,
    benchmark_dataset_id=(
        "strongpear/medical_QA_with_context_120k_samples_benchmark_split_v1"
    ),
    benchmark_dataset_revision="83aabb4edeab1122730579f5453597ec5bcf0bd8",
    train_size=116_000,
    instruction_intro=(
        "Bạn là một chuyên gia y tế với khả năng suy luận lâm sàng và phân tích "
        "thông tin chính xác. Nhiệm vụ của bạn là đọc kỹ ngữ cảnh, đánh giá các "
        "triệu chứng hoặc thông tin y học được cung cấp, và trả lời câu hỏi một "
        "cách khoa học và đúng quy trình."
    ),
    document_mode="raft_pmix_5docs",
    scenario_name="RAFT_PMIX_P80_5DOCS_A",
    version_prefix="RAFT_PMIX_P80_5DOCS_A",
    mix_gold_percent=80,
    require_complete_canonical_train=False,
    target_format=ANSWER_ONLY_TARGET_FORMAT,
    parent_dataset_id="strongpear/medical_raft_pmix_p80_5docs_cot_a_bge_m3",
    parent_dataset_revision=PARENT_DATASET_REVISION,
    expected_records_after_deduplication=117_836,
    expected_gold_records_after_deduplication=94_013,
    expected_no_gold_records_after_deduplication=23_823,
    train_batch_size=1,
    eval_batch_size=1,
    gradient_accumulation_steps=4,
)


if __name__ == "__main__":
    run(CONFIG)
