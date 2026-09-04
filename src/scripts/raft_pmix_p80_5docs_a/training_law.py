"""Fine-tune LAW S7 RAFT PMIX P80 five-document Answer-only.

The exact S7 dataset revision is pinned.  The shared trainer derives
``max_length`` from this dataset's answer-only prompt distribution; no length
from the CoT scenario is copied or hard-coded.

CPU preflight::

    HF_TOKEN=... python \
      src/scripts/raft_pmix_p80_5docs_a/training_law.py --validate-only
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


DATASET_REVISION = "1cfbf24e59382ecf956ea19a724e25927ed8e06a"
PARENT_DATASET_REVISION = "98df7c1f50685f7e96ad342d373392f21bb49010"


CONFIG = DomainTrainingConfig(
    domain="LAW",
    dataset_id="strongpear/law_raft_pmix_p80_5docs_a_bge_m3",
    dataset_revision=DATASET_REVISION,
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
    document_mode="raft_pmix_5docs",
    scenario_name="RAFT_PMIX_P80_5DOCS_A",
    version_prefix="RAFT_PMIX_P80_5DOCS_A",
    mix_gold_percent=80,
    require_complete_canonical_train=False,
    target_format=ANSWER_ONLY_TARGET_FORMAT,
    parent_dataset_id="strongpear/law_raft_pmix_p80_5docs_cot_a_bge_m3",
    parent_dataset_revision=PARENT_DATASET_REVISION,
    # Trainer identity uses NFC/casefold, hence 2,940 collapsed rows.
    expected_records_after_deduplication=91_279,
    expected_gold_records_after_deduplication=72_746,
    expected_no_gold_records_after_deduplication=18_533,
    train_batch_size=1,
    eval_batch_size=1,
    gradient_accumulation_steps=4,
)


if __name__ == "__main__":
    run(CONFIG)
