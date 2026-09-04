"""Fine-tune WIKI S7 RAFT PMIX P80 five-document Answer-only.

The wrapper pins the exact S7 and S6-parent revisions.  The shared trainer
computes the answer-only token-length distribution and chooses ``max_length``
from IQR plus the exact-P80 minimum-pool floor.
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


DATASET_REVISION = "51711ccdb2f33a444bf9f7f1ab68115dbc36fea1"
PARENT_DATASET_REVISION = "f0b60e82dd865ef470d8a8072089cdf09b6d4372"


CONFIG = DomainTrainingConfig(
    domain="WIKI",
    dataset_id="strongpear/wiki_raft_pmix_p80_5docs_a_bge_m3",
    dataset_revision=DATASET_REVISION,
    benchmark_dataset_id=(
        "strongpear/wiki_QA_with_context_150k_samples_benchmark_split_v1"
    ),
    benchmark_dataset_revision="f360e2fd772baa64cd11415c2317caabdfb41388",
    train_size=144_000,
    instruction_intro=(
        "Bạn là một chuyên gia kiến thức tổng hợp với khả năng suy luận logic. "
        "Nhiệm vụ của bạn là đọc kỹ ngữ cảnh, phân tích thông tin từ các lĩnh vực "
        "đa dạng, và trả lời câu hỏi một cách chính xác và khách quan."
    ),
    document_mode="raft_pmix_5docs",
    scenario_name="RAFT_PMIX_P80_5DOCS_A",
    version_prefix="RAFT_PMIX_P80_5DOCS_A",
    mix_gold_percent=80,
    require_complete_canonical_train=False,
    target_format=ANSWER_ONLY_TARGET_FORMAT,
    parent_dataset_id="strongpear/wiki_raft_pmix_p80_5docs_cot_a_bge_m3",
    parent_dataset_revision=PARENT_DATASET_REVISION,
    expected_records_after_deduplication=145_754,
    expected_gold_records_after_deduplication=116_603,
    expected_no_gold_records_after_deduplication=29_151,
    train_batch_size=1,
    eval_batch_size=1,
    gradient_accumulation_steps=4,
)


if __name__ == "__main__":
    run(CONFIG)
