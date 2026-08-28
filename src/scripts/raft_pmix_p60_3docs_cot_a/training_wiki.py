"""Fine-tune WIKI RAFT PMIX P60: three documents -> original CoT+Answer.

The dataset must be materialized, audited and pinned before this wrapper can
run.  ``DATASET_REVISION=None`` deliberately rejects mutable Hub HEAD.  Pin the
exact SHA below, or pass ``--dataset-revision <SHA>`` for preflight/training.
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
    domain="WIKI",
    dataset_id="strongpear/wiki_raft_pmix_p60_3docs_cot_a_bge_m3",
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
    document_mode="raft_pmix_3docs",
    scenario_name="RAFT_PMIX_P60_3DOCS_CoT_A",
    version_prefix="RAFT_PMIX_P60_3DOCS_CoT_A",
    mix_gold_percent=60,
    require_complete_canonical_train=False,
)


if __name__ == "__main__":
    run(CONFIG)
