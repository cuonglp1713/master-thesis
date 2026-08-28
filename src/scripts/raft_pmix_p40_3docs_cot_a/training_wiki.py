"""Fine-tune WIKI RAFT PMIX P40: three documents -> original CoT+Answer.

Fail-closed wrapper for the cross-domain replication queue.  Materialize and
audit WIKI P40 first, then pin its exact revision below or pass
``--dataset-revision <SHA>``.  MAX_LENGTH remains dataset-derived.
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
    dataset_id="strongpear/wiki_raft_pmix_p40_3docs_cot_a_bge_m3",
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
    scenario_name="RAFT_PMIX_P40_3DOCS_CoT_A",
    version_prefix="RAFT_PMIX_P40_3DOCS_CoT_A",
    mix_gold_percent=40,
    require_complete_canonical_train=False,
)


if __name__ == "__main__":
    run(CONFIG)
