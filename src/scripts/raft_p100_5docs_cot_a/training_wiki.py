"""Fine-tune WIKI S5 P100: Q+G+D1+D2+D3+D4 -> original CoT+Answer.

The pinned five-document dataset passed full remote schema/order, protected
target, retrieval-metadata and sealed-test leakage audits. Runtime starts
conservatively at micro1/GA4.
"""

try:
    from ..training_raft_common import DomainTrainingConfig, run
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from training_raft_common import DomainTrainingConfig, run


DATASET_REVISION = "561f1f0fe19ba602e27e83662a69352c0f3e7764"


CONFIG = DomainTrainingConfig(
    domain="WIKI",
    dataset_id="strongpear/wiki_raft_p100_5docs_cot_a_bge_m3",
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
