"""Fine-tune LAW RAFT PMIX P40 from its audited exact Hub revision.

40% records use G+D1+D2 and 60% use D1+D2+D3.  Training keeps the same LAW
instruction, QLoRA recipe, full-epoch policy, canonical leakage gate and dual
best/last artifacts as P60.

The common trainer derives MAX_LENGTH from the full prompt distribution.  Its
PMIX-aware floor keeps enough rows in both 40/60 strata for 89k train and at
least 1k eval, so this wrapper no longer needs a hand-written --max-length.

Run the CPU preflight with:

    HF_TOKEN=... python \
        src/scripts/raft_pmix_p40_3docs_cot_a/training_law.py --validate-only

Then use the same command without ``--validate-only`` on the H200.
"""

try:
    from ..training_raft_common import DomainTrainingConfig, run
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from training_raft_common import DomainTrainingConfig, run


DATASET_REVISION = "fca96ea6fd9948d0a0be0636844554790da1beb4"


CONFIG = DomainTrainingConfig(
    domain="LAW",
    dataset_id="strongpear/law_raft_pmix_p40_3docs_cot_a_bge_m3",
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
    document_mode="raft_pmix_3docs",
    scenario_name="RAFT_PMIX_P40_3DOCS_CoT_A",
    version_prefix="RAFT_PMIX_P40_3DOCS_CoT_A",
    mix_gold_percent=40,
    require_complete_canonical_train=False,
)


if __name__ == "__main__":
    run(CONFIG)
