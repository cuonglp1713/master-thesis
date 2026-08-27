"""Fine-tune LAW RAFT PMIX P60, three visible documents -> original CoT+Answer.

60% records use G+D1+D2; 40% use D1+D2+D3.  The common trainer rebuilds the
full repaired prompts, removes normalized duplicates, derives MAX_LENGTH from
Q3 + 1.5*IQR, filters outliers, and preserves an exact 60/40 train/eval mix.

CPU preflight before renting the H200:
    HF_TOKEN=... python \
        src/scripts/raft_pmix_p60_3docs_cot_a/training_law.py --validate-only

Full H200 training is intentionally not run on a local workstation:
    HF_TOKEN=... WANDB_API_KEY=... python \
        src/scripts/raft_pmix_p60_3docs_cot_a/training_law.py
"""

try:
    from ..training_raft_common import DomainTrainingConfig, run
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from training_raft_common import DomainTrainingConfig, run


REPAIRED_DATASET_REVISION = "e7f09e8d45b3ccbd31fb82017bff63b730ecc24a"


CONFIG = DomainTrainingConfig(
    domain="LAW",
    dataset_id="strongpear/law_raft_pmix_p60_3docs_cot_a_bge_m3",
    dataset_revision=REPAIRED_DATASET_REVISION,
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
    scenario_name="RAFT_PMIX_P60_3DOCS_CoT_A",
    version_prefix="RAFT_PMIX_P60_3DOCS_CoT_A",
    mix_gold_percent=60,
    require_complete_canonical_train=False,
)


if __name__ == "__main__":
    run(CONFIG)
