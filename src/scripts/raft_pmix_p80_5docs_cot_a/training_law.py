"""Fine-tune LAW RAFT PMIX P80 with exactly five visible documents.

80% rows expose G+D1+D2+D3+D4. The other 20% expose D1+D2+D3+D4+D5
while retaining the original CoT and answer, matching the RAFT training
intervention. The exact dataset and canonical benchmark revisions are pinned.

CPU preflight before renting a GPU::

    HF_TOKEN=... python \
      src/scripts/raft_pmix_p80_5docs_cot_a/training_law.py --validate-only

GPU training::

    HF_TOKEN=... WANDB_API_KEY=... CUDA_VISIBLE_DEVICES=0 python \
      src/scripts/raft_pmix_p80_5docs_cot_a/training_law.py
"""

try:
    from ..training_raft_common import DomainTrainingConfig, run
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from training_raft_common import DomainTrainingConfig, run


DATASET_REVISION = "98df7c1f50685f7e96ad342d373392f21bb49010"


CONFIG = DomainTrainingConfig(
    domain="LAW",
    dataset_id="strongpear/law_raft_pmix_p80_5docs_cot_a_bge_m3",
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
    scenario_name="RAFT_PMIX_P80_5DOCS_CoT_A",
    version_prefix="RAFT_PMIX_P80_5DOCS_CoT_A",
    mix_gold_percent=80,
    require_complete_canonical_train=False,
    # Exact-revision semantic audit: 94,219 raw -> 92,798 unique visible
    # document-set + Q/CoT/Answer identities before exact-ratio balancing.
    expected_records_after_deduplication=92_798,
    # Five-document prompts need more activation memory than three-doc modes.
    # Keep effective batch=4 consistently across all three domains.
    train_batch_size=1,
    eval_batch_size=1,
    gradient_accumulation_steps=4,
)


if __name__ == "__main__":
    run(CONFIG)
