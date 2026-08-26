"""Fine-tune WIKI theo RAFT PMIX P80, ba documents -> CoT + Answer.

80% record dùng G+D1+D2; 20% dùng D1+D2+D3 và giữ nguyên target gốc.
Recipe QLoRA, prompt, tokenizer và runtime dùng chung với baseline P100.

Validate CPU:
    HF_TOKEN=... python \
        src/scripts/raft_pmix_p80_3docs_cot_a/training_wiki.py --validate-only

Training GPU:
    HF_TOKEN=... WANDB_API_KEY=... python \
        src/scripts/raft_pmix_p80_3docs_cot_a/training_wiki.py
"""

try:
    from ..training_raft_common import DomainTrainingConfig, run
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from training_raft_common import DomainTrainingConfig, run


CONFIG = DomainTrainingConfig(
    domain="WIKI",
    dataset_id="strongpear/wiki_raft_pmix_p80_3docs_cot_a_bge_m3",
    dataset_revision="241a6a34b1ad79389f234d6cee29c8e94abaf2af",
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
    document_mode="raft_pmix_p80_3docs",
    scenario_name="RAFT_PMIX_P80_3DOCS_CoT_A",
    version_prefix="RAFT_PMIX_P80_3DOCS_CoT_A",
    mix_gold_percent=80,
    require_complete_canonical_train=False,
    # MAX_LENGTH=2.845 dài hơn LAW; giữ effective batch=4 với micro1/GA4.
    train_batch_size=1,
    eval_batch_size=1,
    gradient_accumulation_steps=4,
)


if __name__ == "__main__":
    run(CONFIG)
