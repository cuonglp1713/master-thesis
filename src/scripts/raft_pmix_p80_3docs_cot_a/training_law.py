"""Fine-tune LAW theo RAFT PMIX P80, ba documents -> CoT + Answer.

80% record dùng G+D1+D2; 20% dùng D1+D2+D3 nhưng vẫn giữ nguyên CoT/Answer
gốc đúng thiết kế RAFT. Common pipeline sẽ shuffle ba documents, deduplicate,
tự chọn MAX_LENGTH bằng IQR và giữ chính xác tỷ lệ 80/20 ở train/eval split.

Validate CPU trước khi thuê GPU:
    HF_TOKEN=... python \
        src/scripts/raft_pmix_p80_3docs_cot_a/training_law.py --validate-only

Training GPU:
    HF_TOKEN=... WANDB_API_KEY=... python \
        src/scripts/raft_pmix_p80_3docs_cot_a/training_law.py
"""

try:
    from ..training_raft_common import DomainTrainingConfig, run
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from training_raft_common import DomainTrainingConfig, run


CONFIG = DomainTrainingConfig(
    domain="LAW",
    dataset_id="strongpear/law_raft_pmix_p80_3docs_cot_a_bge_m3",
    dataset_revision="8dfb7ac428ebbf1c64efa41e740b76c1eabc2d8c",
    benchmark_dataset_id=(
        "strongpear/law_QA_with_context_95k_samples_benchmark_split_v1"
    ),
    benchmark_dataset_revision="b2455a28d66befa200ab4030440df1515d6e81e1",
    # Giữ cùng training budget với Q+G+D1+D2 để so sánh công bằng.
    train_size=89_000,
    instruction_intro=(
        "Bạn là một chuyên gia pháp luật với khả năng phân tích và suy luận dựa "
        "trên các điều khoản pháp lý. Nhiệm vụ của bạn là đọc kỹ ngữ cảnh, xem "
        "xét các thông tin liên quan đến luật pháp, và trả lời câu hỏi một cách "
        "chi tiết và chính xác theo quy định hiện hành."
    ),
    document_mode="raft_pmix_p80_3docs",
    scenario_name="RAFT_PMIX_P80_3DOCS_CoT_A",
    version_prefix="RAFT_PMIX_P80_3DOCS_CoT_A",
    mix_gold_percent=80,
    # Builder loại trước một số record lỗi, nên P80 là subset hợp lệ của
    # canonical train chứ không buộc phủ đủ mọi canonical source_row_id.
    require_complete_canonical_train=False,
)


if __name__ == "__main__":
    run(CONFIG)
