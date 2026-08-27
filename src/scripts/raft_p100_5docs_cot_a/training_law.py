"""Fine-tune LAW S5: Q + G + D1 + D2 + D3 + D4 -> CoT + Answer.

Dataset và canonical benchmark đều được pin exact revision. Trainer kiểm tra
contract năm documents, loại component-level duplicates trước IQR/split, chạy
đủ một epoch và lưu riêng best-eval-loss cùng last-full-epoch.

CPU preflight bắt buộc trước khi thuê GPU:

    HF_TOKEN=... python \
        src/scripts/raft_p100_5docs_cot_a/training_law.py --validate-only

Training H200 (micro-batch 1 để có headroom cho prompt năm documents):

    HF_TOKEN=... WANDB_API_KEY=... CUDA_VISIBLE_DEVICES=0 python \
        src/scripts/raft_p100_5docs_cot_a/training_law.py
"""

try:
    from ..training_raft_common import DomainTrainingConfig, run
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from training_raft_common import DomainTrainingConfig, run


DATASET_REVISION = "62978c379c309c35869598979388eb57c08ca94b"


CONFIG = DomainTrainingConfig(
    domain="LAW",
    dataset_id="strongpear/law_raft_p100_5docs_cot_a_bge_m3",
    dataset_revision=DATASET_REVISION,
    benchmark_dataset_id=(
        "strongpear/law_QA_with_context_95k_samples_benchmark_split_v1"
    ),
    benchmark_dataset_revision="b2455a28d66befa200ab4030440df1515d6e81e1",
    # Giữ cùng sample/update budget với các scenario trước để benchmark công bằng.
    train_size=89_000,
    instruction_intro=(
        "Bạn là một chuyên gia pháp luật với khả năng phân tích và suy luận dựa "
        "trên các điều khoản pháp lý. Nhiệm vụ của bạn là đọc kỹ ngữ cảnh, xem "
        "xét các thông tin liên quan đến luật pháp, và trả lời câu hỏi một cách "
        "chi tiết và chính xác theo quy định hiện hành."
    ),
    document_mode="raft_p100_5docs",
    scenario_name="RAFT_P100_5DOCS_CoT_A",
    version_prefix="RAFT_P100_5DOCS_CoT_A",
    # Builder đã loại 60 canonical rows lỗi trước khi tạo S5.
    require_complete_canonical_train=False,
    # Full exact-revision training identity audit: 94,219 raw -> 92,374
    # normalized semantic rows. Con số này gồm 1 near-duplicate chỉ khác chữ
    # hoa "cổ/Cổ" trong answer; khóa gate để trainer không quay về exact-context
    # dedup (chỉ loại 33) hay raw-string document-set dedup (loại 1,844).
    expected_records_after_deduplication=92_374,
    # Prompt 5 docs dài hơn 3 docs: giữ effective batch=4 nhưng hạ micro-batch
    # để giảm activation peak trên H200. Chỉ tăng sau một full CPU preflight và
    # GPU memory probe của đúng max_length S5.
    train_batch_size=1,
    eval_batch_size=1,
    gradient_accumulation_steps=4,
)


if __name__ == "__main__":
    run(CONFIG)
