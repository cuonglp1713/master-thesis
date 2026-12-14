# Vietnamese Retrieval-Augmented Fine-Tuning

Code thực nghiệm fine-tuning Llama-3.1-8B cho hỏi đáp tiếng Việt trên ba domain **LAW, MEDICAL và WIKI**, lấy cảm hứng từ RAFT.

## Đọc code theo luồng thực nghiệm

| Nhóm | Script / thư mục | Vai trò |
|---|---|---|
| Chuẩn bị dữ liệu | [data_processing_benchmark_train_test_splits.py](src/scripts/data_processing_benchmark_train_test_splits.py) | Tạo phân hoạch train/holdout chung và kiểm tra trùng lặp cặp hỏi–ngữ cảnh. |
| Dựng dữ liệu training | `data_processing*.py` trong [src/scripts](src/scripts/) | Tạo các kịch bản tỷ lệ có golden document, số passage và CoT/answer-only. |
| Training | `training_{law,medical,wiki}.py` trong [src/scripts](src/scripts/), dùng [training_raft_common.py](src/scripts/training_raft_common.py) | Chạy QLoRA cho S1–S7; có script resume khi cần. |
| Benchmark retrieval | [build_golden_benchmark.py](src/benchmark/build_golden_benchmark.py), [build_rag_benchmark.py](src/benchmark/build_rag_benchmark.py) | Tách reference dùng để chấm khỏi input reader; retrieve BGE-M3 và tạo R3/R5, không ép chèn golden document. |
| Inference | [run_full_inference.py](src/benchmark/run_full_inference.py), [infer_rag.py](src/benchmark/infer_rag.py) | Sinh prediction theo model/domain/retrieval view; hỗ trợ chạy tiếp và kiểm tra coverage. |
| Hard metrics | [score_hard_metrics.py](src/benchmark/score_hard_metrics.py), [eda_hard_metrics.py](src/benchmark/eda_hard_metrics.py) | Chấm mức khớp văn bản với reference và xuất bảng/biểu đồ. |
| LLM-as-a-Judge | [prepare_llm_judge_batch.py](src/benchmark/prepare_llm_judge_batch.py), [merge_llm_judge_batch_outputs.py](src/benchmark/merge_llm_judge_batch_outputs.py), [score_llm_metrics.py](src/benchmark/score_llm_metrics.py) | Chuẩn bị JSONL cho OpenAI Batch, gộp output tải về, validate và tổng hợp điểm. |
| EDA / ablation | [eda_llm_metrics.py](src/benchmark/eda_llm_metrics.py) | Vẽ so sánh fine-tuning với baseline, tỷ lệ golden, CoT, số passage training và R3/R5; tính paired bootstrap CI. |

**Nên đọc phần đánh giá trước:** [hai prompt tiếng Việt](src/benchmark/prompts/) → [JSON schema](src/benchmark/judge_schema.py) → [score_llm_metrics.py](src/benchmark/score_llm_metrics.py) → [eda_llm_metrics.py](src/benchmark/eda_llm_metrics.py).
Rubric tự xây dựng gồm correctness, completeness, answer relevance, faithfulness, noise resistance và domain risk; đây không phải chạy trực tiếp thư viện RAGAs.

## Hướng dẫn và kiểm tra

- [Lệnh training theo kịch bản](docs/LENH_CHAY_TRAINING_RAFT_THEO_KICH_BAN.md).
- [Toàn bộ luồng inference → scoring → EDA](docs/README_BENCHMARK_FULL_MODELS.md).
- [Năm nhóm hình phục vụ phân tích kết quả](docs/README_5_HINH_BENCHMARK_CHO_REPORT.md).
- [Tests](tests/): kiểm tra xử lý dữ liệu, cấu hình training, inference, parser/scoring và EDA bằng fixture; không cần chạy lại full experiment để đọc code.

Các script đọc dữ liệu/model từ Hugging Face; không cần đưa weights, dữ liệu riêng hoặc output OpenAI Batch vào Git để xem implementation.
`full_model_registry.csv` giữ inventory thực nghiệm lịch sử, gồm nhiều exports; phạm vi trình bày cuối trong luận văn là B0 + S1–S7.
Code EDA benchmark nằm trong repo này; các generator dàn trang hình riêng cho report/slide nằm ở repo Overleaf độc lập.

## Token và bảo mật

Đặt `HF_TOKEN` trong environment trước khi chạy notebook/script, không viết token vào source:

```bash
export HF_TOKEN='<your-new-token>'
```

File `.env` đã được ignore; chỉ tạo file này không tự động đưa token vào kernel notebook.
Token từng được commit cần **thu hồi/đổi trên Hugging Face** vì sửa file hiện tại không xóa lịch sử Git; xem [ghi chú bảo mật](docs/SECURITY_CREDENTIALS.md).
