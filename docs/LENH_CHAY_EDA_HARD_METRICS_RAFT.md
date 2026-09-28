# Lệnh chạy EDA hard metrics RAFT

> Cập nhật 28/09/2026: benchmark chính thức phải chạy đủ registry full-model
> rồi mới dùng EDA. Xem thứ tự và lệnh production tại
> [`README_BENCHMARK_FULL_MODELS.md`](README_BENCHMARK_FULL_MODELS.md). Những
> mô tả thiếu S5–S7 phía dưới chỉ phản ánh pilot lịch sử, không phải coverage
> hiện tại.

**Script:** `src/benchmark/eda_hard_metrics.py`  
**Input mặc định:** `strongpear/vi_raft_scores_v2`, config `hard`
**EDA protocol:** `vi_raft_hard_eda_rag_v2`

## 1. Mục tiêu

Script đọc hard-score warehouse trên Hugging Face, audit schema/membership rồi
xuất một bộ artifact dùng được cho phân tích và viết luận văn:

- PNG 300 DPI để xem nhanh/chèn report;
- PDF vector để dùng cho bản luận văn cuối;
- CSV chứa số đã aggregate phía sau biểu đồ;
- manifest JSON ghi exact score revision và toàn bộ phạm vi phân tích;
- `skipped_plots.json` ghi rõ figure nào chưa thể tạo vì thiếu model/view.

Script không gọi LLM judge, không dùng API trả phí và không chấm lại hard
metrics. Primary checkpoint mặc định là `last-full-epoch`; `best-eval-loss`
được giữ ở sensitivity analysis riêng.

## 2. Chạy từ Hugging Face

Nên pin exact SHA được in sau khi push `vi_raft_scores_v2`:

```bash
HF_TOKEN=... uv run python src/benchmark/eda_hard_metrics.py \
  --domain law \
  --subset calibration \
  --score-revision <EXACT_SCORE_DATASET_SHA>
```

Nếu chưa truyền `--score-revision`, script resolve HEAD đúng một lần rồi ghi
exact SHA vào `eda_manifest.json`. Cách này phù hợp để EDA nhanh; figure dùng
trong luận văn nên rerun bằng SHA tường minh.

Output mặc định:

```text
benchmark_artifacts/eda/hard/law_calibration_<sha12>/
```

Muốn chỉ xuất PNG để chạy nhanh:

```bash
HF_TOKEN=... uv run python src/benchmark/eda_hard_metrics.py \
  --domain law \
  --subset calibration \
  --score-revision <EXACT_SCORE_DATASET_SHA> \
  --formats png
```

## 3. Dry-run từ parquet local

Đường này chỉ dành cho review trước khi score được push lên Hub:

```bash
uv run python src/benchmark/eda_hard_metrics.py \
  --domain law \
  --subset calibration \
  --input-file benchmark_artifacts/hard_metrics/law_calibration_rag_hard_v2.parquet \
  --output-dir benchmark_artifacts/eda/hard/law_calibration_local
```

Luồng production vẫn là đọc Hugging Face bằng exact revision.

## 4. Artifact sinh cho full-model matrix

Với B0, L0 và best/last của S1–S7, script sinh các nhóm figure:

| File | Câu hỏi trả lời |
|---|---|
| `01_primary_hard_metrics_by_scenario` | Last epoch của các kịch bản hơn/kém nhau thế nào; B0 và L0 là hai mốc neo |
| `02_p_sweep_3docs_raft_style` | P40/P60/P80/P100 thay đổi ra sao; kiểu trình bày lấy cảm hứng từ RAFT Figure 5 nhưng dùng R3/R5 end-to-end |
| `03_delta_vs_base_heatmap` | Mỗi model cải thiện bao nhiêu điểm phần trăm so với B0 |
| `04_format_and_generation_reliability` | Đúng format, parse bằng marker và không truncate ở mức nào |
| `05_answer_type_metrics` | Yes/No, số và trích dẫn pháp lý; luôn ghi kèm số mẫu applicable `n` |
| `06_win_tie_loss_vs_base` | Trên cùng 200 câu, model thắng/hòa/thua B0 bao nhiêu theo Token F1 |
| `07_answer_length_vs_token_f1` | Model dài dòng hay ngắn gọn và quan hệ với lexical score |
| `08_best_vs_last_checkpoint_sensitivity` | Best-eval-loss khác last-full-epoch bao nhiêu |

Mỗi figure có cả `.png` và `.pdf` nếu giữ `--formats png,pdf` mặc định.

Các bảng đi kèm:

```text
model_summary.csv
model_inventory.csv
delta_vs_base.csv
win_tie_loss_vs_base.csv
checkpoint_sensitivity.csv
eda_manifest.json
skipped_plots.json
```

`model_inventory.csv` phải liệt kê đủ S1–S7. Nếu scenario nào mang trạng thái
`missing`, full-model score split chưa hợp lệ và phải dừng để chạy bù.

## 5. Figure tự kích hoạt khi có thêm model/view

| File | Điều kiện |
|---|---|
| `09_train_document_count_ablation` | Có S1-vs-S5 hoặc S2-vs-S6 để so 3D-vs-5D |
| `10_cot_vs_answer_only_ablation` | Có đủ S6 CoT+A và S7 Answer-only |
| `11_test_document_topk_robustness_raft_style` | Có ít nhất hai evaluation view với số Top-k khác nhau |
| `12_retrieval_hit_conditioned_performance_r3/r5` | Trong view có cả case exact G được retrieve và case G vắng khỏi visible Top-k |

P-sweep trên R3/R5 là kết quả end-to-end Lớp A, không phải bản sao Figure 5
controlled. Plot Top-k dùng được khi có cả R3 và R5; chỉ hai mốc này chưa phải
sweep R1..R10 đầy đủ như RAFT Figure 6.

`retrieval_hit_conditioned.csv` và Figure 12 tách model score theo
`has_exact_gold`. Đây là phân tích quan trọng để không quy lỗi retriever miss
cho reader. Nhóm G vắng vẫn có `context_sufficiency_status=unknown` cho tới khi
alternate-evidence audit hoàn tất.

## 6. Quy tắc đọc biểu đồ

1. Calibration dùng để khám phá dữ liệu, kiểm tra protocol và chuẩn bị rubric;
   không phải headline result cuối của luận văn.
2. Token F1, ROUGE-L và chrF2++ đo lexical overlap, không đủ để kết luận một
   câu trả lời diễn đạt khác là sai.
3. Yes/No/Numeric/Legal citation chỉ tính trên câu applicable; luôn đọc điểm
   cùng `n`, đặc biệt LAW calibration hiện có rất ít câu Yes/No và citation.
4. Main plot dùng last-full-epoch theo policy đã chốt. Best-eval-loss không
   được chọn hậu nghiệm chỉ vì một metric calibration đẹp hơn.
5. B0 được giữ trong mọi plot phù hợp. Checkpoint sensitivity không có B0 vì
   pretrained base không tồn tại cặp best-vs-last.

Sau khi chạy xong, giữ nguyên cả folder và gửi `eda_manifest.json` cùng các PNG
để review. Nhận xét chính thức sẽ được viết sau khi kiểm tra revision, model
coverage và từng biểu đồ.
