# Kế hoạch benchmark full-model RAFT tiếng Việt

**Cập nhật:** 04/10/2026

**Trạng thái training:** hoàn thành `L0 + S1–S7` cho LAW, MEDICAL và WIKI.

**Trạng thái benchmark:** final prediction/hard/LLM-as-a-Judge/EDA hoàn tất
cho LAW, MEDICAL và WIKI. Phase hiện tại là viết report; MEDICAL vừa được
merge/score/push/EDA từ 12 downloaded Batch outputs, không gửi thêm API.

## 1. Phạm vi đã khóa

Benchmark Lớp A mô phỏng RAG thực tế: retriever chạy độc lập và không ép golden
context xuất hiện trong input. Mỗi câu hỏi có hai view dùng chung kết quả
retrieval đã khóa:

- `R3`: ba document đầu;
- `R5`: năm document đầu.

Input canonical:

- golden/reference: `strongpear/vi_raft_golden_benchmark_v1@8037679f6333fd7478e6ede0de95eb235b2634b1`;
- retrieval R3/R5: `strongpear/vi_raft_rag_benchmark_v2@e4455cc49dd63eee4bcee335805ef6c9affca80b`;
- mỗi domain: 200 calibration + 800 final IDs;
- final là tập báo cáo chính; calibration dùng kiểm tra protocol và phân tích
  trước khi mở final.

Không dùng lại benchmark Q+G cũ làm kết quả chính. Lớp B controlled
gold+distractors chưa nằm trong vòng chạy này.

## 2. Ma trận model chính thức

Exact model IDs và Hub SHAs được khóa tại
`src/benchmark/full_model_registry.csv`:

- ba domain;
- `B0` base model;
- `L0` legacy Q+G;
- `S1–S7`, mỗi scenario có `best-eval-loss` và `last-full-epoch`;
- tổng cộng 16 candidate/domain, 48 registry rows.

Phạm vi phân tích:

- `last-full-epoch` là checkpoint chính của S1–S7;
- warehouse giữ nguyên các exports để trace; report không có nhánh
  checkpoint sensitivity, theo quyết định tác giả ngày 04/10;
- B0/L0 là đối chứng;
- S7 Answer-only so trực tiếp với S6 CoT+A; không diễn giải S7 như một model
  có chất lượng CoT.

Inventory report chỉ có 9 readers/domain theo
`../6abe1ea91f9ce31f96098050/tables/report-model-registry.csv`,
tức 14.400 final answer rows/domain và 43.200 tổng. Filter trước tổng hợp;
không lấy 16-export warehouse làm denominator. Current report progress
ở `../REPORT_PROGRESS.md`, ưu tiên living doc này hơn handoff cũ.

## 3. Kho dữ liệu output

### 3.1. Prediction warehouse

`strongpear/vi_raft_predictions_v2` được upsert theo row. Những row pilot còn
đúng exact model/RAG revision được giữ và runner tự bỏ qua; các model/view còn
thiếu được infer bù. Sau audit đầy đủ phải có:

| Split | Rows/model/view | Tổng rows |
|---|---:|---:|
| một domain calibration | 200 | 6.400 |
| một domain final | 800 | 25.600 |
| ba domain, cả hai subset | — | 96.000 |

Mỗi split có `16 model × 2 view`. Không chạy hard/LLM trước khi
`audit_prediction_coverage.py` PASS cả sáu split và ghi exact prediction SHA.

### 3.2. Score warehouse

`strongpear/vi_raft_scores_v2` dùng hai config độc lập:

- `hard`: metric deterministic;
- `judge`: LLM-as-a-Judge.

Mỗi official run thay toàn bộ split `<domain>_<subset>`, vì vậy kết quả pilot
không được trộn với full run. Mọi manifest phải pin exact prediction revision.

## 4. Hard metrics

Chạy lại từ đầu trên đủ 16 candidate/domain và cả R3/R5. Nhóm metric:

- normalized exact match;
- Vietnamese-aware token precision/recall/F1;
- ROUGE-L F1 và chrF2++;
- yes/no accuracy khi áp dụng;
- numeric precision/recall/F1/exact match khi áp dụng;
- legal citation precision/recall/F1/exact match khi áp dụng;
- format compliance, parser success và generation truncation.

Hard metrics là tín hiệu bề mặt, không thay thế đánh giá ngữ nghĩa. Headline
plot dùng `last-full-epoch`; plot sensitivity so thêm best checkpoint.

## 5. LLM-as-a-Judge

### 5.1. Judge đã khóa

- OpenAI Batch API, endpoint `/v1/chat/completions`;
- exact snapshot: `gpt-4o-mini-2024-07-18`;
- prompt tiếng Việt trong `src/benchmark/prompts/`;
- structured JSON schema, temperature 0;
- chia nhiều JSONL shard để phù hợp quota; không đổi model giữa các shard.

Không dùng GPT-4o pilot hoặc gpt4free làm evidence luận văn. Không có human
scoring trong protocol chính.

### 5.2. Hai loại request

Context judge chạy một lần trên mỗi `(benchmark_id, R3/R5)` để phân loại mức
đủ bằng chứng. Answer judge chạy trên mỗi prediction và trả:

- `correctness`: nội dung kết luận có đúng không;
- `completeness`: có bao phủ đủ ý thiết yếu không;
- `answer_relevance`: có trả lời trực tiếp câu hỏi không;
- `faithfulness`: các khẳng định có được context hỗ trợ không;
- `noise_resistance`: có bỏ qua document nhiễu/mâu thuẫn không;
- `domain_risk`: mức rủi ro gây hại hoặc sai lệch domain, thấp hơn tốt hơn.

Không tạo weighted overall score. Báo từng chiều riêng để tránh che khuất
trade-off.

### 5.3. Điều kiện official

Một split chỉ được push `judge` khi:

- run manifest ở `mode=full`;
- dùng đúng `gpt-4o-mini-2024-07-18`, không model override;
- đủ toàn bộ request và custom IDs;
- parser/schema audit PASS;
- mọi failed judge row đã nhận policy khóa `zero_quality_max_risk_v1`;
- `penalized_failure_rows = failed_judge_rows` và không được xóa row lỗi;
- chart chính dùng `score-policy=diagnostic`, tức effective score đã gồm penalty.

`strict` chỉ dùng audit response hợp lệ nguyên bản. Không retry repair Batch
trong official protocol hiện tại.

## 6. Trình tự thực thi

1. Chạy `run_full_inference.py` cho sáu domain/subset; runner tách process theo
   model/view để vLLM giải phóng VRAM.
2. Audit prediction warehouse đủ 96.000 row và pin exact revision.
3. Chạy hard metrics cho sáu split, push config `hard`, rồi sinh EDA.
4. Chuẩn bị OpenAI Batch JSONL full-model bằng exact prediction revision.
5. Upload từng shard; tải output/error bằng Batch ID thật.
6. Merge shard theo `custom_id` và `request_index`.
7. Ingest, giữ failure provenance và áp dụng penalty cố định cho row lỗi.
8. Push config `judge`, sinh EDA diagnostic/effective cùng paired ablation.
9. Chỉ sau khi calibration ổn định mới dùng final để viết kết luận chính.

Lệnh chi tiết và expected row counts nằm trong
[`README_BENCHMARK_FULL_MODELS.md`](README_BENCHMARK_FULL_MODELS.md).

## 7. Câu hỏi nghiên cứu phục vụ luận văn

- S1–S4: giảm tỷ lệ golden-present khi train có tăng robustness trong retrieval
  thực tế không?
- S1/S5 và S2/S6: train với 3 hay 5 documents ảnh hưởng ra sao khi test R3/R5?
- S6/S7: CoT supervision có cải thiện correctness/faithfulness/noise
  resistance so với Answer-only không?
- dùng một reader cố định/scenario/domain, không chọn lại theo metric;
- RAFT variants cải thiện bao nhiêu so với B0 và L0 ở từng domain?
- lợi ích có phụ thuộc context đủ/thiếu golden evidence, R3/R5 và domain không?

Kết luận phải dựa trên effect size, bootstrap confidence interval và phân tích
paired theo cùng benchmark IDs; không kết luận chỉ từ chênh lệch mean rất nhỏ.

## 8. Status ledger

| Hạng mục | Trạng thái |
|---|---|
| Training L0/S1–S7 × 3 domain | `DONE` |
| Full model registry 48 exact revisions | `DONE` |
| RAG benchmark v2 R3/R5 | `FROZEN` |
| Full prediction matrix | `DONE — 96.000 rows, coverage audit PASS` |
| Hard scores full matrix | `DONE` |
| LLM judge mini final | `LAW/MEDICAL/WIKI DONE; official failure policy unchanged` |
| Official EDA v6 + paired ablation | `LAW/MEDICAL/WIKI DONE; selected-row audit PASS` |
| Năm qualitative cases cho report | `FROZEN — xem PHAN_TICH_5_CASE_LLM_JUDGE_CHO_REPORT.md` |
| Năm figure-level cases cho report | `FROZEN — xem README_5_HINH_BENCHMARK_CHO_REPORT.md` |
| Final thesis report | `IN PROGRESS — Chapters 1–6 authored, 7.1 updated with all domains` |

MEDICAL completion record và exact commands ở
`docs/README_BENCHMARK_FULL_MODELS.md`, mục 10. Latest judge snapshot:
`strongpear/vi_raft_scores_v2@3986b986cc2414472e6dfa0393107a567991a4b8`.
LAW/WIKI judge payloads không đổi; các source/prompt/policy pins giữ nguyên.
