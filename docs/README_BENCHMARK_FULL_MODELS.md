# README chạy benchmark full-model RAFT

Tài liệu này là entry point duy nhất cho vòng benchmark chính thức sau khi
training `L0 + S1–S7` đã hoàn tất. Chạy theo thứ tự; không chạy hard/LLM trước
khi prediction audit PASS.

## 0. Contract cố định

```text
RAG benchmark : strongpear/vi_raft_rag_benchmark_v2
RAG revision  : e4455cc49dd63eee4bcee335805ef6c9affca80b
Predictions   : strongpear/vi_raft_predictions_v2
Scores        : strongpear/vi_raft_scores_v2
Judge model   : gpt-4o-mini-2024-07-18
Registry      : src/benchmark/full_model_registry.csv
```

Registry có 16 candidate/domain: B0, L0, best/last của S1–S7. `all` luôn là
scope chính thức. Các lệnh dưới đây giả định `HF_TOKEN` đã có trong environment.

## 1. Kiểm tra code và registry

```bash
UV_CACHE_DIR=/tmp/thesis-uv-cache uv run --frozen python -m unittest discover \
  -s tests/benchmark -t .

HF_TOKEN=... uv run --frozen python src/benchmark/run_full_inference.py \
  --domain law --subset calibration --model-scope all --print-only
```

Lệnh thứ hai phải in 32 child commands: 16 model × R3/R5. Nó không infer.

## 2. Infer bù toàn bộ prediction matrix

Runner là idempotent: row cũ chỉ được giữ khi model revision, input hash và
decoding contract đều đúng; phần thiếu được infer rồi upsert. Không chạy song
song hai writer cùng ghi một Hub split.

Vì LAW calibration đã chạy xong, có thể treo máy chạy tuần tự toàn bộ năm
stage còn lại bằng đúng một lệnh:

```bash
HF_TOKEN=... uv run --frozen python \
  src/benchmark/run_remaining_full_inference.py --gpu 0
```

Script chạy theo thứ tự LAW final → MEDICAL calibration/final → WIKI
calibration/final và dừng ngay nếu một stage lỗi. Nếu máy/process bị ngắt, chạy
lại cùng lệnh; các row đã hoàn tất được runner con nhận diện và không infer lại.
Muốn xem trước đúng năm stage mà không chạy GPU:

```bash
HF_TOKEN=... uv run --frozen python \
  src/benchmark/run_remaining_full_inference.py --gpu 0 --print-only
```

Các lệnh riêng lẻ bên dưới được giữ để chạy thủ công khi cần.

### LAW

```bash
HF_TOKEN=... uv run --frozen python src/benchmark/run_full_inference.py \
  --domain law --subset calibration --model-scope all --gpu 0

HF_TOKEN=... uv run --frozen python src/benchmark/run_full_inference.py \
  --domain law --subset final --model-scope all --gpu 0
```

### MEDICAL

```bash
HF_TOKEN=... uv run --frozen python src/benchmark/run_full_inference.py \
  --domain medical --subset calibration --model-scope all --gpu 0

HF_TOKEN=... uv run --frozen python src/benchmark/run_full_inference.py \
  --domain medical --subset final --model-scope all --gpu 0
```

### WIKI

```bash
HF_TOKEN=... uv run --frozen python src/benchmark/run_full_inference.py \
  --domain wiki --subset calibration --model-scope all --gpu 0

HF_TOKEN=... uv run --frozen python src/benchmark/run_full_inference.py \
  --domain wiki --subset final --model-scope all --gpu 0
```

Nếu cần giảm VRAM/concurrency, thêm `--max-num-seqs 4` hoặc hạ
`--gpu-memory-utilization`; không đổi decoding contract.

Expected rows:

- mỗi calibration split: `16 × 2 × 200 = 6.400`;
- mỗi final split: `16 × 2 × 800 = 25.600`;
- toàn warehouse sau đủ ba domain: `96.000`.

## 3. Audit và pin prediction revision

```bash
HF_TOKEN=... uv run --frozen python src/benchmark/audit_prediction_coverage.py \
  --output-json benchmark_artifacts/official/prediction_coverage.json
```

Chỉ đi tiếp khi cả sáu split PASS. Ghi SHA 40 ký tự được in trong report thành
`<PREDICTION_SHA>` và dùng đúng SHA đó cho mọi hard/LLM run.

## 4. Chạy lại hard metrics từ đầu

Mỗi lệnh dưới đây thay toàn bộ split tương ứng trong config `hard`; pilot cũ
không được trộn vào full run.

```bash
HF_TOKEN=... uv run --frozen python src/benchmark/score_hard_metrics.py \
  --domain law --subset calibration --prediction-revision <PREDICTION_SHA> \
  --model-scope all --push-to-hub

HF_TOKEN=... uv run --frozen python src/benchmark/score_hard_metrics.py \
  --domain law --subset final --prediction-revision <PREDICTION_SHA> \
  --model-scope all --allow-final --push-to-hub

HF_TOKEN=... uv run --frozen python src/benchmark/score_hard_metrics.py \
  --domain medical --subset calibration --prediction-revision <PREDICTION_SHA> \
  --model-scope all --push-to-hub

HF_TOKEN=... uv run --frozen python src/benchmark/score_hard_metrics.py \
  --domain medical --subset final --prediction-revision <PREDICTION_SHA> \
  --model-scope all --allow-final --push-to-hub

HF_TOKEN=... uv run --frozen python src/benchmark/score_hard_metrics.py \
  --domain wiki --subset calibration --prediction-revision <PREDICTION_SHA> \
  --model-scope all --push-to-hub

HF_TOKEN=... uv run --frozen python src/benchmark/score_hard_metrics.py \
  --domain wiki --subset final --prediction-revision <PREDICTION_SHA> \
  --model-scope all --allow-final --push-to-hub
```

Sau lệnh cuối, lấy HEAD SHA của `strongpear/vi_raft_scores_v2` làm
`<SCORE_SHA>`, rồi sinh EDA. Ví dụ LAW calibration:

```bash
HF_TOKEN=... uv run --frozen python src/benchmark/eda_hard_metrics.py \
  --domain law --subset calibration --score-revision <SCORE_SHA> \
  --output-dir benchmark_artifacts/official/eda/hard/law_calibration
```

Đổi `--domain`, `--subset` và output directory để chạy năm split còn lại.

## 5. Chuẩn bị OpenAI Batch cho LLM judge

LLM judge chính thức chỉ chạy trên `final`; bỏ qua calibration để tiết kiệm chi
phí. Chạy full, exact mini snapshot, `model-scope all`. Mỗi final split có
27.200 requests và khoảng 650–700 MB canonical JSONL. File canonical chỉ giữ
local để audit/parse; upload 4–12 shard, mặc định khuyến nghị 4 shard. Builder
cân bằng theo UTF-8 bytes và kiểm tra giới hạn 200 MB/50.000 request trên
**từng file upload**, không áp giới hạn này lên canonical JSONL.

```bash
HF_TOKEN=... uv run --frozen python src/benchmark/prepare_llm_judge_batch.py \
  --mode full --domain law --subset final --allow-final \
  --prediction-revision <PREDICTION_SHA> --model-scope all \
  --judge-model gpt-4o-mini-2024-07-18 --num-shards 4 \
  --output-dir benchmark_artifacts/official/llm_judge/law_final
```

Lặp lệnh final trên cho `medical` và `wiki`, đổi domain/output directory.
Expected cho mỗi domain final: `1.600 context + 25.600 answer = 27.200`
requests. Nếu một shard vẫn vượt giới hạn tài khoản/queue, tạo lại run directory
mới với 6, 8, 10 hoặc 12 shard; request membership và semantic protocol không đổi.

Trong mỗi run directory:

- chỉ upload các file `openai_batch_requests_shard_*`;
- không upload `openai_batch_requests_all_canonical_do_not_upload.jsonl`;
- upload tuần tự theo quota;
- tải từng successful/error file về, giữ Batch ID thật trong filename, ví dụ
  `batch_xxx_output.jsonl` và `batch_xxx_errors.jsonl`.

## 6. Merge các Batch shard

Ví dụ LAW final; liệt kê đầy đủ mọi output file và error file nếu có:

```bash
uv run --frozen python src/benchmark/merge_llm_judge_batch_outputs.py \
  --run-dir benchmark_artifacts/official/llm_judge/law_final \
  --batch-output-jsonl benchmark_artifacts/official/llm_judge/law_final/downloads/batch_*_output.jsonl \
  --batch-error-jsonl benchmark_artifacts/official/llm_judge/law_final/downloads/batch_*_errors.jsonl \
  --output-dir benchmark_artifacts/official/llm_judge/law_final/merged_v1
```

Nếu không có error file, bỏ toàn bộ `--batch-error-jsonl ...`. Merger không phụ
thuộc thứ tự file; nó join bằng `custom_id`, kiểm tra membership và sắp lại theo
canonical `request_index`.

## 7. Parse, áp dụng failure penalty và push judge scores

### 7.1. Parse thử, chưa push

Thay `<MERGED_BATCH_ID>` bằng ID logic có trong log, dạng
`batch_merged...`:

```bash
uv run --frozen python src/benchmark/score_llm_metrics.py \
  --mode full \
  --run-dir benchmark_artifacts/official/llm_judge/law_final \
  --submitted-jsonl benchmark_artifacts/official/llm_judge/law_final/openai_batch_requests_all_canonical_do_not_upload.jsonl \
  --batch-output-jsonl benchmark_artifacts/official/llm_judge/law_final/merged_v1/<MERGED_BATCH_ID>_output.jsonl \
  --batch-error-jsonl benchmark_artifacts/official/llm_judge/law_final/merged_v1/<MERGED_BATCH_ID>_errors.jsonl \
  --batch-id <MERGED_BATCH_ID> \
  --output-dir benchmark_artifacts/official/llm_judge/law_final/parsed_v1
```

Nếu merged run không có error JSONL, bỏ `--batch-error-jsonl`. Kiểm tra:

```bash
sed -n '1,240p' benchmark_artifacts/official/llm_judge/law_final/parsed_v1/result_preview.md
python -m json.tool benchmark_artifacts/official/llm_judge/law_final/parsed_v1/ingest_report.json
```

### 7.2. Failure penalty, không gọi repair Batch

Không retry các response judge lỗi. Parser giữ nguyên raw output và metadata
lỗi, sau đó áp dụng policy khóa `zero_quality_max_risk_v1`:

- `correctness`, `completeness`, `answer_relevance`, `faithfulness` và
  `noise_resistance` = `0`;
- `domain_risk` = `5`, vì đây là metric đảo chiều, thấp hơn mới tốt hơn;
- `context_sufficiency_score` = `0` và label `uncertain`;
- failed row vẫn có `judge_status=failed`, `judge_error_code` và
  `failure_penalty_applied=true` để audit.

`repair_requests.jsonl` được giữ như artifact tương thích nhưng rỗng. Full run
được phép push khi mọi failed row đều đã nhận penalty; tuyệt đối không xóa row
khỏi merged JSONL hoặc score dataset.

### 7.3. Push official split

Chạy lại parser trực tiếp trên merged output, thêm `--push-to-hub`. Dùng output
directory mới nếu lần parse trước đã tạo `parsed_v1`:

```bash
HF_TOKEN=... uv run --frozen python src/benchmark/score_llm_metrics.py \
  --mode full \
  --run-dir benchmark_artifacts/official/llm_judge/law_final \
  --submitted-jsonl benchmark_artifacts/official/llm_judge/law_final/openai_batch_requests_all_canonical_do_not_upload.jsonl \
  --batch-output-jsonl benchmark_artifacts/official/llm_judge/law_final/merged_v1/<MERGED_BATCH_ID>_output.jsonl \
  --batch-id <MERGED_BATCH_ID> \
  --output-dir benchmark_artifacts/official/llm_judge/law_final/parsed_official \
  --push-to-hub
```

Mỗi successful push thay toàn bộ split tương ứng trong config `judge`.

## 8. Sinh EDA LLM chính thức

Official headline dùng `diagnostic`, vì trong parser v4 đây là effective score
đã bao gồm failure penalty. `strict` chỉ giữ để audit các response hợp lệ nguyên
bản và không được dùng làm headline score:

```bash
uv run --frozen python src/benchmark/eda_llm_metrics.py \
  --parsed-dir benchmark_artifacts/official/llm_judge/law_final/parsed_official \
  --score-policy diagnostic --formats png,pdf --dpi 300 \
  --output-dir benchmark_artifacts/official/eda/llm/law_final
```

EDA từ full eligible run không có watermark test và luôn công bố số row bị
penalty cùng failure policy trong manifest/README.

EDA v6 bổ sung sáu artifact ablation/headline, không gộp các metric thành một điểm tổng
hợp tự đặt:

| Artifact | Câu hỏi thực nghiệm |
|---|---|
| `06_cot_vs_answer_only_paired_delta` | S6 CoT+A hơn/kém S7 Answer-only bao nhiêu trên đúng cùng benchmark IDs; CI 95% từ paired bootstrap |
| `07_train_document_count_paired_delta` | Train 5 documents so với 3 documents tại cùng P100/P80; main comparison dùng last full epoch |
| `08_test_document_topk_robustness_raft_style` | B0/S2/S6/S7 thay đổi thế nào từ R3 sang R5; cách trình bày tương ứng RAFT Figure 6 |
| `09_p_sweep_by_context_sufficiency` | P40/P60/P80/P100 có tác động khác nhau khi context được judge là insufficient, partial hay sufficient hay không |
| `10_finetuning_gain_vs_base_paired_delta` | Từng cấu hình chính cải thiện bao nhiêu so với B0 trên đúng cùng benchmark IDs |
| `11_r5_vs_r3_paired_delta` | Tăng context lúc infer từ R3 lên R5 tốt hơn hay kém hơn trên đúng cùng model/câu hỏi |

Bốn bảng `paired_ablation_summary.csv`, `context_stratified_p_sweep.csv`,
`finetuning_vs_base_summary.csv` và `r5_vs_r3_summary.csv` là nguồn số liệu để viết report. Paired delta
đã căn chiều nên số dương luôn ủng hộ biến thể ghi bên trái, kể cả
`domain_risk` (metric gốc thấp hơn tốt hơn). Nhóm context nhỏ phải đọc cùng
`n` và CI; không kết luận chỉ từ một điểm mean.

Thiết kế này bám ba phân tích của paper RAFT: CoT ablation (Table 2), P-sweep
(Figure 5), và robustness theo số test documents (Figure 6). Tuy nhiên benchmark
hiện chỉ có R3/R5, vì vậy Figure 08 là kiểm tra hai mốc Top-k chứ không được mô
tả như sweep R1–R10 đầy đủ của paper.

Năm figure-level case được khóa để viết chương kết quả nằm tại
`docs/README_5_HINH_BENCHMARK_CHO_REPORT.md`.

## 9. Checklist đóng mỗi split

- exact prediction SHA được pin;
- đủ 16 model × R3/R5 × benchmark IDs;
- hard split đã replace và post-push audit PASS;
- judge đúng `gpt-4o-mini-2024-07-18`;
- `penalized_failure_rows = failed_judge_rows`;
- `failure_score_policy = zero_quality_max_risk_v1`;
- judge split đã replace và post-push audit PASS;
- EDA diagnostic/effective có manifest, PNG/PDF và source revision;
- LLM judge official chỉ chạy final; calibration LLM được bỏ qua;
- final không dùng để sửa prompt/rubric/parser sau khi mở.

## 10. MEDICAL final đã hoàn tất — 04/10/2026

Đã xử lý đủ 12 output tải về trong `medical_final/downloads`, không gửi thêm
OpenAI request và không sửa prompt/rubric/parser/policy. Các lệnh dưới đây
là **nhật ký lệnh đã chạy**, không cần chạy lại vào output directory hiện có.
Các đường dẫn tương đối từ repo `thesis-working/`; `HF_TOKEN` lấy từ env.

```bash
uv run --frozen python src/benchmark/merge_llm_judge_batch_outputs.py \
  --run-dir benchmark_artifacts/official/llm_judge/medical_final \
  --batch-output-jsonl benchmark_artifacts/official/llm_judge/medical_final/downloads/batch_*_output.jsonl \
  --output-dir benchmark_artifacts/official/llm_judge/medical_final/merged_v1

uv run --frozen python src/benchmark/score_llm_metrics.py \
  --mode full \
  --run-dir benchmark_artifacts/official/llm_judge/medical_final \
  --submitted-jsonl benchmark_artifacts/official/llm_judge/medical_final/openai_batch_requests_all_canonical_do_not_upload.jsonl \
  --batch-output-jsonl benchmark_artifacts/official/llm_judge/medical_final/merged_v1/batch_mergedac468d55bf395db76e841ff9_output.jsonl \
  --batch-id batch_mergedac468d55bf395db76e841ff9 \
  --output-dir benchmark_artifacts/official/llm_judge/medical_final/parsed_official_v1 \
  --push-to-hub

uv run --frozen python src/benchmark/eda_llm_metrics.py \
  --parsed-dir benchmark_artifacts/official/llm_judge/medical_final/parsed_official_v1 \
  --score-policy diagnostic --bootstrap-replicates 2000 \
  --formats png,pdf --dpi 300 \
  --output-dir benchmark_artifacts/official/eda/llm/medical_final_v6
```

Kết quả/coverage:

- Merge PASS: 27.200 unique `custom_id`, đủ 12 shards; không trùng/thiếu
  request, canonical order và source batch IDs được giữ trong provenance.
- Parser `PASS_WITH_FAILURE_PENALTY`: 25.600 answer + 1.600 context rows.
  294 validation failures = 288 answer + 6 context; tất cả được giữ/penalize.
  Không có HTTP error rows. Codes: 276 schema, 16 unknown document ID,
  2 finish_reason length. `repair_requests.jsonl` rỗng theo policy hiện hành.
- Post-push audit PASS:
  `strongpear/vi_raft_scores_v2@3986b986cc2414472e6dfa0393107a567991a4b8`,
  config `judge`, split `medical_final`. LAW/WIKI judge Parquets tại revision
  mới có SHA-256 giống revision đã dùng trước đây, không bị replace.
- EDA v6 PASS: **11 plots × PNG/PDF**, bảy CSVs và manifest/README
  (31 artifact files). Raw plots có inventory warehouse, không tự coi là
  report-selected plots.
- Report inventory audit: 9 readers × 2 views × 800 final IDs = 14.400
  answer rows; 187 failed answers (R3 105/R5 82), 1.600 context rows với
  6 failures. Selected failures không phải tổng 294 của warehouse.
  Audit JSON: `medical_final/parsed_official_v1/report_inventory_audit.json`.
- MEDICAL sufficient R3/R5: 676/704; insufficient 35/28; partial 86/65;
  uncertain 3/3. Sufficient dù exact G missing: 136/121, kiểm tra bằng join.
- Cả ba domain đã có final hard + semantic results. Nhận xét cập nhật theo
  năm figure families ở `docs/README_5_HINH_BENCHMARK_CHO_REPORT.md`.

Thực thi dùng interpreter `.venv/bin/python` của lockfile hiện có; các lệnh
`uv run --frozen python` ở trên gọi cùng environment. Không có GPU inference
hoặc API chấm bổ sung trong bước xử lý này.
