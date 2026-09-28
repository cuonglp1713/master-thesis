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

Chạy full, exact mini snapshot, `model-scope all`. Calibration ví dụ chia 16
shard; final chia 64 shard để dễ chạy tuần tự theo quota. Có thể tăng số shard
mà không đổi semantic protocol.

```bash
HF_TOKEN=... uv run --frozen python src/benchmark/prepare_llm_judge_batch.py \
  --mode full --domain law --subset calibration \
  --prediction-revision <PREDICTION_SHA> --model-scope all \
  --judge-model gpt-4o-mini-2024-07-18 --num-shards 16 \
  --output-dir benchmark_artifacts/official/llm_judge/law_calibration

HF_TOKEN=... uv run --frozen python src/benchmark/prepare_llm_judge_batch.py \
  --mode full --domain law --subset final --allow-final \
  --prediction-revision <PREDICTION_SHA> --model-scope all \
  --judge-model gpt-4o-mini-2024-07-18 --num-shards 64 \
  --output-dir benchmark_artifacts/official/llm_judge/law_final
```

Lặp hai lệnh trên cho `medical` và `wiki`, đổi domain/output directory.

Expected request counts cho mỗi domain:

- calibration: `400 context + 6.400 answer = 6.800`;
- final: `1.600 context + 25.600 answer = 27.200`.

Trong mỗi run directory:

- chỉ upload các file `openai_batch_requests_shard_*`;
- không upload `openai_batch_requests_all_canonical_do_not_upload.jsonl`;
- upload tuần tự theo quota;
- tải từng successful/error file về, giữ Batch ID thật trong filename, ví dụ
  `batch_xxx_output.jsonl` và `batch_xxx_errors.jsonl`.

## 6. Merge các Batch shard

Ví dụ LAW calibration; liệt kê đầy đủ mọi output file và error file nếu có:

```bash
uv run --frozen python src/benchmark/merge_llm_judge_batch_outputs.py \
  --run-dir benchmark_artifacts/official/llm_judge/law_calibration \
  --batch-output-jsonl benchmark_artifacts/official/llm_judge/law_calibration/downloads/batch_*_output.jsonl \
  --batch-error-jsonl benchmark_artifacts/official/llm_judge/law_calibration/downloads/batch_*_errors.jsonl \
  --output-dir benchmark_artifacts/official/llm_judge/law_calibration/merged_v1
```

Nếu không có error file, bỏ toàn bộ `--batch-error-jsonl ...`. Merger không phụ
thuộc thứ tự file; nó join bằng `custom_id`, kiểm tra membership và sắp lại theo
canonical `request_index`.

## 7. Parse, repair và push judge scores

### 7.1. Parse thử, chưa push

Thay `<MERGED_BATCH_ID>` bằng ID logic có trong log, dạng
`batch_merged...`:

```bash
uv run --frozen python src/benchmark/score_llm_metrics.py \
  --mode full \
  --run-dir benchmark_artifacts/official/llm_judge/law_calibration \
  --submitted-jsonl benchmark_artifacts/official/llm_judge/law_calibration/openai_batch_requests_all_canonical_do_not_upload.jsonl \
  --batch-output-jsonl benchmark_artifacts/official/llm_judge/law_calibration/merged_v1/<MERGED_BATCH_ID>_output.jsonl \
  --batch-error-jsonl benchmark_artifacts/official/llm_judge/law_calibration/merged_v1/<MERGED_BATCH_ID>_errors.jsonl \
  --batch-id <MERGED_BATCH_ID> \
  --output-dir benchmark_artifacts/official/llm_judge/law_calibration/parsed_v1
```

Nếu merged run không có error JSONL, bỏ `--batch-error-jsonl`. Kiểm tra:

```bash
sed -n '1,240p' benchmark_artifacts/official/llm_judge/law_calibration/parsed_v1/result_preview.md
python -m json.tool benchmark_artifacts/official/llm_judge/law_calibration/parsed_v1/ingest_report.json
```

### 7.2. Repair nếu có failure

Nếu `failed_judge_rows > 0`, upload
`parsed_v1/repair_requests.jsonl` thành Batch mới. Sau khi tải repair output,
chạy merger lại bằng:

- các successful output gốc;
- repair output mới;
- không đưa error file cũ vào lần merge cuối.

Merger hỗ trợ một repair Batch chứa IDs thuộc nhiều shard gốc. Parse lại vào
folder mới cho tới khi `failed_judge_rows = 0` và
`eligible_for_official_benchmark = true`.

### 7.3. Push official split

Chạy lại parser trên merged output sạch, thêm `--push-to-hub`:

```bash
HF_TOKEN=... uv run --frozen python src/benchmark/score_llm_metrics.py \
  --mode full \
  --run-dir benchmark_artifacts/official/llm_judge/law_calibration \
  --submitted-jsonl benchmark_artifacts/official/llm_judge/law_calibration/openai_batch_requests_all_canonical_do_not_upload.jsonl \
  --batch-output-jsonl benchmark_artifacts/official/llm_judge/law_calibration/merged_clean/<MERGED_BATCH_ID>_output.jsonl \
  --batch-id <MERGED_BATCH_ID> \
  --output-dir benchmark_artifacts/official/llm_judge/law_calibration/parsed_official \
  --push-to-hub
```

Mỗi successful push thay toàn bộ split tương ứng trong config `judge`.

## 8. Sinh EDA LLM chính thức

Chỉ dùng strict policy cho figure luận văn:

```bash
uv run --frozen python src/benchmark/eda_llm_metrics.py \
  --parsed-dir benchmark_artifacts/official/llm_judge/law_calibration/parsed_official \
  --score-policy strict --formats png,pdf --dpi 300 \
  --output-dir benchmark_artifacts/official/eda/llm/law_calibration
```

EDA từ full eligible run không có watermark test. `diagnostic` chỉ chạy thêm
khi cần điều tra parser/coverage, không dùng làm headline score.

## 9. Checklist đóng mỗi split

- exact prediction SHA được pin;
- đủ 16 model × R3/R5 × benchmark IDs;
- hard split đã replace và post-push audit PASS;
- judge đúng `gpt-4o-mini-2024-07-18`;
- `failed_judge_rows = 0`;
- judge split đã replace và post-push audit PASS;
- EDA strict có manifest, PNG/PDF và source revision;
- calibration không được dùng như final headline result;
- final không dùng để sửa prompt/rubric/parser sau khi mở.
