# Lệnh chạy hard metrics benchmark RAFT

**Phạm vi hiện tại:** LAW calibration, view `V1-G`  
**Script:** `src/benchmark/score_hard_metrics.py`  
**Hard metric protocol:** `vi_hard_metrics_v1`  
**Output dự kiến:** `strongpear/vi_raft_scores_v1`, config `hard`, split
`law_calibration`

## 1. Phase này làm gì và không làm gì?

Script join prediction với golden reference bằng `benchmark_id`, sau đó tạo
đúng một hard-score row cho mỗi `prediction_id`.

Phase này:

- chạy hoàn toàn local, không gọi LLM/API và không phát sinh API cost;
- không đánh giá bằng model judge;
- không copy question, context, reference answer hoặc candidate answer sang
  score warehouse;
- chỉ lưu hash của reference/candidate để audit;
- không mở/chấm final set nếu thiếu cờ bảo vệ `--allow-final`.

BERTScore chưa chạy trong protocol v1 vì chưa chọn và pin semantic encoder.
Field `bertscore_f1=null`, `bertscore_status=not_run_not_configured` giúp phân
biệt “chưa chạy” với điểm 0. Không thay BERTScore bằng cosine BGE-M3 vì BGE-M3
đã được dùng trong retrieval/distractor pipeline.

## 2. Metric được tạo

Tất cả soft score dưới đây nằm trong `[0,1]`:

| Metric | Ý nghĩa |
|---|---|
| `raw_exact_match` | Candidate giống reference từng ký tự sau trim |
| `normalized_exact_match` | Giống sau NFC, lowercase/casefold, bỏ khác biệt punctuation/space nhưng giữ dấu tiếng Việt và phủ định |
| `token_precision/recall/f1` | Multiset token overlap; metric lexical chính phụ trợ |
| `rouge_l_*` | Precision/recall/F1 dựa trên longest common token subsequence |
| `chrfpp_score` | chrF2++ của SacreBLEU: char-order 6, word-order 2, beta 2; chia 100 về `[0,1]` |
| `yes_no_correct` | Accuracy khi reference bắt đầu rõ bằng có/không/đúng/sai |
| `numeric_*` | Precision/recall/F1 và exact set/multiset số khi reference có số |
| `legal_citation_*` | Precision/recall/F1 và exact citation khi reference chứa điều/khoản/điểm hoặc mã văn bản |
| `strict_format_compliance` | CoT+A có reasoning và marker answer; Answer-only theo đúng contract |
| `generation_truncated` | vLLM kết thúc vì `finish_reason=length` |

Metric không áp dụng có giá trị `null` cùng cờ `*_applicable=false`, không phải
0. Ví dụ reference không có số thì `numeric_f1=null`.

Các metric lexical không hiểu đầy đủ ngữ nghĩa. Một đáp án đúng nhưng diễn đạt
khác có thể có EM/ROUGE thấp; vì vậy chúng là evidence phụ trợ, không thay thế
LLM judge/human evaluation.

## 3. Input revision đã full dry-run

```text
gold:
  strongpear/vi_raft_golden_benchmark_v1
  revision=8037679f6333fd7478e6ede0de95eb235b2634b1
  split=law_calibration

predictions:
  strongpear/vi_raft_predictions_v1
  revision=fe68cec08ce048a9f40381182c2a5b9c4f265b28
  split=law_calibration
```

Full local audit đã PASS với 2.000 score rows = 10 model key × 200 benchmark
IDs. Đây là calibration artifact, chưa phải headline result của luận văn.

## 4. Lệnh chạy

Yêu cầu `HF_TOKEN` đã có trong environment. Không ghi key vào command history
hoặc source code.

### 4.1. Smoke 5 benchmark IDs

Lệnh này chấm 5 câu cho toàn bộ 10 model key, tổng cộng 50 rows, rồi chỉ in
summary; không ghi local/Hub:

```bash
python src/benchmark/score_hard_metrics.py \
  --domain law \
  --subset calibration \
  --prediction-revision fe68cec08ce048a9f40381182c2a5b9c4f265b28 \
  --limit-benchmark-ids 5
```

### 4.2. Full dry-run và lưu parquet local

```bash
python src/benchmark/score_hard_metrics.py \
  --domain law \
  --subset calibration \
  --prediction-revision fe68cec08ce048a9f40381182c2a5b9c4f265b28 \
  --output-file benchmark_artifacts/hard_metrics/law_calibration_hard_v1.parquet
```

### 4.3. Tạo/cập nhật private score warehouse

Chỉ chạy sau khi smoke/full dry-run PASS:

```bash
python src/benchmark/score_hard_metrics.py \
  --domain law \
  --subset calibration \
  --prediction-revision fe68cec08ce048a9f40381182c2a5b9c4f265b28 \
  --push-to-hub
```

Output:

```text
dataset = strongpear/vi_raft_scores_v1
config  = hard
split   = law_calibration
rows    = 2.000
```

Script push data, upload run manifest, resolve exact output revision, reload
đúng revision đó và audit schema/membership/checksum. Hãy lưu SHA được in ở
dòng `Post-push exact-revision audit`.

Nếu prediction warehouse có thêm model sau revision trên, chạy lại bằng exact
HEAD mới. Script recompute toàn bộ split từ snapshot mới để giữ paired
membership; số row cũ vẫn có mặt vì prediction warehouse là tập mở rộng.

Không dùng `--limit-benchmark-ids` hoặc `--allow-incomplete-models` cùng
`--push-to-hub`; script chủ động từ chối hai trường hợp này.

## 5. Ý nghĩa output

Mỗi row cho biết **một prediction cụ thể** giống reference đến mức nào theo
từng metric và có lỗi pipeline/format/số/citation hay không. Row giữ
`model_key`, scenario, checkpoint role và exact model revision để group, nhưng
không giữ nội dung gold hoặc output text.

Ví dụ join để phân tích:

```python
from datasets import load_dataset

hard = load_dataset(
    "strongpear/vi_raft_scores_v1",
    "hard",
    split="law_calibration",
    revision="<EXACT_SCORE_SHA>",
).to_pandas()

summary = hard.groupby("model_key")[[
    "normalized_exact_match",
    "token_f1",
    "rouge_l_f1",
    "chrfpp_score",
    "strict_format_compliance",
    "generation_truncated",
]].mean()
```

Không chọn model thắng chỉ từ calibration hoặc lexical score. Calibration dùng
để kiểm tra protocol, phân phối metric và chuẩn bị rubric/LLM judge. Final 800
rows/domain vẫn sealed cho đến khi protocol được freeze.
