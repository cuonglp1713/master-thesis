# Lệnh chạy hard metrics — Lớp A R3/R5

**Script:** `src/benchmark/score_hard_metrics.py`
**Input:** `strongpear/vi_raft_predictions_v2`
**Output:** `strongpear/vi_raft_scores_v2`, config `hard`
**Protocol:** `vi_hard_metrics_rag_v2`

Script join reference từ `vi_raft_golden_benchmark_v1` bằng `benchmark_id`.
Nó không gọi LLM judge và không copy question/context/reference/candidate text
sang score warehouse.

Ngoài EM, Token F1, ROUGE-L, chrF2++, yes/no, numeric và legal citation, mỗi
score v2 giữ evaluation view, document count, `has_exact_gold`, exact gold rank
trong Top-10, context sufficiency status và exact retrieval provenance.

## 1. Smoke/dry-run

Smoke R3 trên năm benchmark IDs:

```bash
HF_TOKEN=... uv run --frozen python src/benchmark/score_hard_metrics.py \
  --domain law --subset calibration \
  --evaluation-views R3 \
  --prediction-revision <PREDICTION_V2_SHA> \
  --limit-benchmark-ids 5
```

Full dry-run cả R3/R5:

```bash
HF_TOKEN=... uv run --frozen python src/benchmark/score_hard_metrics.py \
  --domain law --subset calibration \
  --evaluation-views R3 R5 \
  --prediction-revision <PREDICTION_V2_SHA> \
  --output-file benchmark_artifacts/hard_metrics/law_calibration_rag_hard_v2.parquet
```

## 2. Push official hard scores

Official push bắt buộc đủ cả R3 và R5, đủ 200 paired IDs/model/view:

```bash
HF_TOKEN=... uv run --frozen python src/benchmark/score_hard_metrics.py \
  --domain law --subset calibration \
  --evaluation-views R3 R5 \
  --prediction-revision <PREDICTION_V2_SHA> \
  --push-to-hub
```

Không dùng `--allow-incomplete-models` hoặc `--limit-benchmark-ids` khi push.
Sau push, giữ exact score SHA in ở dòng post-push audit.

## 3. Cách đọc output

Không aggregate R3 và R5 thành một điểm. Group tối thiểu theo:

```python
summary = hard.groupby(["model_key", "evaluation_view"])[[
    "normalized_exact_match", "token_f1", "rouge_l_f1", "chrfpp_score"
]].mean()
```

Tiếp tục phân tầng theo `has_exact_gold`. `context_sufficiency_status=unknown`
không có nghĩa context chắc chắn thiếu đáp án. Hard metrics là evidence lexical,
không dùng một mình để chọn model thắng.
