# Lệnh chạy benchmark Lớp A — retrieval thật R3/R5

**Cập nhật:** 28/09/2026
**Builder:** `src/benchmark/build_rag_benchmark.py`
**Inference:** `src/benchmark/infer_rag.py`

> Full-model production run hiện dùng
> `src/benchmark/run_full_inference.py` và registry 48 exact revisions. Lệnh
> chạy bù đủ sáu split nằm trong
> [`README_BENCHMARK_FULL_MODELS.md`](README_BENCHMARK_FULL_MODELS.md). Các
> lệnh một model bên dưới chỉ giữ làm tài liệu debug.

Protocol Q+G `V1-G` cũ đã đóng băng. Không dùng
`src/benchmark/inference_runtime.py` như entry point; module đó chỉ giữ các
utility đã kiểm thử cho model/LoRA/vLLM/parser.

## 1. Artifact và revision policy

| Vai trò | Dataset |
|---|---|
| Reference, không phải model input | `strongpear/vi_raft_golden_benchmark_v1@8037679f6333fd7478e6ede0de95eb235b2634b1` |
| Frozen Top-10 retrieval | `strongpear/vi_raft_rag_benchmark_v2@e4455cc49dd63eee4bcee335805ef6c9affca80b` |
| Prediction warehouse mới | `strongpear/vi_raft_predictions_v2` |

R3 là ba document đầu và R5 là năm document đầu của **cùng** Top-10 ranking.
Không chèn G vào kết quả retrieve. Mỗi model/checkpoint phải chạy cả R3 và R5
trên cùng exact revision đã pin ở bảng trên.

## 2. Build benchmark Lớp A

Preflight nguồn, không embedding:

```bash
HF_TOKEN=... uv run --frozen python src/benchmark/build_rag_benchmark.py \
  --validate-only
```

Full build ba domain, cache embeddings, lưu local và push private:

```bash
HF_TOKEN=... CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/benchmark/build_rag_benchmark.py \
  --device cuda \
  --output-dir benchmark_artifacts/rag_benchmark_v2 \
  --push-to-hub
```

Builder dùng exact `BAAI/bge-m3@5617a9f61b028005a4858fdac845db406aefb181`,
normalized embeddings và FAISS `IndexFlatIP`. Output không chứa G, CoT hoặc
answer. Full build đã hoàn tất và được pin tại revision
`e4455cc49dd63eee4bcee335805ef6c9affca80b`.

Audit local ↔ Hub ↔ golden reference đã PASS toàn bộ 3.000 row:

| Domain/split | Rows | Hit@3 | Hit@5 | Hit@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| LAW calibration | 200 | 0.7550 | 0.8100 | 0.8400 | 0.7179 | 0.7477 |
| LAW final | 800 | 0.7688 | 0.8075 | 0.8675 | 0.7083 | 0.7468 |
| MEDICAL calibration | 200 | 0.7700 | 0.8000 | 0.8950 | 0.6674 | 0.7223 |
| MEDICAL final | 800 | 0.7175 | 0.7725 | 0.8275 | 0.6581 | 0.6991 |
| WIKI calibration | 200 | 0.9050 | 0.9500 | 0.9700 | 0.8590 | 0.8864 |
| WIKI final | 800 | 0.9175 | 0.9425 | 0.9550 | 0.8535 | 0.8788 |

`final` đã được materialize để cố định membership/retrieval, nhưng inference
script vẫn khóa split này bằng cờ `--allow-final`. Không dùng final để sửa
prompt, parser, metric hoặc rubric.

Không xóa `data_cache/benchmark_rag_v2` giữa các lần chạy cùng contract. Corpus
embeddings được cache riêng theo domain và hash provenance.

## 3. CPU preflight một model

```bash
HF_TOKEN=... uv run --frozen python src/benchmark/infer_rag.py \
  --domain law --subset calibration --evaluation-view R3 \
  --rag-benchmark-revision e4455cc49dd63eee4bcee335805ef6c9affca80b \
  --model-id strongpear/Llama3.1-8B-RAFT_PMIX_P80_3DOCS_CoT_A-LAW-Instruct-r64-last-full-epoch \
  --model-revision <MODEL_SHA> \
  --validate-only
```

Preflight không load vLLM/model weights. Nó kiểm tra model đúng domain,
scenario/checkpoint, LoRA r64, Top-10 schema, membership, prompt token budget,
left padding, no truncation và không lộ reference. Nếu bỏ `--model-revision`,
script resolve HEAD thành exact SHA; sau đó nên pin SHA này cho mọi lần resume.

## 4. GPU inference và resume

Chạy R3:

```bash
HF_TOKEN=... CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/benchmark/infer_rag.py \
  --domain law --subset calibration --evaluation-view R3 \
  --rag-benchmark-revision e4455cc49dd63eee4bcee335805ef6c9affca80b \
  --model-id <MODEL_ID> --model-revision <MODEL_SHA> \
  --push-to-hub
```

Chạy R5 bằng đúng model/revisions:

```bash
HF_TOKEN=... CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/benchmark/infer_rag.py \
  --domain law --subset calibration --evaluation-view R5 \
  --rag-benchmark-revision e4455cc49dd63eee4bcee335805ef6c9affca80b \
  --model-id <MODEL_ID> --model-revision <MODEL_SHA> \
  --push-to-hub
```

Smoke 10 row có thể thêm `--limit 10`; lượt full sau tự bỏ qua unique key đã
hoàn tất. Không chạy hai writer cùng ghi một warehouse split.

Chạy pretrained B0 bằng:

```text
model-id       = meta-llama/Llama-3.1-8B
model-revision = d04e592bb4f6aa9cfee91e2e20afa771667e1d4b
```

## 5. Cấu hình inference và output

- vLLM BF16; adapter dùng `LoRARequest`, B0 dùng `enable_lora=false`.
- Greedy: temperature 0, top-p 1, max tokens 1.024, seed 20260905.
- Mặc định max model length 8.192, max sequences 8.
- Inference tokenizer dùng left padding, EOS làm pad token.
- Không truncate document. Nếu R5 vượt budget, tăng `--max-model-len`.
- Có thể chỉnh VRAM/concurrency; không đổi max tokens/seed khi push protocol v2.

Warehouse long-format không copy question, prompt hoặc retrieved contexts. Nó
lưu input-view hash, retrieval/corpus revisions, `has_exact_gold`, exact gold
rank trong Top-10, parse status và raw/parsed output. Một model đủ LAW
calibration đóng góp 400 rows: 200 R3 + 200 R5.

Final chỉ mở sau khi protocol calibration freeze và cần `--subset final
--allow-final`.
