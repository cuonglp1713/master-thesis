# Lệnh chạy LAW calibration inference bằng vLLM

Cập nhật: 06/09/2026.

Phase hiện tại chạy `law_calibration` trên controlled view `V1-G`, tức
`question + golden_context`. Đây là calibration pilot, chưa phải benchmark
final hoặc end-to-end retrieval.

## 1. Hai dataset có vai trò khác nhau

- Golden bất biến: `strongpear/vi_raft_golden_benchmark_v1`
- Golden exact revision: `8037679f6333fd7478e6ede0de95eb235b2634b1`
- Prediction warehouse cập nhật dần: `strongpear/vi_raft_predictions_v1`
- Split đang ghi: `law_calibration`
- Script: `src/benchmark/infer_law_calibration.py`

Warehouse dùng **long format**. Mỗi cặp model/checkpoint chạy trên một câu hỏi
sinh thêm một row, không sinh thêm một cột:

| benchmark_id | model_key | model_revision | parsed_answer |
|---|---|---|---|
| law-001 | s2_p80d3:last | SHA-A | ... |
| law-002 | s2_p80d3:last | SHA-A | ... |
| law-001 | s2_p80d3:best | SHA-B | ... |

Vì vậy một model chạy đủ calibration đóng góp 200 row. Model thứ hai làm tổng
số row tăng lên 400. `benchmark_id` dùng để join về golden dataset; warehouse
không copy question, golden context, reference CoT hoặc reference answer.

Unique key của warehouse là:

```text
benchmark_id + model_id + model_revision + evaluation_view + protocol_version
```

## 2. Model revision lấy ở đâu?

`--model-revision` là exact 40-character commit SHA của model/adaptor trên
Hugging Face, không phải branch `main`. Có hai cách:

1. Bỏ tham số này: script resolve HEAD thành exact SHA trước inference và in
   SHA đó trong log. Đây là cách tiện nhất.
2. Pin SHA đã ghi trong log training hoặc lấy từ trang commit của model rồi
   truyền `--model-revision <SHA>` để tái lập tuyệt đối.

Nếu đã bắt đầu thu prediction chính thức, nên ghi lại SHA mà preflight in ra và
dùng lại đúng SHA đó cho các lần resume.

### Base model B0 đã khóa

Ngoài L0 và S1–S7, script nhận trực tiếp pretrained base dùng để tạo các LoRA:

```text
model_id       = meta-llama/Llama-3.1-8B
model_revision = d04e592bb4f6aa9cfee91e2e20afa771667e1d4b
model_key      = b0_base:base
```

B0 dùng cùng prompt `Q + G`, cùng decoding và cùng 200 benchmark IDs nhưng
khởi tạo vLLM với `enable_lora=False`; không download adapter và không tạo
`LoRARequest`.

## 3. CPU preflight trước GPU

```bash
python src/benchmark/infer_law_calibration.py \
  --model-id strongpear/Llama3.1-8B-RAFT_PMIX_P80_3DOCS_CoT_A-LAW-Instruct-r64-last-full-epoch \
  --model-revision 800e6308ce4a24a78b35ab6114d6ab8937c3eb91 \
  --validate-only
```

Preflight không import vLLM và không load model weights. Nó kiểm tra exact Hub
revisions, adapter LoRA r64, domain/scenario/checkpoint, golden membership,
warehouse hiện tại, row nào đã hoàn tất, prompt token budget và
`padding_side=left`.

## 4. GPU smoke 10 row và upsert trực tiếp

```bash
CUDA_VISIBLE_DEVICES=0 python src/benchmark/infer_law_calibration.py \
  --model-id strongpear/Llama3.1-8B-RAFT_PMIX_P80_3DOCS_CoT_A-LAW-Instruct-r64-last-full-epoch \
  --model-revision 800e6308ce4a24a78b35ab6114d6ab8937c3eb91 \
  --limit 10 \
  --push-to-hub
```

Flow mới không lưu prediction local. Mười row được validate rồi upsert thẳng
vào private warehouse. Khi chạy lại lệnh full bên dưới, script load warehouse,
bỏ qua 10 row đã hoàn tất và chỉ infer 190 row còn lại.

## 5. Chạy đủ calibration hoặc resume

Chạy pretrained base B0:

```bash
CUDA_VISIBLE_DEVICES=0 python src/benchmark/infer_law_calibration.py \
  --model-id meta-llama/Llama-3.1-8B \
  --model-revision d04e592bb4f6aa9cfee91e2e20afa771667e1d4b \
  --push-to-hub
```

Chạy một LoRA adapter:

```bash
CUDA_VISIBLE_DEVICES=0 python src/benchmark/infer_law_calibration.py \
  --model-id strongpear/Llama3.1-8B-RAFT_PMIX_P80_3DOCS_CoT_A-LAW-Instruct-r64-last-full-epoch \
  --model-revision 800e6308ce4a24a78b35ab6114d6ab8937c3eb91 \
  --push-to-hub
```

Ví dụ checkpoint best của cùng scenario:

```bash
CUDA_VISIBLE_DEVICES=0 python src/benchmark/infer_law_calibration.py \
  --model-id strongpear/Llama3.1-8B-RAFT_PMIX_P80_3DOCS_CoT_A-LAW-Instruct-r64-best-eval-loss \
  --model-revision 00920ad2c282e5e4f793fa00df43f914fc795652 \
  --push-to-hub
```

Mỗi lần chạy, script thực hiện:

1. load exact golden split và HEAD hiện tại của warehouse;
2. bỏ qua unique key đã hoàn tất;
3. infer các row còn thiếu;
4. re-load HEAD mới nhất sau inference rồi merge/upsert;
5. identical row là no-op, cùng key nhưng payload khác sẽ fail;
6. push lại riêng split `law_calibration`, upload run manifest;
7. resolve exact warehouse SHA, reload đúng SHA đó và audit toàn bộ split.

Không chạy hai process cùng ghi warehouse song song. Script có kiểm tra/rebase
HEAD tối đa ba lần, nhưng flow vận hành chuẩn vẫn là single writer tuần tự.

## 6. Cấu hình inference đã khóa

- vLLM offline `LLM.generate` + `LoRARequest`.
- Base BF16:
  `meta-llama/Llama-3.1-8B@d04e592bb4f6aa9cfee91e2e20afa771667e1d4b`.
- B0 base: `enable_lora=False`. Các adapter: `enable_lora=True`,
  `max_lora_rank=64`.
- Greedy: `temperature=0`, `top_p=1`, `max_tokens=1024`, seed `20260905`.
- `max_model_len=8192`, `max_num_seqs=8`, tensor parallel 1.
- `gpu_memory_utilization=0.9`; có thể chỉnh tham số memory/concurrency theo
  server vì chúng không đổi nội dung decoding.
- Không truncate context. Row vượt token budget sẽ fail.
- Training dùng right padding; inference tokenizer audit dùng left padding,
  EOS làm pad token. vLLM tự continuous batching và không nhận tensor pad sẵn.

Để tránh trộn hai protocol trong cùng unique key, script không cho override
`max_tokens` hoặc `seed` khi push. Nếu cần đổi decoding thì tạo protocol version
mới. Các tham số engine như `gpu-memory-utilization`, `max-num-seqs` có thể đổi.

## 7. Load và join kết quả

Sau mỗi lần push, copy exact warehouse SHA được in ở dòng
`Post-push exact-revision warehouse audit`.

```python
from datasets import load_dataset

gold = load_dataset(
    "strongpear/vi_raft_golden_benchmark_v1",
    revision="8037679f6333fd7478e6ede0de95eb235b2634b1",
    split="law_calibration",
).to_pandas()

pred = load_dataset(
    "strongpear/vi_raft_predictions_v1",
    revision="<PIN_SHA_SAU_LAN_CAP_NHAT>",
    split="law_calibration",
).to_pandas()

one_model = pred[
    (pred["model_key"] == "s2_p80d3:last")
    & (pred["model_revision"] == "800e6308ce4a24a78b35ab6114d6ab8937c3eb91")
]
joined = gold.merge(one_model, on="benchmark_id", validate="one_to_one")
assert len(joined) == 200
```

S7 Answer-only vẫn ghi cùng schema; `parsed_reasoning=None`. Schema đã được
khóa tường minh nên có thể concat với các scenario CoT+A mà không lỗi Arrow.

## 8. Backfill manifest L0 đời cũ

Run L0 đầu tiên được tạo trước khi manifest có trường `uses_lora`. Prediction
rows không sai và không cần inference lại; chỉ cần vá đúng JSON manifest của
`l0_qg:legacy` để metadata đồng nhất với B0 và các run mới.

Dry-run mặc định:

```bash
python src/benchmark/backfill_l0_legacy_manifest.py \
  --revision b0ec893979cb8ed979fee6a97b05332ba526d28a
```

Nếu preflight báo `changed=True`, áp dụng bản vá:

```bash
python src/benchmark/backfill_l0_legacy_manifest.py \
  --revision b0ec893979cb8ed979fee6a97b05332ba526d28a \
  --push-to-hub
```

Script yêu cầu `HF_TOKEN`, kiểm tra đúng 200 row L0 cùng một run/model
revision, `r=64`, `alpha=256` và HEAD không đổi trước khi upload. Nó chỉ thay
manifest bằng cách thêm `"uses_lora": true`; file parquet prediction không bị
ghi lại.
