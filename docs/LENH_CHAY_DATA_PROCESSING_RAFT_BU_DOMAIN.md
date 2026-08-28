# Lệnh chạy data processing RAFT cho các domain còn thiếu

Cập nhật: 28/08/2026.

Phạm vi chạy bù là MEDICAL và WIKI. LAW đã có output được audit cho P60, P40
và P100-5DOCS nên không chạy lại. Các lệnh giả định `HF_TOKEN` đã có trong
environment; không hard-code token vào command hoặc file này.

## Dependency và contract

```text
P80 MEDICAL/WIKI (đã có, exact revision)
        |
        v
P60 MEDICAL/WIKI -- exact D3 của P80 được kế thừa
        |
        | copy exact P60 SHA do post-push audit in ra
        v
P40 MEDICAL/WIKI -- exact D3 của P60 được kế thừa

P100-3DOCS MEDICAL/WIKI (đã có) ---> P100-5DOCS MEDICAL/WIKI
```

Quy tắc bắt buộc:

- P60 không retrieve lại D3 của cohort no-gold đã có ở P80. Script copy nguyên
  text/score/corpus-index/retrieval-rank và chỉ retrieve cohort bổ sung.
- P40 làm tương tự với exact P60 parent. Vì SHA P60 chưa tồn tại tại thời điểm
  viết file, command P40 cố ý dùng placeholder và script sẽ fail-closed nếu
  chưa thay bằng SHA 40 ký tự.
- `repair_from_p80.py` chỉ dành cho broken LAW P60 revision lịch sử. Không chạy
  repair này cho output MEDICAL/WIKI mới.
- BGE-M3 được pin ở exact revision
  `5617a9f61b028005a4858fdac845db406aefb181`.
- Luôn chạy quality-only gate trước full retrieval. Gate này không load BGE-M3
  hoặc FAISS nhưng kiểm tra exact revisions, canonical leakage, quality rules,
  source/parent alignment và nested cohort.
- Sau push, script reload đúng revision vừa tạo và audit lại output. Chỉ dùng
  SHA được in sau dòng `Post-push exact-revision reload audit: PASS`.

## 1. PMIX-P60-3DOCS

Exact parent P80:

| Domain | Dataset | Revision |
|---|---|---|
| MEDICAL | `strongpear/medical_raft_pmix_p80_3docs_cot_a_bge_m3` | `4e8120a1d20ef76dab9d7855418ee5a9227dc1be` |
| WIKI | `strongpear/wiki_raft_pmix_p80_3docs_cot_a_bge_m3` | `241a6a34b1ad79389f234d6cee29c8e94abaf2af` |

### MEDICAL

Quality-only gate đã được chạy thành công ngày 28/08/2026: 121.205 rows sạch,
72.723 gold, 48.482 no-gold; 24.241 no-gold kế thừa từ P80 và 24.241 rows cần
retrieve mới.

```bash
uv run --frozen python \
  src/scripts/raft_pmix_p60_3docs_cot_a/data_processing.py \
  --domain medical --validate-quality-only

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_pmix_p60_3docs_cot_a/data_processing.py \
  --domain medical --device cuda --push-to-hub
```

Expected output: `strongpear/medical_raft_pmix_p60_3docs_cot_a_bge_m3`.

Sau khi chạy xong, ghi lại:

```text
MEDICAL_P60_SHA=REPLACE_WITH_EXACT_40_CHAR_SHA
```

### WIKI

Quality-only gate đã được chạy thành công ngày 28/08/2026: 145.757 rows sạch,
87.454 gold, 58.303 no-gold; 29.151 no-gold kế thừa từ P80 và 29.152 rows cần
retrieve mới.

```bash
uv run --frozen python \
  src/scripts/raft_pmix_p60_3docs_cot_a/data_processing.py \
  --domain wiki --validate-quality-only

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_pmix_p60_3docs_cot_a/data_processing.py \
  --domain wiki --device cuda --push-to-hub
```

Expected output: `strongpear/wiki_raft_pmix_p60_3docs_cot_a_bge_m3`.

Sau khi chạy xong, ghi lại:

```text
WIKI_P60_SHA=REPLACE_WITH_EXACT_40_CHAR_SHA
```

## 2. PMIX-P40-3DOCS

Chỉ chạy phần này sau khi P60 cùng domain đã push và post-push audit PASS.
Không lấy mutable Hub `main` làm parent.

### MEDICAL

Thay cả hai placeholder bằng cùng exact SHA của MEDICAL P60.

```bash
uv run --frozen python \
  src/scripts/raft_pmix_p40_3docs_cot_a/data_processing.py \
  --domain medical \
  --parent-pmix-revision REPLACE_WITH_MEDICAL_P60_EXACT_40_CHAR_SHA \
  --validate-quality-only

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_pmix_p40_3docs_cot_a/data_processing.py \
  --domain medical --device cuda \
  --parent-pmix-revision REPLACE_WITH_MEDICAL_P60_EXACT_40_CHAR_SHA \
  --push-to-hub
```

Expected parent/output:

- Parent: `strongpear/medical_raft_pmix_p60_3docs_cot_a_bge_m3@<exact SHA>`.
- Output: `strongpear/medical_raft_pmix_p40_3docs_cot_a_bge_m3`.

### WIKI

Thay cả hai placeholder bằng cùng exact SHA của WIKI P60.

```bash
uv run --frozen python \
  src/scripts/raft_pmix_p40_3docs_cot_a/data_processing.py \
  --domain wiki \
  --parent-pmix-revision REPLACE_WITH_WIKI_P60_EXACT_40_CHAR_SHA \
  --validate-quality-only

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_pmix_p40_3docs_cot_a/data_processing.py \
  --domain wiki --device cuda \
  --parent-pmix-revision REPLACE_WITH_WIKI_P60_EXACT_40_CHAR_SHA \
  --push-to-hub
```

Expected parent/output:

- Parent: `strongpear/wiki_raft_pmix_p60_3docs_cot_a_bge_m3@<exact SHA>`.
- Output: `strongpear/wiki_raft_pmix_p40_3docs_cot_a_bge_m3`.

## 3. S5-P100-5DOCS

S5 không phụ thuộc P60/P40. Script lấy exact P100-3DOCS rồi retrieve thêm
D3/D4. Full run tự lưu corpus embeddings, exact FAISS index và atomic retrieval
checkpoint theo domain; rerun cùng contract sẽ resume.

### MEDICAL

Quality-only gate đã PASS ngày 28/08/2026: 122.356 P100 rows → 121.356
canonical train → 121.205 rows sạch; sealed-test leakage bằng 0.

```bash
uv run --frozen python \
  src/scripts/raft_p100_5docs_cot_a/data_processing.py \
  --domain medical --validate-quality-only

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_p100_5docs_cot_a/data_processing.py \
  --domain medical --device cuda --push-to-hub
```

Expected output: `strongpear/medical_raft_p100_5docs_cot_a_bge_m3`.

### WIKI

Quality-only gate đã PASS ngày 28/08/2026: 147.507 P100 rows → 146.507
canonical train → 145.757 rows sạch; sealed-test leakage bằng 0.

```bash
uv run --frozen python \
  src/scripts/raft_p100_5docs_cot_a/data_processing.py \
  --domain wiki --validate-quality-only

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_p100_5docs_cot_a/data_processing.py \
  --domain wiki --device cuda --push-to-hub
```

Expected output: `strongpear/wiki_raft_p100_5docs_cot_a_bge_m3`.

## Checklist sau mỗi full run

1. Output kết thúc bằng post-push exact-revision audit `PASS`.
2. Dataset ID đúng domain/scenario và revision là SHA 40 ký tự.
3. Canonical leakage bằng 0; không có CoT/answer rỗng hoặc placeholder.
4. P60/P40 báo `Parent inheritance validation: PASS` với mọi D3 mismatch bằng 0.
5. P60 đúng 60/40; P40 đúng 40/60; S5 đúng P100 và năm document khác nhau.
6. Copy exact output SHA vào training wrapper hoặc truyền
   `--dataset-revision <SHA>` khi chạy training preflight/full run.
