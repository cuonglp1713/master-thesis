# Lệnh và kết quả data processing RAFT chạy bù theo domain

Cập nhật: 29/08/2026.

Phạm vi chạy bù MEDICAL/WIKI cho P60, P40 và P100-5DOCS đã hoàn thành. Tất cả
sáu output đã được reload từ Hugging Face bằng exact revision và audit toàn bộ
rows ngày 29/08/2026. LAW giữ nguyên các output đã audit trước đó. Các lệnh bên
dưới được giữ lại để tái lập; `HF_TOKEN` phải có trong environment và không
được hard-code vào command hoặc file.

## Trạng thái exact output

| Scenario | Domain | Rows | Exact revision | Remote audit |
|---|---:|---:|---|---|
| P60-3DOCS | MEDICAL | 121.205 | `11af22dbb22dd5144dc28cc5b8e167f67a06fcdf` | PASS |
| P60-3DOCS | WIKI | 145.757 | `a33fa071ae2ce678bfb11f0df5795dc90be9c3bf` | PASS |
| P40-3DOCS | MEDICAL | 121.205 | `95769229938395683e5bd3c70f0ea28e71f3b846` | PASS |
| P40-3DOCS | WIKI | 145.757 | `81256eb4f5f29457b17ee269050b47f247663c7d` | PASS |
| P100-5DOCS | MEDICAL | 121.205 | `25fdaa7cf7f08fbf9178446a8191b617f77142b2` | PASS |
| P100-5DOCS | WIKI | 145.757 | `561f1f0fe19ba602e27e83662a69352c0f3e7764` | PASS |

## Dependency và contract

```text
P80 MEDICAL/WIKI (đã có, exact revision)
        |
        v
P60 MEDICAL/WIKI -- exact D3 của P80 được kế thừa
        |
        | exact P60 SHA đã pin trong common config
        v
P40 MEDICAL/WIKI -- exact D3 của P60 được kế thừa

P100-3DOCS MEDICAL/WIKI (đã có) ---> P100-5DOCS MEDICAL/WIKI
```

Quy tắc bắt buộc:

- P60 không retrieve lại D3 của cohort no-gold đã có ở P80. Script copy nguyên
  text/score/corpus-index/retrieval-rank và chỉ retrieve cohort bổ sung.
- P40 làm tương tự với exact P60 parent. SHA P60 của cả ba domain hiện đã được
  pin trong common config; truyền một SHA khác sẽ fail-closed.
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

Exact audited output:
`strongpear/medical_raft_pmix_p60_3docs_cot_a_bge_m3@11af22dbb22dd5144dc28cc5b8e167f67a06fcdf`.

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

Exact audited output:
`strongpear/wiki_raft_pmix_p60_3docs_cot_a_bge_m3@a33fa071ae2ce678bfb11f0df5795dc90be9c3bf`.

## 2. PMIX-P40-3DOCS

P60 parent của cả hai domain đã push, remote-audit PASS và được pin trong code.
Không lấy mutable Hub `main` làm parent.

### MEDICAL

```bash
uv run --frozen python \
  src/scripts/raft_pmix_p40_3docs_cot_a/data_processing.py \
  --domain medical \
  --parent-pmix-revision 11af22dbb22dd5144dc28cc5b8e167f67a06fcdf \
  --validate-quality-only

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_pmix_p40_3docs_cot_a/data_processing.py \
  --domain medical --device cuda \
  --parent-pmix-revision 11af22dbb22dd5144dc28cc5b8e167f67a06fcdf \
  --push-to-hub
```

Expected parent/output:

- Parent: `strongpear/medical_raft_pmix_p60_3docs_cot_a_bge_m3@11af22dbb22dd5144dc28cc5b8e167f67a06fcdf`.
- Output: `strongpear/medical_raft_pmix_p40_3docs_cot_a_bge_m3@95769229938395683e5bd3c70f0ea28e71f3b846`.

### WIKI

```bash
uv run --frozen python \
  src/scripts/raft_pmix_p40_3docs_cot_a/data_processing.py \
  --domain wiki \
  --parent-pmix-revision a33fa071ae2ce678bfb11f0df5795dc90be9c3bf \
  --validate-quality-only

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_pmix_p40_3docs_cot_a/data_processing.py \
  --domain wiki --device cuda \
  --parent-pmix-revision a33fa071ae2ce678bfb11f0df5795dc90be9c3bf \
  --push-to-hub
```

Expected parent/output:

- Parent: `strongpear/wiki_raft_pmix_p60_3docs_cot_a_bge_m3@a33fa071ae2ce678bfb11f0df5795dc90be9c3bf`.
- Output: `strongpear/wiki_raft_pmix_p40_3docs_cot_a_bge_m3@81256eb4f5f29457b17ee269050b47f247663c7d`.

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

Exact audited output:
`strongpear/medical_raft_p100_5docs_cot_a_bge_m3@25fdaa7cf7f08fbf9178446a8191b617f77142b2`.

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

Exact audited output:
`strongpear/wiki_raft_p100_5docs_cot_a_bge_m3@561f1f0fe19ba602e27e83662a69352c0f3e7764`.

## Kết quả audit toàn bộ remote output ngày 29/08/2026

- MEDICAL P60: 72.723 gold / 48.482 no-gold; kế thừa 24.241 rows từ P80,
  retrieve thêm 24.241; cả bốn field D3 mismatch bằng 0; sealed-test leakage
  bằng 0.
- MEDICAL P40: 48.482 gold / 72.723 no-gold; kế thừa 48.482 rows từ P60,
  retrieve thêm 24.241; cả bốn field D3 mismatch bằng 0; sealed-test leakage
  bằng 0.
- WIKI P60: 87.454 gold / 58.303 no-gold; kế thừa 29.151 rows từ P80,
  retrieve thêm 29.152; cả bốn field D3 mismatch bằng 0; sealed-test leakage
  bằng 0.
- WIKI P40: 58.303 gold / 87.454 no-gold; kế thừa 58.303 rows từ P60,
  retrieve thêm 29.151; cả bốn field D3 mismatch bằng 0; sealed-test leakage
  bằng 0.
- MEDICAL S5: 121.205 rows; gold-position `24.276/23.871/24.672/24.104/24.282`;
  target mismatch, sealed-test leakage và mọi retrieval-metadata mismatch đều
  bằng 0.
- WIKI S5: 145.757 rows; gold-position `29.147/28.837/29.522/29.073/29.178`;
  target mismatch, sealed-test leakage và mọi retrieval-metadata mismatch đều
  bằng 0.

## Checklist sau mỗi full run

1. Output kết thúc bằng post-push exact-revision audit `PASS`.
2. Dataset ID đúng domain/scenario và revision là SHA 40 ký tự.
3. Canonical leakage bằng 0; không có CoT/answer rỗng hoặc placeholder.
4. P60/P40 báo `Parent inheritance validation: PASS` với mọi D3 mismatch bằng 0.
5. P60 đúng 60/40; P40 đúng 40/60; S5 đúng P100 và năm document khác nhau.
6. Exact output SHA đã được pin vào training wrapper; command vẫn truyền lại
   `--dataset-revision <SHA>` để log/run identity tường minh.
