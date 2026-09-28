# Lệnh chạy training RAFT theo kịch bản và domain

Cập nhật: 28/09/2026.

File này thay cho phần ghi chú training rời rạc trong `running_scripts.txt`.
Các lệnh giả định `HF_TOKEN` và `WANDB_API_KEY` đã có trong environment nên
không ghi hoặc hard-code secret. Mỗi full run phải chạy `--validate-only`
thành công trên chính exact dataset revision trước khi bỏ cờ này để train GPU.

## Quy ước chung

- Base model: `meta-llama/Llama-3.1-8B@d04e592bb4f6aa9cfee91e2e20afa771667e1d4b`.
- Training padding: `right`; QLoRA `r64/alpha256/dropout0.1`; BF16; SDPA;
  effective batch bằng 4; một full epoch; không early stopping.
- Tất cả scenario 3DOCS dùng chung `micro2/eval2/GA2`; tất cả scenario
  5DOCS dùng chung `micro1/eval1/GA4`. Chỉ thay đổi nếu token audit và GPU
  pilot của một dataset cho thấy thật sự cần thiết.
- Common trainer tự tính `MAX_LENGTH` từ full prompt distribution. Nếu IQR
  thuần không đủ `train_size + min_eval_size`, trainer dùng threshold nhỏ nhất
  giữ đủ budget. Với PMIX, threshold còn phải giữ đủ từng gold/no-gold stratum
  sau exact-ratio balancing.
- Không truyền `--max-length` chỉ để copy con số từ domain/scenario khác. LAW
  P40 hiện tự suy ra `2.485`; không còn cần override tay.
- Rolling checkpoint chỉ lưu local. Kết thúc đủ epoch sẽ lưu và upload riêng
  `best-eval-loss` và `last-full-epoch`.
- `READY` nghĩa là dataset tồn tại, đã qua full remote audit/preflight
  phù hợp với phase và wrapper đã pin exact SHA. Có 21 tổ hợp thuộc bảy
  scenario Python S1–S7; cộng ba legacy L0 thành tám model family. Benchmark
  báo theo nhóm CoT+A (L0/S1–S6) và ablation S6-vs-S7, không ranking lẫn nhau.

Baseline cũ `L0-QG` (`Q + G -> CoT + Answer`) đã có ba adapter từ notebook và
được giữ nguyên để benchmark; ma trận dưới đây là các scenario có Python
trainer trong pipeline hiện tại, không yêu cầu fine-tune lại baseline cũ.

## Tiến độ full training

| Nhóm | LAW | MEDICAL | WIKI | Trạng thái kế tiếp |
|---|---|---|---|---|
| S1–S4, 3DOCS | DONE | DONE | DONE | Đã đồng bộ log |
| S5-P100-5DOCS | DONE | DONE | DONE | Đã đồng bộ log |
| S6-PMIX-P80-5DOCS-CoT-A | DONE | DONE | DONE | Full epoch + dual adapters đã hoàn tất |
| S7-PMIX-P80-5DOCS-A | DONE | DONE | DONE | Full epoch + dual adapters đã hoàn tất |

Training phase đã đóng: cả 21 tổ hợp S1–S7 × ba domain đều hoàn tất. S6/S7 đã
đồng bộ log, curve và data stats ở `src/screen_shot/raft_pmix_p80_5docs_cot_a/`
và `src/screen_shot/raft_pmix_p80_5docs_a/`. Các lệnh bên dưới được giữ làm
provenance/tái lập, không còn là queue cần chạy.

## Trạng thái dataset

| Scenario | LAW | MEDICAL | WIKI |
|---|---|---|---|
| `P100-3DOCS` / `Q_G_D1_D2_CoT_A` | READY | READY | READY |
| `PMIX-P80-3DOCS` | READY | READY | READY |
| `PMIX-P60-3DOCS` | READY | READY | READY |
| `PMIX-P40-3DOCS` | READY | READY | READY |
| `S5-P100-5DOCS` | READY | READY | READY |
| `S6-PMIX-P80-5DOCS` | READY | READY | READY |
| `S7-PMIX-P80-5DOCS-A` | READY | READY | READY |

Exact dataset revision matrix:

| Scenario | LAW | MEDICAL | WIKI |
|---|---|---|---|
| `P100-3DOCS` | `d9705d3141c5305703ac86dfb00eeae00ae17ad5` | `26e7815c141cccb56ae3a503097c583a460f8f35` | `9cbea8bb61345603e43aa7dc0795900abf6388e7` |
| `PMIX-P80-3DOCS` | `8dfb7ac428ebbf1c64efa41e740b76c1eabc2d8c` | `4e8120a1d20ef76dab9d7855418ee5a9227dc1be` | `241a6a34b1ad79389f234d6cee29c8e94abaf2af` |
| `PMIX-P60-3DOCS` | `e7f09e8d45b3ccbd31fb82017bff63b730ecc24a` | `11af22dbb22dd5144dc28cc5b8e167f67a06fcdf` | `a33fa071ae2ce678bfb11f0df5795dc90be9c3bf` |
| `PMIX-P40-3DOCS` | `fca96ea6fd9948d0a0be0636844554790da1beb4` | `95769229938395683e5bd3c70f0ea28e71f3b846` | `81256eb4f5f29457b17ee269050b47f247663c7d` |
| `S5-P100-5DOCS` | `62978c379c309c35869598979388eb57c08ca94b` | `25fdaa7cf7f08fbf9178446a8191b617f77142b2` | `561f1f0fe19ba602e27e83662a69352c0f3e7764` |
| `S6-PMIX-P80-5DOCS` | `98df7c1f50685f7e96ad342d373392f21bb49010` | `da771d5ac6e809757f99e07d2fdc8a3a344e937c` | `f0b60e82dd865ef470d8a8072089cdf09b6d4372` |
| `S7-PMIX-P80-5DOCS-A` | `1cfbf24e59382ecf956ea19a724e25927ed8e06a` | `633aa27ce157492af0970867c8cb69db83cba93e` | `51711ccdb2f33a444bf9f7f1ab68115dbc36fea1` |

## 1. P100-3DOCS — `Q + G + D1 + D2 -> CoT + Answer`

### LAW — revision `d9705d3141c5305703ac86dfb00eeae00ae17ad5`

```bash
uv run --frozen python src/scripts/q_g_d1_d2_cot_a/training_law.py \
  --dataset-revision d9705d3141c5305703ac86dfb00eeae00ae17ad5 \
  --validate-only --no-push-to-hub --no-wandb \
  --artifacts-dir src/screen_shot/q_g_d1_d2_cot_a/law/data_stats

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/q_g_d1_d2_cot_a/training_law.py \
  --dataset-revision d9705d3141c5305703ac86dfb00eeae00ae17ad5 \
  --artifacts-dir src/screen_shot/q_g_d1_d2_cot_a/law/data_stats
```

### MEDICAL — revision `26e7815c141cccb56ae3a503097c583a460f8f35`

```bash
uv run --frozen python src/scripts/q_g_d1_d2_cot_a/training_medical.py \
  --dataset-revision 26e7815c141cccb56ae3a503097c583a460f8f35 \
  --validate-only --no-push-to-hub --no-wandb \
  --artifacts-dir src/screen_shot/q_g_d1_d2_cot_a/medical/data_stats

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/q_g_d1_d2_cot_a/training_medical.py \
  --dataset-revision 26e7815c141cccb56ae3a503097c583a460f8f35 \
  --artifacts-dir src/screen_shot/q_g_d1_d2_cot_a/medical/data_stats
```

### WIKI — revision `9cbea8bb61345603e43aa7dc0795900abf6388e7`

```bash
uv run --frozen python src/scripts/q_g_d1_d2_cot_a/training_wiki.py \
  --dataset-revision 9cbea8bb61345603e43aa7dc0795900abf6388e7 \
  --validate-only --no-push-to-hub --no-wandb \
  --artifacts-dir src/screen_shot/q_g_d1_d2_cot_a/wiki/data_stats

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/q_g_d1_d2_cot_a/training_wiki.py \
  --dataset-revision 9cbea8bb61345603e43aa7dc0795900abf6388e7 \
  --artifacts-dir src/screen_shot/q_g_d1_d2_cot_a/wiki/data_stats
```

## 2. PMIX-P80-3DOCS

`80%: G+D1+D2`; `20%: D1+D2+D3`; target luôn là original CoT+Answer.

### LAW — revision `8dfb7ac428ebbf1c64efa41e740b76c1eabc2d8c`

```bash
uv run --frozen python src/scripts/raft_pmix_p80_3docs_cot_a/training_law.py \
  --dataset-revision 8dfb7ac428ebbf1c64efa41e740b76c1eabc2d8c \
  --validate-only --no-push-to-hub --no-wandb \
  --artifacts-dir src/screen_shot/raft_pmix_p80_3docs_cot_a/law/data_stats

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_pmix_p80_3docs_cot_a/training_law.py \
  --dataset-revision 8dfb7ac428ebbf1c64efa41e740b76c1eabc2d8c \
  --artifacts-dir src/screen_shot/raft_pmix_p80_3docs_cot_a/law/data_stats
```

### MEDICAL — revision `4e8120a1d20ef76dab9d7855418ee5a9227dc1be`

```bash
uv run --frozen python \
  src/scripts/raft_pmix_p80_3docs_cot_a/training_medical.py \
  --dataset-revision 4e8120a1d20ef76dab9d7855418ee5a9227dc1be \
  --validate-only --no-push-to-hub --no-wandb \
  --artifacts-dir src/screen_shot/raft_pmix_p80_3docs_cot_a/medical/data_stats

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_pmix_p80_3docs_cot_a/training_medical.py \
  --dataset-revision 4e8120a1d20ef76dab9d7855418ee5a9227dc1be \
  --artifacts-dir src/screen_shot/raft_pmix_p80_3docs_cot_a/medical/data_stats
```

### WIKI — revision `241a6a34b1ad79389f234d6cee29c8e94abaf2af`

```bash
uv run --frozen python src/scripts/raft_pmix_p80_3docs_cot_a/training_wiki.py \
  --dataset-revision 241a6a34b1ad79389f234d6cee29c8e94abaf2af \
  --validate-only --no-push-to-hub --no-wandb \
  --artifacts-dir src/screen_shot/raft_pmix_p80_3docs_cot_a/wiki/data_stats

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_pmix_p80_3docs_cot_a/training_wiki.py \
  --dataset-revision 241a6a34b1ad79389f234d6cee29c8e94abaf2af \
  --artifacts-dir src/screen_shot/raft_pmix_p80_3docs_cot_a/wiki/data_stats
```

## 3. PMIX-P60-3DOCS

`60%: G+D1+D2`; `40%: D1+D2+D3`; target luôn là original CoT+Answer.

### LAW — revision `e7f09e8d45b3ccbd31fb82017bff63b730ecc24a`

```bash
uv run --frozen python src/scripts/raft_pmix_p60_3docs_cot_a/training_law.py \
  --dataset-revision e7f09e8d45b3ccbd31fb82017bff63b730ecc24a \
  --validate-only --no-push-to-hub --no-wandb \
  --artifacts-dir src/screen_shot/raft_pmix_p60_3docs_cot_a/law/data_stats

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_pmix_p60_3docs_cot_a/training_law.py \
  --dataset-revision e7f09e8d45b3ccbd31fb82017bff63b730ecc24a \
  --artifacts-dir src/screen_shot/raft_pmix_p60_3docs_cot_a/law/data_stats
```

### MEDICAL — revision `11af22dbb22dd5144dc28cc5b8e167f67a06fcdf`

```bash
uv run --frozen python \
  src/scripts/raft_pmix_p60_3docs_cot_a/training_medical.py \
  --dataset-revision 11af22dbb22dd5144dc28cc5b8e167f67a06fcdf \
  --validate-only --no-push-to-hub --no-wandb \
  --artifacts-dir src/screen_shot/raft_pmix_p60_3docs_cot_a/medical/data_stats

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_pmix_p60_3docs_cot_a/training_medical.py \
  --dataset-revision 11af22dbb22dd5144dc28cc5b8e167f67a06fcdf \
  --artifacts-dir src/screen_shot/raft_pmix_p60_3docs_cot_a/medical/data_stats
```

### WIKI — revision `a33fa071ae2ce678bfb11f0df5795dc90be9c3bf`

```bash
uv run --frozen python src/scripts/raft_pmix_p60_3docs_cot_a/training_wiki.py \
  --dataset-revision a33fa071ae2ce678bfb11f0df5795dc90be9c3bf \
  --validate-only --no-push-to-hub --no-wandb \
  --artifacts-dir src/screen_shot/raft_pmix_p60_3docs_cot_a/wiki/data_stats

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_pmix_p60_3docs_cot_a/training_wiki.py \
  --dataset-revision a33fa071ae2ce678bfb11f0df5795dc90be9c3bf \
  --artifacts-dir src/screen_shot/raft_pmix_p60_3docs_cot_a/wiki/data_stats
```

## 4. PMIX-P40-3DOCS

`40%: G+D1+D2`; `60%: D1+D2+D3`; target luôn là original CoT+Answer.

### LAW — revision `fca96ea6fd9948d0a0be0636844554790da1beb4`

Không cần truyền `--max-length 2485`; common trainer tự suy ra đúng ngưỡng này
từ IQR kết hợp exact 40/60 budget floor.

```bash
uv run --frozen python src/scripts/raft_pmix_p40_3docs_cot_a/training_law.py \
  --dataset-revision fca96ea6fd9948d0a0be0636844554790da1beb4 \
  --validate-only --no-push-to-hub --no-wandb \
  --artifacts-dir src/screen_shot/raft_pmix_p40_3docs_cot_a/law/data_stats

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_pmix_p40_3docs_cot_a/training_law.py \
  --dataset-revision fca96ea6fd9948d0a0be0636844554790da1beb4 \
  --artifacts-dir src/screen_shot/raft_pmix_p40_3docs_cot_a/law/data_stats
```

### MEDICAL — revision `95769229938395683e5bd3c70f0ea28e71f3b846`

```bash
uv run --frozen python \
  src/scripts/raft_pmix_p40_3docs_cot_a/training_medical.py \
  --dataset-revision 95769229938395683e5bd3c70f0ea28e71f3b846 \
  --validate-only --no-push-to-hub --no-wandb \
  --artifacts-dir src/screen_shot/raft_pmix_p40_3docs_cot_a/medical/data_stats

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_pmix_p40_3docs_cot_a/training_medical.py \
  --dataset-revision 95769229938395683e5bd3c70f0ea28e71f3b846 \
  --artifacts-dir src/screen_shot/raft_pmix_p40_3docs_cot_a/medical/data_stats
```

### WIKI — revision `81256eb4f5f29457b17ee269050b47f247663c7d`

```bash
uv run --frozen python src/scripts/raft_pmix_p40_3docs_cot_a/training_wiki.py \
  --dataset-revision 81256eb4f5f29457b17ee269050b47f247663c7d \
  --validate-only --no-push-to-hub --no-wandb \
  --artifacts-dir src/screen_shot/raft_pmix_p40_3docs_cot_a/wiki/data_stats

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_pmix_p40_3docs_cot_a/training_wiki.py \
  --dataset-revision 81256eb4f5f29457b17ee269050b47f247663c7d \
  --artifacts-dir src/screen_shot/raft_pmix_p40_3docs_cot_a/wiki/data_stats
```

## 5. S5-P100-5DOCS — `Q + G + D1 + D2 + D3 + D4`

### LAW — revision `62978c379c309c35869598979388eb57c08ca94b`

```bash
uv run --frozen python src/scripts/raft_p100_5docs_cot_a/training_law.py \
  --dataset-revision 62978c379c309c35869598979388eb57c08ca94b \
  --validate-only --no-push-to-hub --no-wandb \
  --artifacts-dir src/screen_shot/raft_p100_5docs_cot_a/law/data_stats

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_p100_5docs_cot_a/training_law.py \
  --dataset-revision 62978c379c309c35869598979388eb57c08ca94b \
  --artifacts-dir src/screen_shot/raft_p100_5docs_cot_a/law/data_stats
```

#### Resume lần ba run LAW bị ngắt tại `checkpoint-21500`

Chỉ dùng entrypoint này cho đúng run S5 LAW có lịch `22.250` optimizer step và
rolling checkpoint tại
`models/Llama3.1-8B-RAFT_P100_5DOCS_CoT_A-LAW-Instruct/checkpoint-21500`.
Script audit `trainer_state.json`, adapter, optimizer, scheduler, RNG và
`training_args.bin`; tự tính lại `MAX_LENGTH` từ exact dataset revision ở trên;
giữ `ignore_data_skip=False`; xác nhận checkpoint được ghi bởi run `-v2`; và
mở W&B run mới có hậu tố `-v3`.

```bash
# Preflight checkpoint local, chưa load dataset/model/GPU.
uv run --frozen python \
  src/scripts/raft_p100_5docs_cot_a/resume_training_law_checkpoint_21500.py \
  --preflight-only

# Resume đúng từ persisted global_step=21.500 đến global_step=22.250.
CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_p100_5docs_cot_a/resume_training_law_checkpoint_21500.py
```

Các update `21.501–~21.720` nhìn thấy trên W&B trước lúc interrupt chưa nằm
trong checkpoint, nên sẽ được tính lại. Trainer bỏ qua đúng 21.500 update đầu
(86.000 train records với effective batch 4) và tiếp tục 750 update/3.000
records còn lại. Theo cadence hiện tại, run `-v3` sẽ eval tại step 22.000 và
step cuối 22.250.

### MEDICAL — revision `25fdaa7cf7f08fbf9178446a8191b617f77142b2`

```bash
uv run --frozen python src/scripts/raft_p100_5docs_cot_a/training_medical.py \
  --dataset-revision 25fdaa7cf7f08fbf9178446a8191b617f77142b2 \
  --validate-only --no-push-to-hub --no-wandb \
  --artifacts-dir src/screen_shot/raft_p100_5docs_cot_a/medical/data_stats

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_p100_5docs_cot_a/training_medical.py \
  --dataset-revision 25fdaa7cf7f08fbf9178446a8191b617f77142b2 \
  --artifacts-dir src/screen_shot/raft_p100_5docs_cot_a/medical/data_stats
```

### WIKI — revision `561f1f0fe19ba602e27e83662a69352c0f3e7764`

```bash
uv run --frozen python src/scripts/raft_p100_5docs_cot_a/training_wiki.py \
  --dataset-revision 561f1f0fe19ba602e27e83662a69352c0f3e7764 \
  --validate-only --no-push-to-hub --no-wandb \
  --artifacts-dir src/screen_shot/raft_p100_5docs_cot_a/wiki/data_stats

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_p100_5docs_cot_a/training_wiki.py \
  --dataset-revision 561f1f0fe19ba602e27e83662a69352c0f3e7764 \
  --artifacts-dir src/screen_shot/raft_p100_5docs_cot_a/wiki/data_stats
```

#### Resume run WIKI bị ngắt tại `checkpoint-31500`

Entrypoint dưới đây chỉ dùng cho lịch WIKI S5 gồm `36.000` optimizer step,
micro-batch `1`, gradient accumulation `4` và checkpoint đầy đủ tại
`models/Llama3.1-8B-RAFT_P100_5DOCS_CoT_A-WIKI-Instruct/checkpoint-31500`.
Script tiếp tục 4.500 optimizer step còn lại và mở W&B run mới hậu tố `-v2`.

```bash
# Audit checkpoint local, chưa load dataset/model/GPU.
uv run --frozen python \
  src/scripts/raft_p100_5docs_cot_a/resume_training_wiki_checkpoint_31500.py \
  --preflight-only

# Exact resume từ global_step=31.500 đến global_step=36.000.
CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_p100_5docs_cot_a/resume_training_wiki_checkpoint_31500.py
```

## 6. S6-PMIX-P80-5DOCS

**Trạng thái 28/09/2026:** hoàn thành đủ LAW/MEDICAL/WIKI. Các command dưới đây
được giữ để tái lập và đã pin đúng exact dataset revision, recipe 5DOCS
`micro1/eval1/GA4`.

`80%: G+D1+D2+D3+D4`; `20%: D1+D2+D3+D4+D5`; target luôn là original
CoT+Answer. Ở no-gold rows, D5 thay G tại đúng vị trí trong parent order.
Trainer kiểm tra `context`, `parent_document_order`, `replacement_position`,
target flags và semantic dedup theo đúng tập năm documents model nhìn thấy.

Full exact-revision `--validate-only` ngày 29/08/2026 đã pass cả ba domain:

| Domain | Raw → semantic unique | Auto `MAX_LENGTH` | Balanced pool | Train / eval |
|---|---:|---:|---:|---:|
| LAW | 94.219 → 92.798 | 3.812 | 90.005 | 89.000 / 1.005 |
| MEDICAL | 121.205 → 120.673 | 4.123 | 120.630 | 119.000 / 1.630 |
| WIKI | 145.757 → 145.757 | 4.162 | 145.750 | 144.000 / 1.750 |

Các số `MAX_LENGTH` trên là kết quả audit của exact revisions, không phải giá
trị hard-code. Lệnh full run vẫn để common trainer tính lại từ prompt
distribution và exact 80/20 budget floor.

### LAW — revision `98df7c1f50685f7e96ad342d373392f21bb49010`

```bash
uv run --frozen python \
  src/scripts/raft_pmix_p80_5docs_cot_a/training_law.py \
  --dataset-revision 98df7c1f50685f7e96ad342d373392f21bb49010 \
  --validate-only --no-push-to-hub --no-wandb \
  --artifacts-dir src/screen_shot/raft_pmix_p80_5docs_cot_a/law/data_stats

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_pmix_p80_5docs_cot_a/training_law.py \
  --dataset-revision 98df7c1f50685f7e96ad342d373392f21bb49010 \
  --artifacts-dir src/screen_shot/raft_pmix_p80_5docs_cot_a/law/data_stats
```

#### Resume run LAW bị ngắt tại `checkpoint-16500`

Chỉ dùng entrypoint này cho đúng run S6 LAW có lịch `22.250` optimizer step,
effective batch `4` và rolling checkpoint đầy đủ tại
`models/Llama3.1-8B-RAFT_PMIX_P80_5DOCS_CoT_A-LAW-Instruct/checkpoint-16500`.
Script audit adapter, optimizer, scheduler, RNG, `trainer_state.json` và
`training_args.bin`; tự tính lại `MAX_LENGTH` từ exact revision; tiếp tục
5.750 optimizer step/23.000 train records còn lại; đồng thời mở W&B run mới
có hậu tố `-v2`.

```bash
# Audit checkpoint local, chưa load dataset/model/GPU.
uv run --frozen python \
  src/scripts/raft_pmix_p80_5docs_cot_a/resume_training_law_checkpoint_16500.py \
  --preflight-only

# Exact resume từ global_step=16.500 đến global_step=22.250.
CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_pmix_p80_5docs_cot_a/resume_training_law_checkpoint_16500.py
```

### MEDICAL — revision `da771d5ac6e809757f99e07d2fdc8a3a344e937c`

```bash
uv run --frozen python \
  src/scripts/raft_pmix_p80_5docs_cot_a/training_medical.py \
  --dataset-revision da771d5ac6e809757f99e07d2fdc8a3a344e937c \
  --validate-only --no-push-to-hub --no-wandb \
  --artifacts-dir src/screen_shot/raft_pmix_p80_5docs_cot_a/medical/data_stats

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_pmix_p80_5docs_cot_a/training_medical.py \
  --dataset-revision da771d5ac6e809757f99e07d2fdc8a3a344e937c \
  --artifacts-dir src/screen_shot/raft_pmix_p80_5docs_cot_a/medical/data_stats
```

#### Resume run MEDICAL bị ngắt tại `checkpoint-11000`

Chỉ dùng entrypoint này cho đúng run S6 MEDICAL có lịch `29.750` optimizer
step, effective batch `4` và rolling checkpoint đầy đủ tại
`models/Llama3.1-8B-RAFT_PMIX_P80_5DOCS_CoT_A-MEDICAL-Instruct/checkpoint-11000`.
Script tiếp tục 18.750 optimizer step/75.000 train records còn lại và mở W&B
run mới có hậu tố `-v2`.

```bash
# Audit checkpoint local, chưa load dataset/model/GPU.
uv run --frozen python \
  src/scripts/raft_pmix_p80_5docs_cot_a/resume_training_medical_checkpoint_11000.py \
  --preflight-only

# Exact resume từ global_step=11.000 đến global_step=29.750.
CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_pmix_p80_5docs_cot_a/resume_training_medical_checkpoint_11000.py
```

### WIKI — revision `f0b60e82dd865ef470d8a8072089cdf09b6d4372`

```bash
uv run --frozen python \
  src/scripts/raft_pmix_p80_5docs_cot_a/training_wiki.py \
  --dataset-revision f0b60e82dd865ef470d8a8072089cdf09b6d4372 \
  --validate-only --no-push-to-hub --no-wandb \
  --artifacts-dir src/screen_shot/raft_pmix_p80_5docs_cot_a/wiki/data_stats

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_pmix_p80_5docs_cot_a/training_wiki.py \
  --dataset-revision f0b60e82dd865ef470d8a8072089cdf09b6d4372 \
  --artifacts-dir src/screen_shot/raft_pmix_p80_5docs_cot_a/wiki/data_stats
```

## 7. S7-PMIX-P80-5DOCS-A — Answer-only ablation

Nhánh này vẫn nằm trong bảy training scenario và phải được train/infer. Kết quả
được so trực tiếp với S6 CoT+A trên cùng P80/5DOCS input; metric CoT của S7 được
đánh dấu `N/A`, không gộp S7 vào ranking CoT+A.

Document intervention giữ nguyên S6: `80% G+D1+D2+D3+D4`,
`20% D1+D2+D3+D4+D5`. S7 bỏ hoàn toàn cột/target CoT; training schema
chỉ còn `context + question + answer`. Trainer kiểm tra exact S7 SHA,
exact S6 parent SHA trong metadata, ba SHA-256 provenance fields, P80 contract,
canonical test leakage và dedup identity
`unordered visible document set + question + answer`.

Full exact-revision `--validate-only` ngày 31/08/2026 đã pass cả ba domain:

| Domain | Raw → semantic unique | Auto `MAX_LENGTH` | Balanced pool | Train / eval |
|---|---:|---:|---:|---:|
| LAW | 94.219 → 91.279 | 3.818 | 90.000 | 89.000 / 1.000 |
| MEDICAL | 121.205 → 117.836 | 3.917 | 117.515 | 116.000 / 1.515 |
| WIKI | 145.757 → 145.754 | 3.956 | 145.745 | 144.000 / 1.745 |

`MAX_LENGTH` trong bảng là output audit, không được hard-code trong
wrapper hay command. Mỗi run vẫn tính lại từ full answer-only prompt
distribution. Trainer dùng NFC/casefold cho dedup; vì vậy LAW loại 2.940
rows, nhiều hơn 3 rows so với audit whitespace/casefold ở data-processing.

Riêng MEDICAL không thể giữ budget 119.000: sau answer-only dedup chỉ
còn 117.836 unique rows, và balanced P80 pool tối đa là 117.515. Wrapper
khóa `train_size=116.000` để giữ exact 80/20, effective batch 4 và
1.515 eval rows; không tắt dedup để cố giữ budget cũ.

### LAW — revision `1cfbf24e59382ecf956ea19a724e25927ed8e06a`

```bash
uv run --frozen python \
  src/scripts/raft_pmix_p80_5docs_a/training_law.py \
  --dataset-revision 1cfbf24e59382ecf956ea19a724e25927ed8e06a \
  --validate-only --no-push-to-hub --no-wandb \
  --artifacts-dir src/screen_shot/raft_pmix_p80_5docs_a/law/data_stats

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_pmix_p80_5docs_a/training_law.py \
  --dataset-revision 1cfbf24e59382ecf956ea19a724e25927ed8e06a \
  --artifacts-dir src/screen_shot/raft_pmix_p80_5docs_a/law/data_stats
```

### MEDICAL — revision `633aa27ce157492af0970867c8cb69db83cba93e`

```bash
uv run --frozen python \
  src/scripts/raft_pmix_p80_5docs_a/training_medical.py \
  --dataset-revision 633aa27ce157492af0970867c8cb69db83cba93e \
  --validate-only --no-push-to-hub --no-wandb \
  --artifacts-dir src/screen_shot/raft_pmix_p80_5docs_a/medical/data_stats

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_pmix_p80_5docs_a/training_medical.py \
  --dataset-revision 633aa27ce157492af0970867c8cb69db83cba93e \
  --artifacts-dir src/screen_shot/raft_pmix_p80_5docs_a/medical/data_stats
```

#### Resume run MEDICAL bị ngắt tại `checkpoint-18000`

Chỉ dùng entrypoint này cho đúng run S7 Answer-only MEDICAL có lịch `29.000`
optimizer step, effective batch `4` và rolling checkpoint đầy đủ tại
`models/Llama3.1-8B-RAFT_PMIX_P80_5DOCS_A-MEDICAL-Instruct/checkpoint-18000`.
Script tiếp tục 11.000 optimizer step/44.000 train records còn lại và mở W&B
run mới có hậu tố `-v2`.

```bash
# Audit checkpoint local, chưa load dataset/model/GPU.
uv run --frozen python \
  src/scripts/raft_pmix_p80_5docs_a/resume_training_medical_checkpoint_18000.py \
  --preflight-only

# Exact resume từ global_step=18.000 đến global_step=29.000.
CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_pmix_p80_5docs_a/resume_training_medical_checkpoint_18000.py
```

### WIKI — revision `51711ccdb2f33a444bf9f7f1ab68115dbc36fea1`

```bash
uv run --frozen python \
  src/scripts/raft_pmix_p80_5docs_a/training_wiki.py \
  --dataset-revision 51711ccdb2f33a444bf9f7f1ab68115dbc36fea1 \
  --validate-only --no-push-to-hub --no-wandb \
  --artifacts-dir src/screen_shot/raft_pmix_p80_5docs_a/wiki/data_stats

CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
  src/scripts/raft_pmix_p80_5docs_a/training_wiki.py \
  --dataset-revision 51711ccdb2f33a444bf9f7f1ab68115dbc36fea1 \
  --artifacts-dir src/screen_shot/raft_pmix_p80_5docs_a/wiki/data_stats
```

## Checklist trước full GPU run

1. Command `--validate-only` kết thúc bằng `Validation thành công`.
2. Log in đúng dataset ID và exact revision dự kiến.
3. Canonical test leakage audit bằng 0.
4. Sau cleaning/MAX_LENGTH còn đủ configured train size và ít nhất 1.000 eval.
5. PMIX train/eval giữ exact P/(100-P).
6. Effective batch vẫn bằng 4 và optimizer-step budget đúng:
   Mặc định LAW `22.250`, MEDICAL `29.750`, WIKI `36.000`; riêng S7
   MEDICAL là `29.000` do train budget sau answer-only dedup là 116.000.
7. GPU pilot của đúng scenario/domain không OOM và nằm trong VRAM budget:
   3DOCS dùng `micro2/eval2/GA2`, 5DOCS dùng `micro1/eval1/GA4`.
8. Rolling output directory không chứa checkpoint của run cũ, trừ khi chủ động
   dùng `--resume-from-checkpoint` đúng checkpoint.
