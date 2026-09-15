# Kế hoạch V2 hoàn thành luận văn: fine-tuning RAG/RAFT tiếng Việt

**Phạm vi:** pháp luật, Wikipedia và y tế

**Paper phương pháp chính:** [RAFT: Adapting Language Model to Domain Specific RAG](../paper/2403.10131v2.pdf)

**Ngày cập nhật:** 15/09/2026

**Trạng thái hiện tại:** full run `S1-P100`, `S2-P80`, `S3-P60`, `S4-P40`
3DOCS và `S5-P100-5DOCS` đã hoàn thành trên cả ba domain. Screenshot mới ngày
15/09/2026 xác nhận các run bù S4 MEDICAL/WIKI và S5 LAW/MEDICAL/WIKI đi hết
epoch, đạt đúng final global step và gọi upload hai adapter best/last. S6
P80-5DOCS CoT+A và S7 P80-5DOCS Answer-only đã có dataset/trainer nhưng chưa có
full-run evidence. Benchmark Lớp A retrieval thật R3/R5 đã có hard metrics trên
200 LAW calibration IDs cho B0/L0/S1-S4 và stability test GPT-4o trên fixed 24
IDs; final test vẫn sealed. Scope training đang được mở lại ở mức decision gate
để cân nhắc tối đa một đối chứng DSF theo paper, không tự động mở thêm P-sweep.
Golden benchmark thống nhất đã được push tại
`strongpear/vi_raft_golden_benchmark_v1@8037679f6333fd7478e6ede0de95eb235b2634b1`,
chia deterministic 200 calibration/800 final mỗi domain. LAW calibration
`V1-G` vLLM pilot đã có script/preflight tại
`src/benchmark/infer_law_calibration.py`; chưa chạy GPU generation. Prediction
sẽ được upsert theo row (không thêm cột/model và không tạo repo con) vào
`strongpear/vi_raft_predictions_v1[law_calibration]`; flow hỗ trợ partial run và
resume theo exact model revision.

**Lý do có V2:** theo dõi lần lượt các scenario retrieval-aware từ baseline `Q_G_CoT_A`, sau đó benchmark và hoàn thành luận văn

**Mục tiêu:** giữ nguyên ba checkpoint hiện có, tiếp tục huấn luyện các nhánh còn thiếu với đối chứng công bằng, sau đó benchmark và hoàn thành luận văn 50–55 trang

> Tài liệu này thay thế kế hoạch V1 làm roadmap thực thi chính. Kế hoạch V1 vẫn có thể dùng như tài liệu audit benchmark, nhưng khi hai tài liệu khác nhau thì ưu tiên V2.

> **Quy tắc đọc trạng thái:** bảng "Tiến độ training theo scenario và domain"
> ngay bên dưới là nguồn trạng thái mới nhất. Các checkpoint có ngày cũ trong
> những section sau là nhật ký lịch sử và không được dùng để ghi đè bảng này.
> `DONE` ở bảng training chưa đồng nghĩa model đã vượt benchmark; kết luận chất
> lượng chỉ được đưa ra sau benchmark chung.

## Tiến độ training theo scenario và domain

Mốc đồng bộ: **15/09/2026**. Đây là bảng cần cập nhật sau mỗi full run.

| ID / kịch bản | LAW | MEDICAL | WIKI |
|---|---|---|---|
| `L0-QG` — `Q + G -> CoT + A` | `DONE — legacy model` | `DONE — legacy model` | `DONE — legacy model` |
| `S1-P100-3DOCS` — `Q + G + D1 + D2 -> CoT + A` | `DONE — evidence synced` | `DONE — evidence synced` | `DONE — evidence synced` |
| `S2-PMIX-P80-3DOCS` | `DONE — evidence synced` | `DONE — evidence synced` | `DONE — evidence synced` |
| `S3-PMIX-P60-3DOCS` | `DONE — evidence synced` | `DONE — evidence synced` | `DONE — evidence synced` |
| `S4-PMIX-P40-3DOCS` | `DONE — evidence synced` | `DONE — evidence synced` | `DONE — evidence synced` |
| `S5-P100-5DOCS` | `DONE — evidence synced` | `DONE — evidence synced` | `DONE — evidence synced` |
| `S6-PMIX-P80-5DOCS-CoT-A` | `IN PROGRESS — queued` | `IN PROGRESS — queued` | `IN PROGRESS — queued` |
| `S7-PMIX-P80-5DOCS-A` — Answer-only ablation | `IN PROGRESS — queued` | `IN PROGRESS — queued` | `IN PROGRESS — queued` |

Ý nghĩa status:

- `DONE — evidence synced`: log cho thấy epoch `1`, final global step, lưu hai
  adapter `best-eval-loss`/`last-full-epoch` và upload Hub thành công; curve và
  data stats đã được đưa vào `src/screen_shot/`.
- `DONE — user-reported; evidence pending`: queue đã chạy qua theo cập nhật của
  người dùng, nhưng chưa đủ file trong repo để audit độc lập. Cần bổ sung
  screenshot, W&B run, Hub revision và smoke-load trước khi khóa artifact.
- `IN PROGRESS — RUNNING`: process GPU đang chạy tại thời điểm đồng bộ.
- `IN PROGRESS — queued`: code/data đã sẵn sàng hoặc nằm trong hàng đợi, nhưng
  chưa có bằng chứng full epoch hoàn tất.
- `S7` là ablation target-format riêng: vẫn train/infer nhưng so trực tiếp với
  S6 trên cùng P80/5DOCS; không gộp metric CoT với nhóm CoT+A.
- `legacy model`: model Q+G đã tồn tại từ giai đoạn notebook ban đầu; vẫn phải
  pin exact artifact và benchmark bằng cùng protocol với các scenario mới.

Bằng chứng full-run hiện có trong repo:

| Scenario | Domain/step hoàn tất đã xác nhận | Thư mục bằng chứng |
|---|---|---|
| `S1-P100-3DOCS` | LAW `22.250`; MEDICAL `29.750`; WIKI `36.000` | `src/screen_shot/q_g_d1_d2_cot_a/` |
| `S2-PMIX-P80-3DOCS` | LAW `22.250`; MEDICAL `29.750`; WIKI `36.000` | `src/screen_shot/raft_pmix_p80_3docs_cot_a/` |
| `S3-PMIX-P60-3DOCS` | LAW `22.250`; MEDICAL `29.750`; WIKI `36.000` | `src/screen_shot/raft_pmix_p60_3docs_cot_a/` |
| `S4-PMIX-P40-3DOCS` | LAW `22.250`; MEDICAL `29.750`; WIKI `36.000` | `src/screen_shot/raft_pmix_p40_3docs_cot_a/` |
| `S5-P100-5DOCS` | LAW `22.250`; MEDICAL `29.750`; WIKI `36.000` | `src/screen_shot/raft_p100_5docs_cot_a/` |

Việc đồng bộ screenshot chỉ xác nhận quá trình training đã kết thúc và upload
đã được gọi. Trước benchmark vẫn phải pin exact Hub commit của cả hai adapter,
smoke-load từng adapter và ghi checksum/manifest vào artifact ledger.

### Decision gate sau S5 — đề xuất đóng scope training

Đây là đề xuất ngày 15/09/2026, chưa phải scenario đã freeze:

1. Chạy đủ `S6-PMIX-P80-5DOCS-CoT-A` và
   `S7-PMIX-P80-5DOCS-A`. S7 là ablation không CoT nhưng chỉ có ý nghĩa khi
   đối chiếu với S6 trên cùng document intervention và membership.
2. Ưu tiên tối đa **một** scenario bổ sung: `S8-DSF-A`, train
   `Question -> Answer` không có document/CoT. Trước khi freeze phải audit
   duplicate theo `Question+Answer`, rồi khóa common source-ID membership và
   cùng sample/update budget với S7 ở mức khả thi cho cả hai. Khi infer, chạy
   cả Q-only và RAG R3/R5. Contrast
   `B0 -> S8 -> S7 -> S6` lần lượt tách domain SFT, document-aware SFT và CoT;
   đồng thời bổ sung baseline DSF/DSF+RAG còn thiếu so với Table 1 của RAFT.
3. Không thêm P20/P0: LAW calibration hiện chưa cho thấy quan hệ đơn điệu khi
   P giảm; P40 còn tăng generation failure và giảm trên R5 exact-G-miss.
4. Trước khi cân nhắc scenario thứ chín, mở rộng evaluation của model hiện có
   theo Top-k retrieval thật (ưu tiên k=1..10 như Figure 6) và Lớp B controlled
   G+distractors. Đây là cách kiểm tra robustness trực tiếp hơn việc thêm một
   mixture gần giống S1-S6.

Hai ý tưởng chỉ giữ ở reserve, không triển khai mặc định:

- retrieval-native Top5 SFT, nếu benchmark S5/S6 cho thấy train/test context
  mismatch là câu hỏi nghiên cứu đáng theo tiếp;
- hard-vs-random distractor ablation, chỉ khi audit chứng minh tỷ lệ false
  negative/alternate evidence trong hard distractor đủ lớn để làm nhiễu nhãn.

---

## 0. Execution ledger — stage `Q_G_D1_D2_CoT_A`

### 0.1. Kết luận trạng thái

Stage hiện tại huấn luyện mô hình theo ánh xạ:

```text
Question + Golden context + 2 hard distractors -> CoT + Answer
```

Đây là nhánh **gold-always-present**, tương ứng `P=100` trong ký hiệu RAFT-style. Stage này đã đưa hard distractors vào training nhưng **chưa** bao gồm nhánh `(1-P)%` không có golden context. Vì vậy không được gọi riêng stage này là full RAFT/PMIX.

**Trạng thái training của stage: `DONE 3/3 DOMAIN`; trạng thái đóng stage:
`PENDING ARTIFACT AUDIT + BENCHMARK`.**

| Domain | Dataset scenario trên Hub | Data processing | Training script | Full model |
|---|---|---|---|---|
| LAW | `strongpear/law_q_g_d1_d2_cot_a_bge_m3` | Hoàn thành | Full validation pass | **Hoàn thành 22.250/22.250 step; artifact đã upload** |
| MEDICAL | `strongpear/medical_q_g_d1_d2_cot_a_bge_m3` | Hoàn thành | Full validation pass | **Hoàn thành 29.750/29.750 step; hai artifact đã upload** |
| WIKI | `strongpear/wiki_q_g_d1_d2_cot_a_bge_m3` | Hoàn thành | Full validation pass | **Hoàn thành 36.000/36.000 step; hai artifact đã upload** |

Ba training wrapper vẫn đọc đúng scenario dataset `*_q_g_d1_d2_cot_a_bge_m3`,
nhưng repo này chỉ là feature store cung cấp D1/D2. Canonical benchmark
`[train]` mới là split authority: trainer whitelist chính xác theo
`source_row_id` và normalized Q+G, audit không giao với canonical `[test]`, rồi
mới cleaning, IQR và chia train/eval nội bộ. Ba canonical benchmark repo đã
được push, pin revision và kiểm tra alignment trước LAW full run.

Artifact ledger tạm thời:

| Domain | W&B run | Model repo/artifact | Selected revision/checkpoint | Status |
|---|---|---|---|---|
| LAW full | `rzji3u4k` | `strongpear/Llama3.1-8B-Q_G_D1_D2_CoT_A-LAW-Instruct-r64-{best-eval-loss,last-full-epoch}` | Cả hai ở step 22.250; Hub commit SHA cần pin | Full epoch; `best_eval_loss=0,56649`; upload thành công |
| LAW diagnostic | `fjz9kvew` | Không dùng làm model kết quả | W&B + screenshot diagnostic | Early-stopped ở epoch 0,5333; chỉ là evidence chẩn đoán |
| MEDICAL full | `nqi142f0` | `strongpear/Llama3.1-8B-Q_G_D1_D2_CoT_A-MEDICAL-Instruct-r64-{best-eval-loss,last-full-epoch}` | Cả hai ở step 29.750; Hub commit SHA cần pin | Full epoch; `best_eval_loss=0,50091`; upload thành công |
| WIKI full | `g1domji9` | `strongpear/Llama3.1-8B-Q_G_D1_D2_CoT_A-WIKI-Instruct-r64-{best-eval-loss,last-full-epoch}` | Cả hai ở step 36.000; Hub commit SHA cần pin | Full epoch; `best_eval_loss=0,84862`; upload thành công |

Depth-first LAW scenario ledger cập nhật ngày 27/08/2026:

| Scenario | Dataset revision dùng cho training | Trạng thái LAW | Bước kế tiếp |
|---|---|---|---|
| `S2-PMIX80-3DOCS` | `8dfb7ac428ebbf1c64efa41e740b76c1eabc2d8c` | `LAW-PASS`; full epoch và dual artifacts đã pin | MEDICAL/WIKI ở replication queue |
| `S3-PMIX60-3DOCS` | `e7f09e8d45b3ccbd31fb82017bff63b730ecc24a` (validation revision; chờ user-run revision cuối) | `DATA-READY`; repaired Hub audit và full CPU preflight pass | Người dùng tự chạy repair/push cuối, pin SHA mới rồi chạy full epoch |

Revision P60 cũ `ccf963d9bebbf4b2d8730b2d56a9d71337d75b9c` chỉ còn là
evidence của materialization ban đầu; tuyệt đối không dùng làm input training.

LAW diagnostic cũ từng giữ `checkpoint-2000`, `checkpoint-11800` và
`checkpoint-12000`, nhưng không checkpoint nào là `last-full-epoch`. Run đó
không được dùng làm candidate benchmark. Full run mới là nguồn artifact hợp lệ;
screenshot nằm tại `src/screen_shot/q_g_d1_d2_cot_a/law/`.

Chỉ đổi trạng thái stage thành `COMPLETED` sau khi:

- benchmark protocol/dev/final test đã freeze;
- cả ba full-epoch run train kết thúc;
- cả sáu adapter `best-eval-loss`/`last-full-epoch` load và inference smoke test thành công;
- adapter, tokenizer, config, W&B run và Hugging Face revisions được ghi vào artifact ledger;
- cả best/last được benchmark hậu kỳ theo cùng protocol;
- không có model nào chỉ tồn tại dưới dạng checkpoint chưa kiểm tra.

### 0.2. Ba source dataset bất biến cho các scenario tiếp theo

Mọi scenario LAW/MEDICAL/WIKI tiếp theo phải dùng đúng source dataset của
domain làm semantic source of truth; không lấy text/label đã biến đổi của một
scenario trước làm ground truth mới:

```text
LAW     : strongpear/law_QA_with_context_95k_samples
MEDICAL : strongpear/medical_QA_with_context_120k_samples
WIKI    : strongpear/wiki_QA_with_context_150k_samples
```

Quy tắc provenance:

```text
source dataset bất biến
    + retrieval feature store được pin (nếu tái sử dụng G/D1/D2)
    -> scenario builder + scenario config + seed
    -> scenario dataset riêng
    -> model adapter riêng
```

Được phép tái sử dụng retrieval artifact đã kiểm định như D1/D2 để tránh embed
lại corpus, nhưng builder phải join về canonical source ID, pin exact revision
và giữ answer/CoT từ source. Đây là reuse feature/provenance, không phải chain
label giữa hai scenario.

Tên `95k/120k/150k` là quy ước nhận diện dataset, không phải assertion rằng số row sau clean phải đúng tuyệt đối bằng con số trong tên. Mọi báo cáo phải dùng số row thực tế trong manifest.

### 0.3. Recipe data processing đã chốt cho stage hiện tại

- Embedding model: `BAAI/bge-m3`.
- Embed corpus gồm các `context` duy nhất của source dataset.
- Với mỗi question, retrieve top-10 context gần nhất.
- Loại golden context/record trùng với `G`.
- Chọn hai context hợp lệ gần nhất làm `D1`, `D2`.
- Lưu score, corpus index, retrieval rank, model, top-k và scenario ID để audit.
- Scenario ID: `Q_G_D1_D2_CoT_A`.
- Trước training, xáo trộn thứ tự `G/D1/D2` deterministic theo `source_row_id` và seed 17 để golden không luôn đứng đầu.
- Không được xem hard negative là hợp lệ chỉ vì khác string; các scenario sau cần tiếp tục kiểm tra false negative/answer leakage khi mức độ rủi ro cao hơn.

Full audit ba output dataset cho thấy:

- đủ schema 17 trường;
- không có null ở các trường retrieval bắt buộc;
- `context` ghép khớp `G/D1/D2`;
- không có `G=D1`, `G=D2` hoặc `D1=D2`;
- rank và similarity score đúng thứ tự;
- metadata nhất quán `BAAI/bge-m3`, top-k 10 và đúng scenario.

### 0.4. Số liệu clean, token length và split đã xác nhận

`MAX_LENGTH` dưới đây là độ dài **toàn bộ training sequence thực tế**, gồm instruction, context, question, CoT, answer, special tokens và EOS.

| Domain | Raw scenario | Canonical train pool | Quality removed | Exact duplicates | Sau clean | Q1 / Median / Q3 | IQR `MAX_LENGTH` | Sau IQR | Train / Eval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LAW | 95.280 | 94.279 | 60 | 1.804 | 92.415 | 1.587 / 1.776 / 1.957 | 2.512 | 90.048 | 89.000 / 1.048 |
| MEDICAL | 122.356 | 121.356 | 151 | 595 | 120.610 | 1.457 / 1.751 / 1.999 | 2.812 | 120.609 | 119.000 / 1.609 |
| WIKI | 147.507 | 146.507 | 750 | 0 | 145.757 | 1.605 / 1.967 / 2.112 | 2.873 | 145.749 | 144.000 / 1.749 |

Vị trí golden sau deterministic shuffle gần cân bằng:

- LAW: `31.109 / 30.722 / 30.584` ở vị trí `1/2/3`;
- MEDICAL: `40.435 / 40.199 / 39.976`;
- WIKI: `48.666 / 48.589 / 48.502`.

Các số trên được tính lại sau khi canonical split đã push. Mỗi domain bắt buộc
chừa ít nhất 1.000 validation records; guard `min_eval_size=1000` làm script
dừng trước khi load model nếu cleaning/IQR hoặc revision khác khiến eval nhỏ
hơn ngưỡng. `train_size` vì vậy giảm đồng đều 1.000 so với config tạm trước đó.

### 0.5. Cách chọn `MAX_LENGTH` bắt buộc cho mọi scenario mới

Không copy `MAX_LENGTH` từ notebook, domain hoặc scenario cũ. Quy trình chuẩn:

1. Dựng đúng prompt cuối cùng sẽ đưa vào model.
2. Nối EOS giống preprocessing training.
3. Tokenize **không truncation** và đếm sequence length cho toàn bộ tập đã clean.
4. Vẽ histogram 50 bins và KDE để audit phân phối.
5. Tính:

   \[
   IQR = Q3 - Q1
   \]

   \[
   upper\_fence = Q3 + 1.5 \times IQR
   \]

6. Chọn `MAX_LENGTH = ceil(upper_fence)` nếu không có lý do pre-registered để override.
7. Loại outlier dài hơn ngưỡng; lưu histogram và JSON statistics.
8. Kiểm tra supporting evidence không bị truncation. Nếu mất evidence thì repack hoặc loại sample, không giữ im lặng.

Con số 1.344 của LAW `Q_G_CoT_A` cũ chỉ là kết quả outlier analysis của prompt ngắn hơn. Nó không phải hằng số của Llama 3.1 hoặc tiếng Việt. Với `Q_G_D1_D2_CoT_A`, LAW tăng lên 2.512; MEDICAL và WIKI còn có ngưỡng khác.

### 0.6. Training recipe `QG2H-QLoRA-v1` đã freeze trong stage

Để so sánh ba domain trong cùng stage, giữ chung phần training semantics; chỉ domain prompt, dataset, split và `MAX_LENGTH` được phép khác theo dữ liệu:

| Thành phần | Giá trị hiện tại |
|---|---|
| Base model | `meta-llama/Llama-3.1-8B` |
| Quantization | 4-bit NF4, double quant, compute dtype BF16 |
| Trainer mixed precision | `bf16=True`, `fp16=False`, `tf32=True` |
| LoRA | `r=64`, `alpha=256`, dropout `0.1`, bias none |
| Target modules | toàn bộ `Linear4bit`, loại `lm_head` |
| Attention backend | SDPA mặc định; chỉ đổi khi GPU pilot xác minh backend khác |
| Padding training | `right` cho cả ba domain |
| Pad token | `<|finetune_right_pad_id|>` |
| Loss | full-sequence causal LM loss, padding labels `-100` |
| Train/eval micro-batch | `2 / 2` mỗi GPU |
| Gradient accumulation | `2` — effective batch một GPU vẫn là 4 |
| Gradient checkpointing | bật |
| Learning rate | `2e-5` |
| Weight decay | `0.01` |
| Optimizer | `paged_adamw_8bit` |
| Scheduler | cosine, warmup 100 steps |
| Gradient clipping | `max_grad_norm=1.0` |
| Epoch | 1 |
| Eval/save/log | `1.000 / 500 / 10` steps |
| Validation floor | ít nhất 1.000 record/domain sau canonical alignment + cleaning + IQR |
| Eval memory | `prediction_loss_only=True`; không giữ logits vì chưa chạy generation metric trong training |
| Checkpoint retention | `save_total_limit=3` |
| Checkpoint policy mới | không early stopping; `load_best_model_at_end=False`; chạy đủ 1 epoch; giữ `best-eval-loss` và `last-full-epoch` |
| Resume policy | rolling checkpoint local giữ model/optimizer/scheduler/RNG; không upload ở mỗi save step |
| Document/split seed | 17 |
| Data authority | canonical `[train]` whitelist theo cả `source_row_id` và normalized Q+G; canonical `[test]` audit leakage |
| Revision policy | pin exact SHA của base model, scenario dataset và canonical benchmark dataset |
| Numerical guard | dừng ngay khi loss/eval_loss/grad_norm là NaN hoặc Inf |

Tên model output đã chốt:

```text
strongpear/Llama3.1-8B-Q_G_D1_D2_CoT_A-{DOMAIN}-Instruct-r64-best-eval-loss
strongpear/Llama3.1-8B-Q_G_D1_D2_CoT_A-{DOMAIN}-Instruct-r64-last-full-epoch
```

Thay đổi BF16/LR/batch là recipe rerun sau diagnostic LAW, áp dụng giống nhau
cho LAW/MEDICAL/WIKI. Nó giữ effective batch bằng 4 nhưng giảm activation của
mỗi micro-batch; vì vậy không được trộn kết quả của run LAW lỗi dùng recipe cũ
với ba full run mới như thể cùng một training protocol.

**Freeze rule ngày 26/08/2026:** LAW full run đã xác nhận recipe này hoạt động
ổn định. MEDICAL và WIKI phải giữ nguyên base revision, QLoRA, BF16, effective
batch, optimizer, LR, scheduler, loss, padding và checkpoint policy. Chỉ các
tham số phụ thuộc dữ liệu (`dataset/revision`, prompt theo domain,
`MAX_LENGTH`, train/eval size) được khác. Chỉ hạ micro-batch `2 -> 1` và tăng
gradient accumulation `2 -> 4` nếu worst-case GPU pilot bắt buộc; mọi override
phải được ghi trong artifact manifest.

### 0.6.1. Xác nhận thực nghiệm LAW full run

Run `rzji3u4k` là validation thực tế đầu tiên của `QG2H-QLoRA-v1`:

- hoàn thành đúng `22.250/22.250` optimizer steps và `epoch=1`;
- `eval_loss` giảm đều, không lặp lại cú nhảy/collapse của diagnostic run;
- `best_eval_loss=0,56649` tại step `22.250`;
- W&B summary ghi `train_loss=0,6453`, runtime khoảng `37.490` giây
  (xấp xỉ 10 giờ 25 phút), `2,374` samples/s và `0,593` steps/s;
- train loss giảm tự nhiên, gradient norm hữu hạn xuyên suốt biểu đồ;
- cả `best-eval-loss` và `last-full-epoch` đã được lưu và upload.

Trong riêng run này, best checkpoint trùng final checkpoint vì eval loss tốt
nhất nằm ở step cuối. Hai repo vẫn được giữ riêng để protocol artifact nhất
quán giữa các domain. Kết quả này chốt **độ ổn định của training recipe trên
LAW**, chưa tự nó chứng minh chất lượng QA/RAG; kết luận chất lượng phải chờ
generation benchmark trên sealed test.

### 0.7. Resource lesson learned từ run LAW trên H200

Quan sát thực tế của LAW với `MAX_LENGTH=2512`, micro-batch 4 và gradient checkpointing:

- GPU: NVIDIA H200 khoảng 140,4 GiB VRAM;
- process training đã dùng khoảng 132 GiB, tương đương 94%;
- GPU utilization đạt 100%, công suất quan sát khoảng 672/700 W;
- cấu hình này gần như dùng trọn một H200, do đó **không** được suy ra rằng Llama 8B QLoRA luôn nhẹ hoặc có thể tự động tăng batch;
- `max_memory=40960MB` khi `from_pretrained` chỉ hướng dẫn placement của model weights, không phải hard cap cho activation/gradient/optimizer trong training.

Mốc 132 GiB/94% mới là ảnh chụp trong run, chưa phải final peak đã đo sau khi run kết thúc. Không có optimizer step hay phần trăm epoch cố định nào bảo đảm “đã an toàn OOM”, vì batch dài nhất có thể xuất hiện muộn; tiêu chuẩn an toàn thực tế là worst-case GPU pilot và peak-memory telemetry của toàn run.

Nguyên nhân khác biệt lớn so với run `Q_G_CoT_A` cũ trên A100 80 GiB là sequence budget:

```text
Q_G_CoT_A LAW cũ           : max 1.344 token
Q_G_D1_D2_CoT_A LAW hiện tại: max 2.512 token
```

Với batch 4, số token tối đa mỗi micro-batch tăng từ 5.376 lên 10.048. Activation phụ thuộc mạnh vào batch length và attention backend; dataset có nhiều row hơn chủ yếu làm tăng thời gian train, không trực tiếp quyết định VRAM mỗi step.

`DataCollatorForLanguageModeling` dynamic-pad theo sample dài nhất trong batch. VRAM tensor vì vậy thay đổi theo batch, nhưng CUDA caching allocator thường giữ mức reserved tại high-water mark nên `nvidia-smi/nvitop` có thể đứng ở mức cao sau khi đã gặp batch dài.

W&B của run LAW lỗi còn cho thấy quanh step 3.000–4.000, train/eval loss tăng
đột ngột, gradient norm spike lớn rồi về 0. Đây là dấu hiệu phù hợp với numerical
hoặc optimization collapse; chỉ từ biểu đồ này chưa đủ kết luận distractor làm
dữ liệu xấu. Rerun vì vậy chuyển từ FP16 sang BF16 trên H200, hạ LR từ `3.6e-5`
xuống `2e-5`, giữ clipping 1.0 và tắt `logging_nan_inf_filter` để NaN/Inf không
bị che trong log.

### 0.8. Quy tắc điều chỉnh GPU cho scenario/domain tiếp theo

Trước mỗi full run mới:

1. Hoàn thành full token-length analysis và chốt `MAX_LENGTH` riêng cho domain/scenario.
2. Chạy smoke qua đúng luồng `DataFrame -> DatasetDict(train/test) -> tokenize -> collator`.
3. Chạy GPU pilot bằng batch chứa sample dài nhất hoặc worst-case length; không chỉ test vài row đầu.
4. Log tối thiểu:

   ```text
   model.config._attn_implementation
   model.get_memory_footprint()
   torch.cuda.memory_allocated()
   torch.cuda.memory_reserved()
   torch.cuda.max_memory_allocated()
   torch.cuda.max_memory_reserved()
   ```

5. Giữ SDPA/Flash-compatible attention nếu environment hỗ trợ và xác minh bằng log, không giả định.
6. Không tắt gradient checkpointing hoặc tăng batch chỉ dựa trên tổng VRAM danh nghĩa.
7. Nếu OOM, ưu tiên giảm micro-batch nhưng giữ effective batch để hạn chế confound:

   ```text
   batch 4, grad_acc 1 -> batch 2, grad_acc 2 -> batch 1, grad_acc 4
   ```

8. Nếu đổi effective batch, LR, precision, attention backend hoặc sampler, ghi rõ vào manifest và áp dụng nhất quán cho các arm cần so sánh.
9. Không ép cùng một `MAX_LENGTH` cho ba domain nếu phân phối prompt khác nhau. Fairness đến từ cùng quy tắc chọn ngưỡng và cùng training semantics, không phải từ một con số token tùy ý.
10. Báo cả examples, input tokens, optimizer steps, GPU-hours và peak VRAM; row count hoặc epoch đơn lẻ không đủ mô tả compute.

### 0.9. Engineering lessons đã đưa vào common script

- Không giữ toàn bộ cột prompt `instruct` trong Pandas; dựng prompt theo batch 256 để giảm RAM.
- Bỏ G/D1/D2 thành phần sau khi đã ghép context và không còn cần cho training.
- Tokenize dataset trước khi load model 8B; giải phóng raw dataset/DataFrame trước bước tiếp theo.
- `DatasetDict.column_names` là mapping theo split; phải tokenize từng split và truyền đúng `split_dataset.column_names` vào `remove_columns`.
- `--validate-only` phải đi qua đúng `split_dataset()` và tokenize cả train/test; test một `Dataset` đơn là chưa đủ coverage.
- Sau tối ưu, full CPU validation quan sát peak RSS khoảng 5,7 GiB cho LAW và 9,0 GiB cho WIKI.
- Validate-only không thay thế GPU pilot: nó kiểm tra schema/token/collator/config, không chứng minh model 8B sẽ fit VRAM.
- Eval chỉ cần `eval_loss` phải bật `prediction_loss_only`, tránh tích lũy logits kích thước sequence × vocabulary.
- Eval mỗi 1.000 step và save local mỗi 500 step giảm mạnh eval/upload overhead nhưng vẫn bảo đảm mọi eval step có checkpoint tương ứng.
- Không dùng `hub_strategy=every_save`; chỉ upload hai adapter bất biến sau khi full epoch hoàn tất.
- Hai thư mục artifact cuối có manifest riêng gồm role, global step, eval loss liên quan, recipe và SHA-256; script fail nếu `global_step != expected_total_steps` trước khi gọi bản cuối là `last-full-epoch`.

### 0.10. Quyết định benchmark-first và dual-checkpoint ngày 25/08/2026

Không generate toàn bộ dev set ở mỗi chu kỳ checkpoint vì chi phí inference sẽ kéo dài đáng kể full training. Policy mới cho mọi full run tiếp theo:

1. Trong lúc train chỉ log teacher-forced `eval_loss`, loss/gradient/learning rate, memory và checkpoint định kỳ; không chạy generation metrics mỗi 200 step.
2. Tắt `EarlyStoppingCallback`; mỗi scenario/domain phải chạy đủ epoch hoặc fixed update budget đã freeze.
3. Sau final optimizer step, lưu riêng hai adapter bất biến:

   ```text
   best-eval-loss     = checkpoint có eval_loss thấp nhất
   last-full-epoch    = weights ngay sau optimizer step cuối của full epoch
   ```

4. Việc lưu `last-full-epoch` phải diễn ra trước khi Trainer restore best weights. Không được để `load_best_model_at_end=True` khiến lệnh `save_model()` cuối ghi đè nhầm best thành last.
5. Hai adapter được push thành hai Hugging Face repo có hậu tố `-best-eval-loss` và `-last-full-epoch`; manifest ghi global step, best metric, recipe và checksum.
6. `best-eval-loss` chỉ là tên selection rule, không mặc định đồng nghĩa model QA tốt nhất. Hai phiên bản sẽ được benchmark và báo cáo song song sau training.
7. Không dùng kết quả trên sealed final test để chọn hậu nghiệm một phiên bản rồi chỉ báo cáo phiên bản thắng. Benchmark dev/calibration được dùng hoàn thiện parser/metric; final test dùng để báo cáo cả hai.

LAW full run đã chứng minh final-step guard và dual-upload hoạt động. Trước khi
đóng artifact ledger vẫn phải smoke-load từ Hub và xác nhận manifest/checksum:

- local rolling checkpoint resume được;
- best và last có checksum khác nhau khi weights khác nhau;
- load được cả hai revision từ Hub;
- `last-full-epoch` thực sự có `global_step == expected_total_steps`.

### 0.11. Work package song song: hoàn thiện benchmark suite

Canonical membership/provenance đã freeze, nên MEDICAL/WIKI có thể tiếp tục
train bằng recipe LAW trong khi benchmark evaluator được hoàn thiện song song:

1. chốt benchmark schema và provenance;
2. xây dev/calibration split và sealed final-test split cho LAW/WIKI/MEDICAL;
3. kiểm tra overlap với toàn bộ source/scenario training data;
4. chốt inference prompt, answer parser và deterministic decoding;
5. triển khai Vietnamese answer metrics, groundedness/faithfulness và RAFT robustness regimes;
6. calibration automated metrics bằng human labels, đặc biệt cho luật/y tế;
7. freeze `evaluation_protocol_v2` và test checksum;
8. pin/smoke-load hai LAW artifacts, sau đó áp dụng cùng artifact validation cho MEDICAL/WIKI.

### 0.12. Benchmark train/test split v1 — đã materialize và freeze membership

Ba source dataset ban đầu trên Hub chỉ có split `train`. Tuy nhiên ba baseline
`Q_G_CoT_A` trước đây đã materialize các dataset `golden_*` với split row-level
theo seed 17:

| Domain | Baseline train | Baseline holdout test |
|---|---:|---:|
| LAW | 90.000 | 4.786 |
| MEDICAL | 125.000 | 4.252 |
| WIKI | 150.000 | 4.308 |

Benchmark v1 phải lấy candidate từ các holdout này để tránh chọn lại đúng Q+G
đã dùng trong baseline train. Script thực thi là
`src/scripts/data_processing_benchmark_train_test_splits.py` và tạo ba repo
canonical, không gắn với riêng scenario D1/D2:

```text
strongpear/law_QA_with_context_95k_samples_benchmark_split_v1
strongpear/medical_QA_with_context_120k_samples_benchmark_split_v1
strongpear/wiki_QA_with_context_150k_samples_benchmark_split_v1
```

Mỗi repo là `DatasetDict(train, test)`, test mặc định 1.000 mẫu và chỉ có schema
canonical: `benchmark_id`, `source_row_id`, `domain`, `question`, `context`
(golden), `CoT`, `answer` cùng fingerprint/provenance. Output tuyệt đối không
chứa D1/D2, vì test set này phải dùng xuyên suốt mọi model/scenario. Bản
`_bge_m3` chỉ được dùng làm nguồn canonicalization vì đã có `source_row_id` và
Q/G/CoT/A tách cột; ba dataset đó không bị ghi đè.

Các chế độ benchmark là những **evaluation view** bất biến dựng trên cùng test
IDs, không phải các test set mới:

- closed-book: `Q`;
- oracle: `Q + G`;
- hard-noise: `Q + G + D1 + D2`;
- retrieved: `Q + top-k`;
- missing-gold/no-answer khi protocol yêu cầu.

Mọi view phải join bằng `benchmark_id` hoặc `source_row_id` và giữ nguyên
question/reference answer. `CoT` là reference để audit/phân tích, không đưa vào
input model khi benchmark answer generation. Mọi scenario training hiện tại và
tương lai phải lấy canonical `[train]` làm whitelist; scenario dataset chỉ bổ
sung field như D1/D2/retrieval metadata. Split `eval` dùng trong Trainer là dev
nội bộ lấy từ canonical train pool sau cleaning, không phải sealed benchmark
test.

Primary split unit là cặp normalized `Q+G`, không phải chỉ row index:

1. Q+G phải thuộc baseline `test` và không thuộc baseline `train`;
2. chọn deterministic bằng SHA-256 priority với seed `20260825`;
3. tối đa một selected QA trên mỗi normalized golden context;
4. xóa selected row và mọi exact duplicate Q+G khỏi output train;
5. pin revision đầu vào; manifest lưu `source_row_id`, SHA-256 của Q/G/full QA
   và checksum của toàn test set;
6. output Hub mặc định private và script từ chối ghi đè repo đã tồn tại.

Không tuyên bố ba baseline cũ document-disjoint: notebook cũ split theo row,
nên cùng question hoặc context có thể xuất hiện trong QA khác. Primary protocol
không purge toàn bộ document trùng vì sẽ thay đổi mạnh training budget và làm
so sánh với baseline cũ mất công bằng; thay vào đó bảo đảm Q+G identity không
leak và có thể xây thêm document-disjoint sensitivity benchmark riêng về sau.

Kết quả full dry-run primary ngày 25/08/2026:

| Domain | Q+G holdout candidates | Distinct-context test | Output train | Q+G duplicate loại thêm | Leakage audit |
|---|---:|---:|---:|---:|---|
| LAW | 4.378 | 1.000 | 94.279 | 1 | PASS |
| MEDICAL | 3.287 | 1.000 | 121.356 | 0 | PASS |
| WIKI | 4.120 | 1.000 | 146.507 | 0 | PASS |

**Trạng thái:** ba canonical DatasetDict đã push private và split v1 đã freeze
theo exact revision/checksum sau:

| Domain | Canonical revision | Test-set fingerprint SHA-256 |
|---|---|---|
| LAW | `b2455a28d66befa200ab4030440df1515d6e81e1` | `38b7384ed830f62fc8f4f5ffa6da49fd7eada21ee8c5f154bb3dcde7d356f547` |
| MEDICAL | `83aabb4edeab1122730579f5453597ec5bcf0bd8` | `6cdbdc40275ba2a17ad16862725bc232f78ddd446e0a5008553f46c88281900a` |
| WIKI | `f360e2fd772baa64cd11415c2317caabdfb41388` | `963e1689ee4a690561146f71a6b67673f38e7175276f95c24a2d78f9a7481e57` |

Freeze ở đây là freeze **dataset membership/provenance**; benchmark metrics,
prompt và inference protocol vẫn là work package kế tiếp chưa freeze.

Materialization regression test LAW đã pass đúng `94.279 train / 1.000 test`.
Lưu ý triển khai: `datasets.Dataset.from_generator` diễn giải mọi `list` trong
`gen_kwargs` là danh sách shard và sẽ gọi generator lặp lại. Index collection
phải truyền bằng `tuple`; runtime assertion bắt buộc đối chiếu số row dự kiến và
thực tế trước khi save/push để ngăn tạo dataset phình sai số lượng.

Real Hub alignment test cả ba domain đã pass: trainer giữ đúng
`94.279/95.280` LAW, `121.356/122.356` MEDICAL và `146.507/147.507` WIKI;
canonical test đều 1.000 row và không leakage. Canonical repo không chứa D1/D2,
vì vậy trainer vẫn phải join/whitelist scenario `_bge_m3`; không được dùng
canonical train đơn lẻ làm input cho scenario `Q+G+D1+D2`.

### 0.13. Scenario `S2-PMIX80-3DOCS` — LAW full run đã hoàn thành

Sau `S1-QG2H` (`P=100`), S2 đưa vào RAFT golden-mixture với `P=80` và được
train độc lập từ **cùng exact Llama 3.1 8B base**:

| Nhánh trong một dataset PMIX | Tỷ lệ | Input | Target |
|---|---:|---|---|
| Gold-present | 80% | `Q + G + D1 + D2` | cùng `CoT + Answer` |
| Gold-absent | 20% | `Q + D1 + D2 + D3` | cùng `CoT + Answer` |

Tên scenario chuẩn: `RAFT_PMIX_P80_3DOCS_CoT_A`; tên ngắn trong bảng kết quả:
`S2-PMIX80-3DOCS`. `P=80` là **replication-style default được đăng ký trước**,
không phải tuyên bố tối ưu cho tiếng Việt. Section 4.4 của paper RAFT cho thấy
tỷ lệ tối ưu thay đổi theo dataset. Sau khi P80 LAW hoàn thành, sweep
`P={60,40}` trên LAW đã được đăng ký làm trục nghiên cứu kế tiếp. `S1` hiện có
chính là control `P=100`, nên không cần train lại control chỉ để làm sweep.

#### Vì sao no-gold cần `D3`?

Current arm luôn có ba document slots: `G+D1+D2`. Công thức RAFT giữ tổng số
documents `k` ổn định: khi bỏ golden document phải bù bằng một distractor. Vì
vậy nhánh no-gold chính dùng `D1+D2+D3`, không dùng `D1+D2`. Nếu chỉ xóa G,
thí nghiệm đồng thời thay đổi `P`, số document, token length và mức noise;
contrast với P100 sẽ yếu hơn. `Q+D1+D2` có thể giữ làm ablation rẻ, không phải
main PMIX checkpoint.

#### Phase A — materialize dataset PMIX

1. Canonical `[train]` v1 tiếp tục là split authority; tuyệt đối không dùng
   1.000 sealed test rows để chọn P, mine D3 hoặc clean training data.
2. Tái sử dụng exact revision của ba feature store `_q_g_d1_d2_cot_a_bge_m3`
   cho `G/D1/D2` và provenance; không embed/mine lại hai distractor đã có.
3. Mine thêm `D3` bằng cùng `BAAI/bge-m3`, corpus và top-10 policy. Chọn
   candidate gần nhất còn lại sau khi loại G, D1, D2, near-duplicate, answer
   leakage và supporting evidence. Nếu rank gần nhất quá dài, chỉ được chọn
   candidate kế tiếp trong top-10 theo rule token-budget đã khai báo và phải
   lưu rank/score thật. Nếu không còn D3 hợp lệ trong top-10, gắn cờ
   `d3_unavailable`; chọn 20% no-gold deterministically trong tập D3-eligible
   thay vì chèn random negative hoặc silently mở rộng retrieval depth.
4. Gán `has_gold` bằng stable hash của `source_row_id`/`benchmark_id` với seed
   17. Mỗi QA chỉ sinh **một** training view: 80% gold-present hoặc 20%
   gold-absent. Không nối cả hai view làm dataset lớn hơn, nhờ đó giữ row count,
   epoch và optimizer-update budget gần P100.
5. Tái dùng deterministic document permutation. Với gold-present, vị trí G
   phải cân bằng; với gold-absent, hoán vị D1/D2/D3 nhưng vẫn lưu source rank.
6. Lưu tối thiểu `scenario`, `P`, `has_gold`, `document_count=3`, IDs/text/rank/
   score của G/D1/D2/D3, context order, source revision, builder version và
   seed. Hub repo đề xuất:

   ```text
   strongpear/{law|medical|wiki}_raft_pmix_p80_3docs_cot_a_bge_m3
   ```

7. Audit bắt buộc: tỷ lệ 80/20 theo row và domain; không trùng document; không
   sealed-test leakage; không false negative D3 trên stratified sample; mọi
   no-gold row thật sự không chứa G/supporting span; output row count không bị
   nhân đôi.

#### Phase B — target, length và training

- Để tái lập đúng phép biến đổi input của RAFT và cô lập tác động của `P`, main
  PMIX giữ nguyên `CoT + Answer` của cùng QA, kể cả no-gold rows. Không âm thầm
  rewrite target giữa hai arm.
- Không chèn câu “context không có giá trị”, không yêu cầu từ chối và không
  thêm marker `has_gold` vào prompt. Ở 20% no-gold, teacher-forced loss vẫn so
  với đáp án thật `A*`; chính tín hiệu này buộc model học/memorize tri thức miền
  thay vì chỉ sao chép distractor.
- Hệ quả cần ghi rõ: một số CoT gốc có thể quote/cite G dù G đã bị bỏ khỏi
  input. Builder phải gắn cờ `target_quote_absent_from_input`; benchmark phải
  đo unsupported citation/hallucination. Nếu muốn no-gold target không citation
  hoặc target “không đủ bằng chứng”, đó là scenario safety riêng, không gọi là
  main RAFT-PMIX.
- Dựng full prompt rồi tính lại histogram, Q1/median/Q3/IQR và `MAX_LENGTH`
  riêng cho từng domain. Ba document slots giống nhau không bảo đảm token
  distribution giống P100 vì D3 có thể dài hơn G.
- Reconstruct và ưu tiên dùng đúng train/eval IDs của S1. Nếu D3 làm một row
  không còn hợp lệ, phải ghi danh sách mismatch và lý do; không tự refill ngẫu
  nhiên mà không lưu provenance.
- Chạy `--validate-only`, worst-case GPU pilot và inference-format smoke test
  trước full run.
- Clone nguyên recipe `QG2H-QLoRA-v1`: exact base revision, QLoRA r64,
  BF16, right padding, full-sequence loss, effective batch 4, LR `2e-5`, một
  epoch, không early stopping, dual-save. Chỉ `MAX_LENGTH`/data size được tính
  lại; nếu phải đổi micro-batch vì VRAM thì giữ effective batch và ghi manifest.
- Train adapter mới từ base, **không** load/chồng adapter P100. Output vẫn gồm
  `best-eval-loss` và `last-full-epoch`.

Data-processing script dùng chung đã triển khai:

```text
src/scripts/raft_pmix_p80_3docs_cot_a/data_processing.py --domain {law|medical|wiki}
```

Training pipeline đã triển khai sau khi full dataset materialize/audit:

```text
src/scripts/training_raft_common.py                 # common xuyên scenario
src/scripts/raft_pmix_p80_3docs_cot_a/
  data_processing.py
  validate_datasets.py                             # full audit, streaming mặc định
  training_law.py
  training_medical.py
  training_wiki.py
```

Script pin exact revisions của source corpus, P100 feature store và canonical
benchmark split; chỉ mine D3, giữ nguyên CoT/answer và ghi `has_gold` làm
metadata audit nhưng không đưa vào `context`.

LAW smoke test thật ngày 26/08/2026:

- input scenario `95.280` row; align lấy 10 canonical-train rows;
- corpus smoke 64 unique contexts, exact `BAAI/bge-m3`, flat index;
- `10/10` rows có D3 hợp lệ trong top-10;
- output đúng `8 gold / 2 no-gold`, 3 documents mỗi row;
- hai no-gold rows không chứa G trong ba document và vẫn giữ nguyên đáp án thật;
- parquet `/tmp/law_raft_pmix_p80_smoke_fixed_v2.parquet` tạo thành công;
- full quality-only audit: `94.279 -> 94.219` eligible rows; loại 5 row có
  required field rỗng và 60 placeholder targets theo đúng normalizer của
  training common; planned split `75.375 gold / 18.844 no-gold`;
- quality cleaning diễn ra trước khi load BGE-M3; D3 chỉ retrieve cho
  deterministic 20% candidates thay vì cả dataset;
- corpus embeddings được cache kèm source/model/fingerprint metadata để rerun
  không phải encode lại corpus;
- unit tests PMIX `4/4` pass; toàn bộ PMIX + training regression `8/8` pass.

Full Hub audit và training preflight ngày 26/08/2026:

| Domain | Exact P80 revision | Rows / gold / no-gold | Normalized duplicate | MAX_LENGTH IQR | Train / eval sau IQR |
|---|---|---:|---:|---:|---:|
| LAW | `8dfb7ac428ebbf1c64efa41e740b76c1eabc2d8c` | 94.219 / 75.375 / 18.844 | 1.401 | 2.504 | 89.000 / 1.125 |
| MEDICAL | `4e8120a1d20ef76dab9d7855418ee5a9227dc1be` | 121.205 / 96.964 / 24.241 | 529 | 2.807 | 119.000 / 1.635 |
| WIKI | `241a6a34b1ad79389f234d6cee29c8e94abaf2af` | 145.757 / 116.606 / 29.151 | 0 | 2.845 | 144.000 / 1.745 |

Ba full audit đều `PASS`: schema/provenance đúng, exact 80/20, target mismatch
`0`, sealed-test leakage `0`, document composition và D3 metadata hợp lệ. Trainer
loại normalized duplicate trước IQR, shuffle ba document slots bằng seed 17 và
balance pool rồi stratify cả **train và eval split** về đúng 80/20 sau
dedup/IQR; chỉ loại thêm 170/40/4 excess rows ở LAW/MEDICAL/WIKI. Train composition lần lượt
là LAW `71.200/17.800`, MEDICAL `95.200/23.800`, WIKI `115.200/28.800`.
Ba full `--validate-only` đều qua canonical whitelist, tokenizer right-padding,
tokenization và collator. Toàn bộ unit/regression tests hiện `14/14` pass.
LAW giữ mặc định micro-batch `2`/GA `2`. Vì MAX_LENGTH của MEDICAL/WIKI dài
hơn và LAW micro2 từng gần lấp đầy H200, hai wrapper này mặc định micro-batch
`1`, eval batch `1`, GA `4`; effective batch vẫn là `4`, update steps và recipe
không đổi.

#### LAW full run ngày 27/08/2026

Run đại diện cho S2 đã hoàn thành bằng wrapper LAW và exact dataset revision đã
audit. Evidence cục bộ nằm tại
`src/screen_shot/raft_pmix_p80_3docs_cot_a/law/`.

| Thuộc tính | Kết quả đã xác minh |
|---|---|
| W&B run | `6xcalhz1` |
| Run name | `Llama3.1-8B-RAFT_PMIX_P80_3DOCS_CoT_A-LAW-Instruct-r64-full-epoch-bs2-ga2-bf16` |
| Tiến độ | `22.250/22.250` optimizer steps, epoch `1,0` |
| Runtime | khoảng `37.660 s` (`10:27:41`) |
| Throughput | `2,363` samples/s; `0,591` optimizer steps/s |
| Final train loss | `0,6528` |
| Best eval loss | `0,5685167313` tại step `22.000`, epoch `0,988764` |
| Last eval loss | `0,5685349107` tại step `22.250`, epoch `1,0` |
| Data/runtime | train `89.000`, eval `1.125`, `MAX_LENGTH=2.504`, micro-batch `2`, GA `2`, BF16 |

Train loss giảm trơn từ khoảng `0,85` về vùng `0,56`; eval loss giảm đều từ
khoảng `0,79` xuống `0,5685`. Không xuất hiện cú nhảy loss, NaN/Inf, early
stopping hoặc dấu hiệu collapse như LAW diagnostic cũ. `best` nằm rất gần cuối
epoch và chỉ hơn `last` khoảng `0,00001818`; vì vậy cả hai là candidate hợp lệ,
không được suy ra khác biệt downstream từ khoảng cách eval-loss này.

Hai artifact đã upload và pin độc lập:

| Variant | Hugging Face repo | Hub commit | Checkpoint | Adapter SHA-256 |
|---|---|---|---:|---|
| Best eval | `strongpear/Llama3.1-8B-RAFT_PMIX_P80_3DOCS_CoT_A-LAW-Instruct-r64-best-eval-loss` | `00920ad2c282e5e4f793fa00df43f914fc795652` | 22.000 | `9e88d4df4ff43f3449e32646a310f62183d32a565fba20392e19810f5bd55c81` |
| Last full epoch | `strongpear/Llama3.1-8B-RAFT_PMIX_P80_3DOCS_CoT_A-LAW-Instruct-r64-last-full-epoch` | `800e6308ce4a24a78b35ab6114d6ab8937c3eb91` | 22.250 | `83952ffe10dda67dfd0703d962eb2a2e1acee777a6d2784c9d6c8fa5e2be64cc` |

Manifest của cả hai pin cùng base
`meta-llama/Llama-3.1-8B@d04e592bb4f6aa9cfee91e2e20afa771667e1d4b`,
scenario dataset
`strongpear/law_raft_pmix_p80_3docs_cot_a_bge_m3@8dfb7ac428ebbf1c64efa41e740b76c1eabc2d8c`
và canonical split
`strongpear/law_QA_with_context_95k_samples_benchmark_split_v1@b2455a28d66befa200ab4030440df1515d6e81e1`.
Hai weight checksum khác nhau, xác nhận `best` và `last` không phải hai tên trỏ
đến cùng adapter.

Không so trực tiếp `0,56852` của S2 với `0,56649` của S1 để kết luận model nào
tốt hơn: eval S1 là P100 còn eval S2 được stratify 80/20 gold/no-gold, nên input
distribution khác nhau. Những con số này chỉ xác nhận tối ưu hóa ổn định; kết
luận chất lượng phải đến từ generation benchmark trên cùng frozen test IDs và
cùng test views.

#### Phase C — contrast và exit criteria

Primary contrast trên cùng benchmark IDs:

```text
S1-P100-3DOCS  vs  S2-PMIX80-3DOCS
```

Chấm riêng ít nhất bốn view: oracle `G`, hard-noise `G+2D`, missing-gold
`3D-only`, và retrieved top-k. Báo answer correctness cùng groundedness/
unsupported-answer rate, đặc biệt ở LAW/MEDICAL. Không dùng sealed test để
quyết định đổi P sau khi xem kết quả.

Trạng thái S2 hiện là **`LAW-PASS / CROSS-DOMAIN REPLICATION QUEUED`**. Điều
này cho phép tiếp tục phát triển scenario trên LAW, nhưng chưa đồng nghĩa ba
domain đã cho kết quả thực nghiệm giống nhau. MEDICAL/WIKI đã có dataset,
wrapper và preflight hoàn chỉnh; full run của hai domain được giữ trong hàng đợi
replication để chạy sau khi chốt family scenario đáng đầu tư. Benchmark hậu kỳ
vẫn phải dùng cả `best` và `last` trên cùng protocol.

---

### 0.14. Chính sách thực thi mới: depth-first trên LAW

Từ 27/08/2026, không đợi train đủ ba domain sau mỗi scenario. LAW là
**development domain đại diện** vì pipeline, config, artifact contract và lỗi
runtime đã được kiểm chứng sâu nhất. Mỗi scenario đi qua bốn mức trạng thái:

| Mức | Ý nghĩa |
|---|---|
| `DATA-READY` | Dataset full audit, canonical leakage=0, wrapper `--validate-only` pass |
| `LAW-PASS` | LAW full epoch; curve ổn định; dual-save; manifest/revision/checksum đã kiểm tra |
| `CROSS-DOMAIN-REPLICATED` | MEDICAL và WIKI cũng hoàn thành cùng protocol |
| `BENCHMARKED` | Best/last đã generation-benchmark trên frozen test views |

Quy tắc chuyển bước: đạt `LAW-PASS` là đủ để thiết kế và chạy scenario tiếp
theo trên LAW. MEDICAL/WIKI của scenario đó chuyển vào **replication queue**,
không bị hủy và không bị coi là đã đo. Trước khi viết kết luận xuyên ba miền,
mọi model được chọn làm headline/finalist phải được replicate trên MEDICAL và
WIKI hoặc luận văn phải giới hạn claim rõ ràng ở LAW.

Chính sách này đổi thứ tự chạy, không đổi fairness contract:

- mọi scenario bắt đầu từ cùng exact base, không nối adapter scenario trước;
- canonical train/test membership, seed, train size, effective batch và một
  epoch phải giữ cố định khi feasible;
- chỉ thay biến đang nghiên cứu; `MAX_LENGTH` vẫn tính lại theo IQR và GPU
  pilot vẫn bắt buộc;
- không dùng sealed test để chọn scenario/P. Nếu benchmark dùng để chọn, chỉ
  dùng dev/calibration đã tách riêng; sealed test chỉ chạy khi chốt finalist.

### 0.15. Scenario kế tiếp: `S3-PMIX60-3DOCS` trên LAW

Scenario tiếp theo được đăng ký trước là sweep `P=60`, vẫn giữ đúng ba document
slots và target gốc:

| Nhánh S3 | Tỷ lệ | Input | Target |
|---|---:|---|---|
| Gold-present | 60% | `Q + G + D1 + D2` | cùng `CoT + Answer` |
| Gold-absent | 40% | `Q + D1 + D2 + D3` | cùng `CoT + Answer` |

Tên chuẩn: `RAFT_PMIX_P60_3DOCS_CoT_A`; tên bảng:
`S3-PMIX60-3DOCS`. Model vẫn train độc lập từ exact Llama 3.1 8B base. Không
tiếp tục train adapter P80.

#### Vì sao chọn P60 trước khi tăng số distractor?

S1/P100 và S2/P80 đã tạo hai điểm đầu của cùng một trục can thiệp. Section 4.4
của paper RAFT cho thấy tỷ lệ tối ưu phụ thuộc dataset và có dataset đạt tốt ở
`P=60`, `P=40` hoặc `P=100`. Chạy P60 tiếp theo chỉ thay tỷ lệ gold-absent,
giữ số document, retriever, target và budget không đổi; vì vậy dễ quy nguyên
nhân hơn việc đồng thời đổi sang năm documents, bỏ CoT hoặc đổi negative type.
P60 là replication of method choice, không phải giả thuyết rằng 60% sẽ tối ưu
cho tiếng Việt.

#### Phase A — tổng quát hóa builder và materialize LAW P60

1. Refactor tên hard-code `P80` trong builder thành family
   `RAFT_PMIX_P{P}_3DOCS_CoT_A`; output mặc định của P60 là
   `strongpear/law_raft_pmix_p60_3docs_cot_a_bge_m3`.
2. Tổng quát `document_mode` trong common trainer từ
   `raft_pmix_p80_3docs` thành PMIX ba-docs dùng được với mọi
   `mix_gold_percent` hợp lệ; giữ regression test để P80/P100 không đổi hành vi.
3. Reuse exact G/D1/D2 feature-store, canonical train authority, BGE-M3 corpus
   embedding cache và seed 17. P60 cần mine D3 cho 40% row; không thể chỉ đổi
   `has_gold` trên dataset P80 vì 80% gold rows của P80 không materialize D3.
4. Dùng cùng stable priority để cohort no-gold của P80 là subset của cohort
   no-gold P60 khi D3 hợp lệ. Audit bắt buộc tập ID lồng nhau; nếu không đạt,
   lưu mismatch và nguyên nhân thay vì silently resample.
5. Mỗi QA vẫn chỉ có một view. Output phải đạt exact 60/40, ba documents/row,
   target mismatch=0, sealed-test leakage=0, không trùng G/D1/D2/D3 và đầy đủ
   retrieval rank/score/provenance.
6. Chạy sample smoke, full streaming audit và pin Hub revision trước khi mở
   training wrapper.

#### Phase B — training LAW P60

- Tính lại token histogram trên prompt sau dedup; chọn `MAX_LENGTH` bằng
  `Q3 + 1,5*IQR`. Không copy `2.504` từ P80 dù số slots giống nhau.
- Giữ train size `89.000`, min eval `1.000`, seed 17, exact base revision,
  QLoRA r64/alpha256/dropout0.1, BF16, right padding, full-sequence loss,
  LR `2e-5`, một epoch, không early stopping và dual-save best/last.
- Bắt đầu với micro-batch `2`, GA `2` trên H200 chỉ sau worst-case pilot. Nếu
  P60 có token profile/VRAM xấu hơn, chuyển micro-batch `1`, GA `4` để giữ
  effective batch `4`; ghi thay đổi vào manifest.
- Expected optimizer budget với 89.000 rows và effective batch 4 vẫn là
  `22.250` steps. Finite-loss guard, eval/save cadence và artifact manifest giữ
  nguyên recipe S2.

#### Implementation checkpoint data processing ngày 27/08/2026

Data builder P60 đã được triển khai và smoke-test bằng các file:

```text
src/scripts/data_processing_raft_pmix_3docs_common.py
src/scripts/raft_pmix_p80_3docs_cot_a/data_processing.py
src/scripts/raft_pmix_p60_3docs_cot_a/data_processing.py
```

Implementation chung tự sinh scenario/output theo P; wrapper P80 bị khóa ở 80
và wrapper P60 bị khóa ở 60 để tránh vô tình ghi sai dataset dưới tên scenario.
Default output P60 LAW là:

```text
strongpear/law_raft_pmix_p60_3docs_cot_a_bge_m3
```

Regression/unit tests `18/18 PASS`, gồm exact 60/40, original CoT/Answer không
đổi, D3/provenance chỉ hợp lệ ở no-gold, wrapper mismatch bị reject, P80 không
đổi naming/behavior và no-gold cohort P80 là strict subset của P60 với cùng
seed 17.

Smoke end-to-end dùng đúng cached Hub revisions và model `BAAI/bge-m3`:

- LAW source scenario `95.280 -> 94.279` canonical-train rows;
- quality cleaning `94.279 -> 94.219` eligible rows;
- smoke 10 QA, corpus 64 unique contexts, flat exact index;
- D3 tìm đủ `4/4`; output đúng `6 gold / 4 no-gold`;
- schema, 3-document composition, target flags, source/canonical revisions và
  no-gold không chứa G đều `PASS`;
- local evidence `/tmp/law_p60_smoke.parquet`.

Full materialization ban đầu đã push tại revision
`ccf963d9bebbf4b2d8730b2d56a9d71337d75b9c` và qua audit nội bộ P60, nhưng
cross-revision audit với P80 phát hiện HNSW rerun không cho D3 signature tuyệt
đối giống nhau trên cohort chung. Đây là evidence về output của hai run; HNSW
approximate index dựng lại là nguyên nhân có khả năng cao, chưa được tuyên bố là
nguyên nhân đã chứng minh.

Repair không retrieval lại được triển khai tại:

```text
src/scripts/raft_pmix_p60_3docs_cot_a/repair_from_p80.py
```

Script load exact P80 `8dfb7ac...` và P60 cũ `ccf963...`, không import/load
SentenceTransformer hoặc FAISS, rồi ghi đè đủ bốn D3 fields và rebuild
`context` cho toàn bộ `18.844` P80 no-gold IDs. Pre-repair audit tái lập:

| Chỉ số common P80/P60 no-gold | Số row |
|---|---:|
| Bất kỳ D3 signature khác | 105 |
| D3 text/score/corpus index khác | 47 |
| Retrieval rank khác | 79 |
| Chỉ khác retrieval rank | 58 |

Một lần validation trong coding session đã push lên cùng private repo trước khi
người dùng làm rõ rằng lần chạy cuối phải do người dùng thực hiện; Hub history
của revision cũ vẫn được giữ nguyên. Revision này là evidence hợp lệ cho audit
và preflight, nhưng chưa thay thế user-run revision cuối:

```text
strongpear/law_raft_pmix_p60_3docs_cot_a_bge_m3
revision e7f09e8d45b3ccbd31fb82017bff63b730ecc24a
```

Local audit trước push và remote audit sau khi reload exact validation revision
đều `PASS` với cùng kết quả:

```text
rows=94.219; gold=56.531; no_gold=37.688
target_mismatch=0; canonical_mismatch=0; sealed_test_leakage=0
invalid_documents=0; invalid_context=0; invalid_d3_metadata=0
answer_leakage=0; invalid_provenance=0
P80 common no-gold=18.844; additional P60-only no-gold=18.844
common D3 text/score/index/rank mismatch=0
normalized_duplicates=1.265  # trainer loại trước IQR, không phải audit failure
```

#### Training preflight LAW P60 ngày 27/08/2026

Common trainer đã tổng quát PMIX semantics thành `raft_pmix_3docs`, đồng thời
vẫn nhận legacy `raft_pmix_p80_3docs` để không đổi config/output P80. Wrapper
LAW P60 pin repaired revision tại:

```text
src/scripts/raft_pmix_p60_3docs_cot_a/training_law.py
```

Full `--validate-only` trên repaired Hub revision đã qua canonical whitelist,
token counting toàn prompt, right-padding tokenizer, collator và schedule:

| Chỉ số | LAW P60 |
|---|---:|
| Raw repaired / sau normalized dedup | 94.219 / 92.954 |
| Q1 / median / Q3 | 1.593 / 1.775 / 1.954 |
| IQR / upper fence / automatic `MAX_LENGTH` | 361 / 2.495,5 / **2.496** |
| Sau IQR / sau exact pool balance | 90.371 / 90.300 |
| Train gold / no-gold | 53.400 / 35.600 |
| Eval gold / no-gold | 780 / 520 |
| Train / eval / expected updates | 89.000 / 1.300 / 22.250 |

Evidence histogram/JSON nằm tại
`src/screen_shot/raft_pmix_p60_3docs_cot_a/law/data_stats/`. Không truyền
`--max-length`; con số `2.496` là kết quả tự động của repaired prompt P60.
Default runtime vẫn micro-batch/eval `2/2`, GA `2`, effective batch `4`.

Không thêm execution mode GPU riêng cho P60. Wrapper giữ đúng recipe P80 đã
chạy thành công: micro-batch/eval `2/2`, GA `2`, effective batch `4`; mode
`--validate-only` dừng trước bước load model/train. Sau khi người dùng tự chạy
repair/push lần cuối và pin exact SHA mới vào wrapper, lệnh full H200 là:

```bash
HF_TOKEN=... WANDB_API_KEY=... CUDA_VISIBLE_DEVICES=0 \
  uv run --frozen python \
  src/scripts/raft_pmix_p60_3docs_cot_a/training_law.py \
  --artifacts-dir src/screen_shot/raft_pmix_p60_3docs_cot_a/law/data_stats
```

Trạng thái S3 hiện tại là **`DATA-READY / USER FINAL REVISION PENDING`**. SHA
`e7f09e8...` là revision đã dùng để chứng minh repair/audit và preflight; nếu
người dùng tạo revision cuối mới thì phải thay pin này trước training. Chưa có
GPU training P60, W&B run hoặc model artifact nào được tuyên bố hoàn thành.

#### Phase C — audit kết quả và bước kế tiếp đã đăng ký

S3 đạt `LAW-PASS` khi full `22.250` steps, curve không collapse, hai adapter
được pin Hub commit/checksum và evidence được lưu dưới
`src/screen_shot/raft_pmix_p60_3docs_cot_a/law/`. Sau đó:

1. đưa MEDICAL/WIKI P60 vào replication queue;
2. tiếp tục `S4-PMIX40-3DOCS` trên LAW để hoàn tất sweep đăng ký trước
   `P={100,80,60,40}`;
3. chỉ sau P40 mới đổi trục sang số distractor/document slots hoặc no-CoT,
   tránh thay nhiều biến cùng lúc;
4. selection cuối cùng dựa trên benchmark chung, không dựa vào train/eval loss
   giữa các scenario có eval distribution khác nhau.

#### Implementation checkpoint S4 — LAW P40 ngày 27/08/2026

Trong khi LAW P60 đang chạy H200, pipeline kế tiếp đã được triển khai nhưng
chưa được ghi nhận là dataset/model hoàn thành:

```text
src/scripts/raft_pmix_p40_3docs_cot_a/data_processing.py
src/scripts/raft_pmix_p40_3docs_cot_a/training_law.py
```

P40 vẫn giữ đúng ba document slots và original target:

```text
40%: Q + G  + D1 + D2 -> original CoT + original Answer
60%: Q + D1 + D2 + D3 -> original CoT + original Answer
```

Không mine lại D3 cho cohort dùng chung. Builder pin repaired P60
`e7f09e8d45b3ccbd31fb82017bff63b730ecc24a` làm parent, copy nguyên
`distractor_3`, score, corpus index và retrieval rank của mọi P60 no-gold row;
BGE-M3 chỉ retrieve cohort P40-only. Với 94.219 LAW rows, contract trước full
run là:

| Thành phần | Số row |
|---|---:|
| P40 gold-present | 37.688 |
| P40 no-gold | 56.531 |
| No-gold kế thừa nguyên vẹn từ P60 | 37.688 |
| No-gold mới cần BGE-M3 retrieve | 18.843 |

Builder fail-closed nếu parent revision bị override, cohort/protected
Q/G/D1/D2/CoT/Answer lệch, common D3 lệch dù chỉ retrieval rank, output sai
40/60, answer leakage hoặc provenance sai. Sau push, script lấy exact 40-char
commit SHA, reload chính revision đó từ Hub và audit lại trước khi in training
gate.

Validation đã chạy tại thời điểm implement:

- `py_compile` và `git diff --check`: pass;
- full regression suite: **41/41 pass**;
- full Hub quality gate: 95.280 scenario -> 94.279 canonical train -> 94.219
  valid; planned 37.688 gold/56.531 no-gold; inherited 37.688 và additional
  18.843;
- BGE-M3 + FAISS end-to-end smoke 10 rows: 4 gold/6 no-gold, inherited 4,
  retrieved mới 2, common D3 text/score/index/rank mismatch=0;
- chính Parquet smoke đã qua P40 training `--validate-only`, gồm prompt,
  Llama-3.1 tokenizer right padding, tokenization và collator.

Full materialization LAW:

```bash
HF_TOKEN=... CUDA_VISIBLE_DEVICES=0 \
  uv run --frozen python \
  src/scripts/raft_pmix_p40_3docs_cot_a/data_processing.py \
  --domain law --device cuda --push-to-hub
```

Training wrapper cố ý để `DATASET_REVISION=None`, không đọc mutable Hub HEAD.
Sau khi full data processing in SHA và post-push audit pass, pin SHA vào wrapper
hoặc truyền `--dataset-revision <40-char-SHA>` để chạy full `--validate-only`.
Chỉ sau gate đó mới được chạy H200. Recipe mặc định vẫn micro/eval `2/2`, GA2,
effective batch4, 89.000 train rows, một full epoch, không early stopping và
dual-save best/last; `MAX_LENGTH` phải được tính lại từ full P40 prompt.

Trạng thái S4: **`IMPLEMENTED + REAL SMOKE PASS / FULL HUB DATASET PENDING`**.

---

## 1. Điều chỉnh quan trọng sau thông tin mới

### 1.1. Baseline ban đầu đã được xác nhận là `Q_G_CoT_A`

Ba model baseline ban đầu của LAW/MEDICAL/WIKI đã được xác nhận dùng:

```text
Question + Golden context -> CoT + Answer
```

Không gọi baseline này là “top-3 golden chunks”. `qa_len == 3` trong notebook là ba trường được parse `question/CoT/answer`, không phải ba chunks. Tên scenario chuẩn từ đây là `Q_G_CoT_A` hoặc `L0-QG`.

Stage kế tiếp đã materialize rõ ràng ba documents `G/D1/D2`, kèm retrieval metadata, nên tên chuẩn là `Q_G_D1_D2_CoT_A`.

### 1.2. Những gì đã làm vẫn được giữ nguyên

Không xóa hoặc thay thế:

- ba dataset SFT hiện có;
- ba adapter QLoRA luật/Wiki/y tế;
- ba retriever BGE-M3 theo miền;
- notebook, W&B run và Hugging Face revision;
- CoT/answer và các quote marker hiện có.

Ba adapter `Q_G_CoT_A` hiện tại được giữ làm baseline L0. Stage `Q_G_D1_D2_CoT_A` hiện train các adapter scenario riêng từ cùng Llama 3.1 8B base và cùng QLoRA recipe để so sánh công bằng; không load chồng LoRA baseline rồi gắn thêm LoRA mới.

Các phương án continuation từ L0 ở phần sau vẫn có thể dùng như optional experiment nếu ngân sách yêu cầu, nhưng không được mô tả là cách đã dùng cho stage hiện tại.

### 1.3. Critical path mới

Critical path thực tế hiện tại:

1. canonical train/sealed-test membership đã freeze; hoàn thiện và freeze
   benchmark prompt/parser/metrics bằng dev/calibration;
2. S1/P100 và S2/P80 đã `LAW-PASS`; giữ MEDICAL/WIKI của hai scenario trong
   replication queue theo chiến lược depth-first;
3. tổng quát builder/trainer, build/audit rồi train `S3-PMIX60-3DOCS` trên LAW;
4. sau S3 `LAW-PASS`, chạy `S4-PMIX40-3DOCS` trên LAW để đóng sweep P đã đăng ký;
5. hoàn thiện benchmark evaluator/protocol trên dev/calibration, sau đó
   benchmark P100/P80/P60/P40 bằng cùng test views; không chọn bằng eval loss;
6. chọn các finalist rồi replicate có ưu tiên trên MEDICAL/WIKI trước khi đưa ra
   claim xuyên domain;
7. top-k, gold-position và missing-gold lúc inference vẫn không cần checkpoint
   riêng.

---

## 2. Đối chiếu trạng thái hiện tại với RAFT

RAFT định nghĩa một mẫu huấn luyện gồm câu hỏi `Q`, một hoặc nhiều golden documents `D*`, các distractor `D_i`, và đáp án/rationale `A*`:

\[
P\%: Q + D^* + D_1 + \ldots + D_m \rightarrow A^*
\]

\[
(1-P)\%: Q + D_1 + \ldots + D_m \rightarrow A^*
\]

Paper cũng nhấn mạnh rationale có trích dẫn trực tiếp bằng chứng. Trong setup chính, tác giả thường dùng golden document cùng bốn distractors; paper đồng thời cho thấy `P` tối ưu phụ thuộc dataset, nên không được mặc định `P=80` là tối ưu cho mọi miền tiếng Việt.

### 2.1. Bảng gap

| Thành phần | Hiện có | Trạng thái | Việc cần làm |
|---|---|---|---|
| `Q + G -> CoT + answer` | Có adapter ở cả ba miền | Đã huấn luyện | Giữ làm `L0-QG` baseline |
| Golden + 2 hard distractors | Ba dataset scenario đã có | LAW full run đã pass; MEDICAL/WIKI pending | Giữ nguyên recipe LAW và hoàn tất đủ ba adapter `Q_G_D1_D2_CoT_A` |
| Retrieval provenance G/D1/D2 | Có model, score, rank, corpus index, top-k | Đã full audit stage hiện tại | Giữ manifest/revision; tiếp tục false-negative audit ở scenario mới |
| Distractor-only nhưng target vẫn là answer | Đã chốt thiết kế, chưa materialize | Chưa huấn luyện | `S2-PMIX80`: 20% `Q+D1+D2+D3`, giữ tổng ba document slots |
| DSF, Q → A không context | Chưa thấy | Chưa huấn luyện | Baseline nên có, ít nhất ở một miền |
| CoT có direct quote | Có trong nhiều sample | Chất lượng chưa audit | Kiểm tra quote thật sự nằm trong gold context |
| CoT vs no-CoT training | Chưa có đối chứng | Chưa thể kết luận | Chỉ làm nếu còn ngân sách |
| Số distractor lúc train | Đã có arm `0D` và đang làm `2H` | Chưa benchmark | So `L0-QG` với `Q_G_D1_D2_CoT_A`; chưa kết luận nhân quả trước matched eval |
| Top-k lúc inference | Chưa benchmark thật | Không cần fine-tune riêng | Chạy k = 1, 3, 5, 10 trên cùng model |
| Gold-position/noise/missing-gold | Chưa benchmark | Không cần fine-tune riêng | Stress test sau core benchmark |

### 2.2. Hai loại “kịch bản còn lại” phải tách riêng

**Kịch bản làm thay đổi dữ liệu training và cần checkpoint mới:**

- có/không distractor lúc train;
- tỷ lệ `P` có golden document;
- DSF không context;
- hard negative so với random negative;
- CoT so với direct answer;
- số distractor lúc train.

**Kịch bản chỉ thay đổi inference và không cần fine-tune lại:**

- top-k `1, 3, 5, 10`;
- retriever gốc/fine-tuned/BM25/hybrid;
- golden document đứng đầu/giữa/cuối;
- gold present/absent;
- random/hard/cross-domain noise;
- adapter đúng/sai miền;
- oracle context so với retrieved context.

Điểm phân biệt này giúp tránh tạo hàng chục checkpoint không cần thiết.

---

## 3. Định vị đề tài và câu hỏi nghiên cứu mới

### 3.1. Tên đề tài khuyến nghị

> **Thích nghi mô hình ngôn ngữ cho hệ thống RAG tiếng Việt đa miền theo hướng RAFT bằng QLoRA**

Tên an toàn hơn nếu không hoàn thành đủ `P`/distractor branches:

> **Nghiên cứu retrieval-aware fine-tuning cho RAG tiếng Việt trên các miền pháp luật, bách khoa và y tế**

Chỉ dùng cụm “tái lập RAFT” nếu có ít nhất một thí nghiệm từ exact base với đủ gold/distractor mixture và DSF được match budget. Khi mới có arm P=100 với hai hard distractors, dùng “RAFT-style” hoặc “theo hướng RAFT”.

### 3.2. Claim chính theo execution hiện tại

> Khi giữ cùng Llama 3.1 8B base, QLoRA architecture, target format và training semantics, việc thêm hai hard in-domain distractors vào prompt có cải thiện khả năng chọn đúng evidence và trả lời dưới imperfect retrieval so với baseline chỉ có golden context hay không?

Ba adapter `Q_G_CoT_A` cũ vẫn là baseline có giá trị. Ba adapter `Q_G_D1_D2_CoT_A` là scenario family độc lập từ cùng base; chênh lệch prompt length/compute phải được báo như một phần thiết kế, không được che giấu.

### 3.3. Research questions

- **RQ1 — Baseline:** `Q_G_CoT_A` đạt chất lượng nào với oracle/retrieved/noisy context trên ba domain?
- **RQ2 — Distractor training:** `Q_G_D1_D2_CoT_A` (P=100) có cải thiện so với `Q_G_CoT_A` khi cùng base và QLoRA recipe không?
- **RQ3 — Golden-mixture:** `RAFT-PMIX` có cải thiện độ bền khi gold bị thiếu so với `RAFT-P100` không?
- **RQ4 — End-to-end:** các thay đổi ở generator còn tạo lợi ích khi context đến từ retriever thực thay vì oracle hay không?
- **RQ5 — Multi-domain:** tác động có nhất quán trên luật, Wiki và y tế không?
- **RQ6 — Training/test mismatch:** model train với một số document cố định tổng quát tới top-k khác nhau ở inference đến mức nào?
- **RQ7 — Safety/grounding:** no-gold training theo RAFT làm tăng khả năng nhớ đúng hay làm tăng unsupported answer trên tài liệu mới, đặc biệt ở luật/y tế?

### 3.4. Các claim cần thí nghiệm riêng

- Muốn nói distractor là nguyên nhân cải thiện: cần `CONTROL-GOLD` so với `RAFT-P100`.
- Muốn nói tỷ lệ no-gold là nguyên nhân cải thiện: cần `RAFT-P100` so với `RAFT-PMIX`.
- Muốn nói CoT có tác dụng: cần model `RAFT-noCoT` được huấn luyện riêng.
- Muốn nói RAFT tốt hơn DSF đúng paper: cần DSF từ cùng exact base và matched budget.
- Muốn nói `P=80` tối ưu: cần sweep `P` trên dev; không được lấy kết quả paper làm kết quả tiếng Việt.
- Muốn nói số distractor tối ưu: cần nhiều checkpoint khác nhau; top-k inference sweep không chứng minh điều này.

---

## 4. Ma trận checkpoint đề xuất

### 4.1. Ký hiệu

- `G`: toàn bộ golden chunks cần thiết cho câu hỏi; có thể là một hoặc nhiều chunk.
- `H`: hard in-domain distractor lấy từ retriever nhưng đã loại false negative.
- `R`: random in-domain distractor.
- `K_train`: tổng số document/chunk đưa vào một mẫu training.
- `P`: tỷ lệ mẫu giữ `G` trong context.
- `L0`: exact revision của adapter hiện tại theo domain.

### 4.2. Các checkpoint

Ba checkpoint family trong execution path là các adapter độc lập từ cùng exact base:

| ID thực thi | Khởi tạo | Input training | Target | Trạng thái |
|---|---|---|---|---|
| `L0-QG` | Exact Llama 3.1 8B base | `Q + G` | CoT + answer | Ba domain đã có |
| `S1-QG2H` | Cùng exact Llama 3.1 8B base | `Q + G + D1 + D2`, P=100 | CoT + answer | LAW full run pass; MEDICAL/WIKI pending |
| `S2-PMIX80-3DOCS` | Cùng exact Llama 3.1 8B base | 80% `Q+G+D1+D2`; 20% `Q+D1+D2+D3` | Cùng CoT + answer | **LAW-PASS**; MEDICAL/WIKI replication queued |
| `S3-PMIX60-3DOCS` | Cùng exact Llama 3.1 8B base | 60% `Q+G+D1+D2`; 40% `Q+D1+D2+D3` | Cùng CoT + answer | **NEXT — LAW** |
| `S4-PMIX40-3DOCS` | Cùng exact Llama 3.1 8B base | 40% `Q+G+D1+D2`; 60% `Q+D1+D2+D3` | Cùng CoT + answer | Pre-registered sau S3 |

Bảng dưới là ma trận **nghiên cứu tiếp theo/optional continuation**. Chỉ coi một row là artifact thực khi đã được ghi ở Section 0:

| ID | Khởi tạo | Input training | Target | Vai trò | Mức ưu tiên |
|---|---|---|---|---|---|
| `L0-QG` | Exact base → adapter hiện có | `Q + G` | CoT + answer | Baseline đã có | Đã hoàn thành |
| `C1-GOLD` | Branch từ `L0` | `Q + G`, P=100, 0 distractor | Evidence rationale + answer | Matched continuation control | Bắt buộc |
| `S1-QG2H` | Exact base, current execution | `Q + G + 2H`, P=100 | CoT + answer | Hard-distractor arm hiện tại | LAW pass; hai domain pending |
| `R1-P100-H` | Branch từ `L0` nếu làm continuation study | `Q + G + H`, P=100 | Evidence rationale + answer | Optional matched continuation | Tùy ngân sách |
| `R2-PMIX-H` | Branch từ `L0` | P%: `Q+G+H`; (1-P)%: `Q+H`, giữ cùng tổng document slots | Answer/rationale hợp lệ | Optional continuation counterpart, khác S2 from-base | Tùy ngân sách |
| `DSF` | Exact base | `Q` | Cùng answer style, không quote context | Baseline paper RAFT | Khuyến nghị, ít nhất luật |
| `R2-noCoT` | Cùng parent như R2 | Như R2 | Direct answer | CoT ablation | Tùy chọn |
| `R2-RANDOM` | Cùng parent như R2 | G + random negatives | Như R2 | Hard-negative ablation | Tùy chọn |
| `ABSTAIN` | Branch riêng | Distractors/no evidence | “Không đủ bằng chứng” | Safety extension, không phải RAFT gốc | Tùy chọn |

### 4.3. Tại sao cần `C1-GOLD` thay vì chỉ so R2 với L0?

R2 được huấn luyện thêm nên nếu R2 tốt hơn L0, ta chưa biết lợi ích đến từ:

- recipe RAFT;
- chỉ đơn giản là nhiều gradient updates hơn;
- dữ liệu được làm sạch hơn;
- completion-only loss mới;
- context length mới.

Vì vậy `C1-GOLD` phải branch từ đúng L0, dùng đúng tập `qid`, target, seed policy, số optimizer update và checkpoint-selection rule như R2. Khác biệt chủ yếu là context recipe. So sánh headline là:

```text
R2-PMIX-H  vs  C1-GOLD
```

So sánh `R2` với `L0` vẫn được báo, nhưng chỉ là practical before/after, không phải bằng chứng nhân quả sạch.

### 4.4. Ba mức ngân sách

#### Mức 0 — Emergency deadline, ba adapter mới

Chỉ huấn luyện một `R2-PMIX-H` cho mỗi domain và so với L0. Đây là đường ngắn nhất để có một model chứa các thành phần distractor/no-gold còn thiếu.

Điều kiện để giảm confound tối đa:

- giữ nguyên target, full-sequence loss, template, QLoRA config và số mẫu như recipe cũ;
- dùng cùng QA IDs nếu khôi phục được;
- giữ tổng document slots/context length tương đương;
- không gọi chênh lệch R2–L0 là tác động nhân quả sạch, vì R2 nhận thêm updates và context builder đã thay đổi.

Claim hợp lệ ở Mức 0 là “RAFT-style model mới đạt kết quả X so với baseline checkpoint”; không được nói riêng distractor hay no-gold là nguyên nhân. Mức này chỉ nên dùng khi deadline/GPU không cho phép sáu continuation runs.

#### Mức A — Minimum defensible, sáu adapter mới

Mỗi domain huấn luyện:

1. `C1-GOLD`;
2. `R2-PMIX-H`.

Tổng cộng sáu continuation adapters. Thiết kế này trả lời được recipe RAFT tổng hợp có tốt hơn matched positive continuation hay không, nhưng không tách riêng đóng góp distractor và `P`.

#### Mức B — Khuyến nghị cho luận văn mạnh

Mỗi domain huấn luyện:

1. `C1-GOLD`;
2. `R1-P100-H`;
3. `R2-PMIX-H`.

Tổng cộng chín continuation adapters. Thêm một `DSF` trên miền pháp luật làm clean baseline, tổng mười adapter mới.

Ba contrast khi đó rất rõ:

```text
C1-GOLD    -> R1-P100-H : tác động của hard distractors
R1-P100-H  -> R2-PMIX-H : tác động của no-gold mixture
C1-GOLD    -> R2-PMIX-H : tác động tổng hợp của RAFT continuation
```

#### Mức C — Full ablation

Sau Mức B mới cân nhắc:

- DSF cho Wiki và y tế;
- sweep `P ∈ {40, 60, 80, 100}` trên một miền;
- số distractor `m ∈ {0, 1, 2, 4}`;
- hard/random negative;
- CoT/no-CoT;
- clean from-base replication cho một miền.

Không chạy Mức C trước khi Mức A có kết quả và pipeline benchmark đã ổn định.

### 4.5. Khuyến nghị thực tế

Chọn **Mức B** nếu còn đủ GPU cho khoảng 10 run có kiểm soát. Nếu thời gian hạn chế, hoàn thành Mức A trên cả ba miền rồi chỉ chạy `R1-P100-H` và `DSF` trên pháp luật. Đây là phương án cân bằng giữa đóng góp đa miền và phân tích nguyên nhân.

---

## 5. Quyết định về top-3, số gold và số distractor

### 5.1. Không cố định “ba golden chunks” cho mọi câu

Số golden chunks phải do qrels/evidence quyết định:

- single-hop có thể cần một `G`;
- câu danh sách hoặc tổng hợp có thể cần nhiều `G`;
- Hotpot-style có thể cần hai hoặc nhiều source.

Đưa ba chunks vào context không làm cả ba tự động trở thành golden. Một chunk chỉ là golden khi chứa supporting evidence đã được annotation.

### 5.2. Default RAFT-aligned

Nếu tài nguyên/context budget cho phép, cấu hình chính nên là:

- `K_train = 5` tổng passages;
- đưa tất cả required gold passages vào trước;
- điền hard distractors cho đủ `K_train`;
- randomize vị trí gold có cân bằng;
- `P=80` là replication-style default ban đầu, **không phải kết luận tối ưu**.

Lý do: paper chính thường dùng một golden document cùng bốn distractors. Tuy nhiên, cấu hình cuối phải qua dev feasibility vì context hiện tại có thể dài tới khoảng 1.024 token mỗi chunk.

### 5.3. Nếu deployment thực tế bị giới hạn top-3

Nếu deployment/evaluation protocol thực tế được chốt quanh top-3:

- dùng `K_train = 3` cho main deployment-matched arm;
- với câu có một gold: `1G + 2H`;
- với câu có hai gold: `2G + 1H`;
- với câu cần ba gold: `3G + 0H`, và không dùng mẫu đó để đo khả năng bỏ distractor;
- chạy một secondary RAFT-fidelity subset với `K_train = 5` nếu đủ GPU.

Không được cắt bỏ required evidence chỉ để ép đủ số distractor.

### 5.4. Context budget

Không tiếp tục dùng máy móc max length 1.280/1.344 cho dữ liệu nhiều document. Quyết định sau stage `Q_G_D1_D2_CoT_A`:

- đo trên prompt đầy đủ và chọn bằng IQR như Section 0.5;
- LAW/MEDICAL/WIKI có thể có `MAX_LENGTH` khác nhau vì phân phối dữ liệu khác nhau;
- chạy worst-case GPU pilot trước full run, không suy ra khả năng fit chỉ từ model size;
- nếu cần giảm micro-batch, bù gradient accumulation để giữ effective batch;
- structural chunks khoảng 384–512 tokens khi có thể;
- token-aware packing;
- document separator và stable ID `[D1]...[Dk]`;
- lưu `effective_k`, token mỗi document và truncation flag;
- tại **evaluation**, cùng một domain/contrast phải nhận cùng retrieved context và context budget; training budget có thể khác giữa scenario nhưng phải được chọn bằng cùng protocol và báo rõ.

Nếu sample bị truncate mất supporting span thì phải loại hoặc repack, không giữ như một training example hợp lệ.

---

## 6. Xây canonical dataset và các training view

### 6.1. Canonical schema

Tạo một bảng gốc bất biến cho mỗi domain:

```text
qid
domain
question
canonical_answer
rationale
gold_doc_ids
gold_chunk_ids
supporting_spans
source_doc_ids
source_version
legacy_context
legacy_context_hash
legacy_segment_count
legacy_relevance_status
candidate_hard_negative_ids
split
provenance
quality_flags
```

Không tạo ba dataset độc lập bằng các thao tác ngẫu nhiên khó truy vết. Từ canonical row, builder sinh các view `C1`, `R1`, `R2`, `DSF` bằng config và seed cố định.

### 6.2. Truy vết baseline golden context

Với mỗi mẫu được audit:

1. normalize Unicode/whitespace;
2. tìm exact/near match trong corpus;
3. map từng segment về `doc_id/chunk_id`;
4. kiểm tra supporting quote có nằm trong segment;
5. gán relevance `gold / partial / distractor / unknown`;
6. ghi số segment thực tế;
7. thống kê phần trăm 1G, 2G, 3G, G+D và unknown.

Audit tối thiểu 200 mẫu/domain. Nếu kết quả cho thấy builder nhất quán, có thể suy rộng với code; nếu không, phải map toàn bộ dataset hoặc chỉ dùng phần xác minh được cho continuation.

### 6.3. Hard-negative mining

Quy trình khuyến nghị:

1. query corpus bằng retriever theo miền, lấy top-50;
2. loại tất cả `gold_doc_ids/gold_chunk_ids`;
3. loại cùng source document nếu adjacent chunk có thể chứa evidence;
4. loại exact/near duplicate với gold;
5. loại candidate chứa supporting span hoặc canonical answer theo rule;
6. review một mẫu false-negative có phân tầng;
7. chọn negatives ở rank cao nhưng đã xác nhận không hỗ trợ answer;
8. materialize IDs; không mine lại online trong từng epoch.

Random negatives chỉ dùng cho ablation. Main RAFT branch ưu tiên hard in-domain distractors vì chúng gần với lỗi retrieval thực tế.

### 6.4. Sinh view deterministically

Ví dụ logic cho `R2-P80-H`:

```text
bucket = stable_hash(qid, scenario_seed) mod 100

if bucket < 80:
    context = all_required_gold + hard_negatives_until_K
    has_gold = true
else:
    context = hard_negatives_until_K
    has_gold = false

context_order = deterministic_balanced_permutation(qid, seed)
```

Lưu trực tiếp:

```text
scenario_id, has_gold, P, K_train, document_ids,
relevance_labels, gold_positions, context_token_count,
target_token_count, builder_version, seed
```

### 6.5. Target khi không có gold

RAFT gốc vẫn yêu cầu sinh `A*` trên các mẫu không có golden document, nhằm kết hợp khả năng nhớ tri thức với đọc context. Điều này khác hoàn toàn với abstention training.

Quy tắc target:

- có gold: rationale phải quote/cite evidence thật sự có trong input;
- main RAFT-PMIX from-base giữ nguyên target `A*`/CoT của cùng QA khi bỏ G để
  chỉ thay đổi input mixture. Nếu CoT quote G đã bị bỏ, phải gắn cờ đây là
  target citation không được support bởi input và đo rủi ro tương ứng; không
  được sửa target âm thầm rồi vẫn gọi là cùng một contrast;
- no-gold target được rewrite thành reasoning không citation là một ablation
  riêng và phải có scenario ID khác;
- abstention: nếu làm, phải là scenario riêng `ABSTAIN`, target nói không đủ bằng chứng;
- không trộn hai loại no-gold rồi cùng gọi là RAFT.

Đây là điểm đặc biệt quan trọng ở luật/y tế: `R2` có thể tăng memorization nhưng cũng có thể tăng false-answer khi tài liệu mới không chứa evidence. Phải đo riêng trên document-disjoint/no-answer test.

### 6.6. Split trước khi xây scenario

- Group theo source document/context family trước khi chia.
- Final test documents phải reserve trước continuation training.
- Không lấy split notebook hiện tại làm final test.
- Cùng một `qid` phải nằm cùng split ở mọi scenario.
- Các view khác nhau của cùng qid không được chia qua train/dev/test.
- Exact/near duplicate và semantic overlap phải được ghi cờ.

---

## 7. Protocol continuation QLoRA

### 7.0. Phân biệt current from-base protocol và optional continuation

Stage `Q_G_D1_D2_CoT_A` hiện tại **không** phải continuation từ adapter `Q_G_CoT_A`. Nó tạo adapter LoRA r64 mới từ cùng Llama 3.1 8B base, giữ training recipe gần notebook cũ và chỉ thay scenario dataset/prompt length. Đây là protocol phải dùng khi benchmark trực tiếp hai scenario hiện tại.

Các mục 7.1–7.6 mô tả một optional continuation study cho các nhánh `C1/R1/R2`. Không tự động áp dụng chúng vào artifact hiện tại và không gắn nhãn model hiện tại là continuation.

### 7.1. Parent checkpoint

Cho từng domain:

1. pin exact base revision;
2. pin exact `L0` adapter revision;
3. load adapter với `is_trainable=True`;
4. xác nhận không vô tình gắn thêm một LoRA rank-64 thứ hai;
5. smoke test output trước khi update;
6. save branch dưới repo/run ID mới; không push đè L0.

Tên gợi ý:

```text
Llama3.1-8B-{DOMAIN}-L0-legacy-r64
Llama3.1-8B-{DOMAIN}-C1-gold-cont-r64
Llama3.1-8B-{DOMAIN}-R1-p100-hard-cont-r64
Llama3.1-8B-{DOMAIN}-R2-p80-hard-cont-r64
```

### 7.2. Những thứ phải giống nhau giữa các branch

- parent revision;
- qid set và target answer;
- target formatting policy;
- tokenizer/chat template;
- adapter architecture;
- optimizer/scheduler;
- effective batch size;
- số optimizer updates;
- checkpoint cadence;
- dev set và selection rule;
- seed policy;
- output token budget.

`C1` có input ngắn hơn R1/R2 nên tổng input tokens/GPU time không thể giống hoàn toàn. Phải báo cả optimizer updates, training examples, input tokens và GPU-hours; không tuyên bố compute hoàn toàn bằng nhau.

### 7.3. Loss

Notebook cũ dùng causal-LM loss trên toàn bộ prompt. Các continuation branch nên dùng **completion-only loss** trên rationale/answer để không dành phần lớn loss cho việc học chép context dài.

Vì đây là thay đổi so với L0:

- áp dụng giống hệt cho C1/R1/R2;
- không dùng R2 vs L0 để quy toàn bộ cải thiện cho RAFT;
- ghi rõ methodological change trong luận văn;
- unit test mask để chắc chắn token answer không bị mask và context bị mask.

Nếu chọn Mức 0 để chỉ huấn luyện ba R2 và so trực tiếp với L0, phải giữ **full-sequence loss cũ**; không được vừa đổi context recipe vừa đổi loss rồi quy chênh lệch cho RAFT. Completion-only chỉ nên là primary protocol khi có C1 matched control chạy cùng code mới.

### 7.4. Progressive training thay vì full run ngay

Mỗi scenario đi qua ba gate:

1. **Smoke:** 100–500 mẫu, kiểm tra loss, masking, save/load, parser.
2. **Pilot:** khoảng 5k–10k mẫu hoặc một token budget tương đương; đánh giá dev oracle/hard-negative/missing-gold.
3. **Full continuation:** chỉ scale scenario vượt gate, ví dụ 20k–30k mẫu/domain hoặc token budget đã pre-register.

Số cuối phải quyết định sau khi đo throughput và learning curve. Không nhất thiết dùng toàn bộ 90k–150k mẫu lần nữa.

### 7.5. Hyperparameter policy

- Giữ LoRA rank/modules/quantization giống L0 để hạn chế confound.
- Continuation learning rate nên thấp hơn hoặc bằng mức cũ; chỉ thử một grid nhỏ trên dev, ví dụ hai mức, rồi freeze.
- Không grid-search riêng cho từng scenario trên sealed test.
- Fix max updates thay vì early-stop khác nhau tùy arm trong primary comparison.
- Chọn checkpoint bằng dev metric có ý nghĩa QA/grounding, không chỉ `eval_loss`.
- Nếu chỉ một seed ở Wiki/y tế, ghi limitation; ưu tiên ba seed cho primary pair ở domain phát triển.

### 7.6. Development-domain policy

Khuyến nghị dùng pháp luật làm development domain vì report, artifact audit và full run đầu tiên hiện tập trung nhiều nhất ở luật. Tuy nhiên:

- mọi prompt/hyperparameter được chọn trên law dev;
- sau đó freeze và chuyển nguyên config sang Wiki/y tế;
- không retune từng domain trên final test;
- báo rõ law là development domain để tránh tạo cảm giác ba replication độc lập hoàn toàn;
- không dùng việc MEDICAL/WIKI có phân phối token khác LAW để retune tùy ý: chỉ điều chỉnh `MAX_LENGTH` và micro-batch theo protocol tài nguyên đã chốt ở Section 0.5–0.8.

---

## 8. Benchmark suite: thiết kế trước, chạy generation sau fine-tuning

> **Scope override 05/09/2026:** protocol thực thi mới nhất nằm tại
> [KE_HOACH_BENCHMARK_7_KICH_BAN_RAFT_VI.md](KE_HOACH_BENCHMARK_7_KICH_BAN_RAFT_VI.md).
> Các ID `C1/R1/R2/DSF` bên dưới là phương án nghiên cứu lịch sử, không còn là
> training scenario phải triển khai ngoài scope bảy scenario S1–S7 đã khóa.

### 8.0. Execution policy

Benchmark được **thiết kế, kiểm thử và freeze trước** khi tiếp tục full training, nhưng model generation chỉ chạy **sau** khi mỗi run kết thúc. Không generate lại 200–1.000 câu ở mỗi checkpoint.

Mỗi full run chỉ đưa hai adapter vào generator benchmark:

```text
{scenario}-{domain}-best-eval-loss
{scenario}-{domain}-last-full-epoch
```

`eval_loss` trong training vẫn là full-sequence teacher-forced loss và chỉ dùng để giữ một candidate rẻ. Khả năng trả lời, lọc distractor và grounding được đo hậu kỳ bằng benchmark cố định. Hai candidate đều phải xuất hiện trong raw results; không bỏ candidate thua sau khi xem final test.

Benchmark suite phải có hai tầng tách biệt:

- **dev/calibration:** hoàn thiện normalization, parser, automated-judge thresholds và smoke inference; không dùng làm headline;
- **sealed final test:** chỉ mở sau khi protocol/model revisions đã freeze; dùng cho bảng kết quả luận văn.

### 8.1. Test regimes

Mỗi domain có ba lớp:

1. **In-corpus QA-disjoint:** câu hỏi mới nhưng cùng document collection; gần setting RAFT gốc.
2. **Document-disjoint/temporal:** document/revision chưa xuất hiện trong continuation data; test khả năng đọc tri thức mới.
3. **External benchmark:** UIT-ViQuAD/ViMedAQA/ALQAC hoặc nguồn phù hợp đã kiểm tra overlap/license.

Mục tiêu final test 500 câu/domain; tối thiểu 300 câu/domain nếu annotation hạn chế. Dev/calibration tối thiểu 100 câu/domain để đủ các answer type và context regimes; stress subset 100/domain có thể overlap dev nhưng không overlap final test.

### 8.2. Generator core matrix

| ID | Generator | Context | Mục đích |
|---|---|---|---|
| `B0` | Exact base | None | Base closed-book |
| `B1` | Exact base | Retrieved | Base + RAG |
| `L0-O` | Baseline `Q_G_CoT_A` adapter | Oracle gold | Baseline reader ceiling |
| `L0-R` | Baseline `Q_G_CoT_A` adapter | Retrieved | Hệ thống baseline |
| `S1-O` | Current `Q_G_D1_D2_CoT_A` adapter | Oracle `G + D1 + D2` | Current-stage ceiling |
| `S1-R` | Current `Q_G_D1_D2_CoT_A` adapter | Retrieved `1G + 2H` khi retriever hit gold | Current-stage system |
| `C1-O` | C1-GOLD | Oracle gold | Matched control reader |
| `C1-R` | C1-GOLD | Retrieved | Primary control |
| `R1-R` | R1-P100-H | Retrieved | Distractor-trained reader |
| `R2-O` | R2-PMIX-H | Oracle gold | RAFT reader ceiling |
| `R2-R` | R2-PMIX-H | Retrieved | Hệ thống đề xuất chính |
| `DSF-R` | DSF | Retrieved | Paper-style baseline nếu có |

**Đối chiếu của stage hiện tại:** `S1-R` so với `L0-R`; cùng base và training recipe nhưng khác prompt/context length, nên phải báo compute và token budget của từng arm.

**Primary contrast của full PMIX về sau:** `R2-R` so với `C1-R`.

**Component contrasts tùy chọn:** `R1-R` so với `C1-R`; `R2-R` so với `R1-R`.

**Practical improvement cuối cùng:** `R2-R` so với `L0-R`, nhưng ghi rõ extra-training confound.

Một checkpoint DSF được đánh giá cả `DSF closed-book` và `DSF + cùng retrieved context`; không cần huấn luyện hai DSF adapters riêng.

### 8.3. Retriever benchmark

Chạy độc lập:

- BM25;
- BGE-M3 gốc;
- BGE-M3 fine-tuned theo domain;
- BM25 + domain BGE bằng RRF;
- reranker là optional.

Metrics:

- Hit/Recall@1,3,5,10;
- MRR@10;
- nDCG@10;
- All-Support@k cho multi-hop;
- p50/p95 latency và index size.

Cache retrieved IDs/scores một lần. Mọi generator phải nhận cùng context cache trong paired comparison.

### 8.4. Inference robustness không cần checkpoint mới

Trên cùng stress subset, chạy:

- top-k `1, 3, 5, 10`;
- gold present/absent;
- gold position đầu/giữa/cuối;
- 0/20/40/60/80/100% noise theo fixed token budget;
- random/hard/cross-domain distractors;
- đúng/sai domain adapter;
- retriever base/domain/hybrid.

Đây là cách kiểm tra model có tổng quát từ `K_train` sang `K_test` hay không. Không fine-tune riêng một model cho mỗi top-k trừ khi thực hiện distractor-count training ablation ở Mức C.

### 8.5. Metrics generator/RAG

- chuẩn hóa Unicode NFC, lowercase, whitespace và punctuation nhưng giữ nguyên số, đơn vị, mã điều luật, tên thuốc;
- EM/normalized EM/token F1 cho short answer;
- accuracy cho yes/no và exact numeric/unit accuracy cho số, ngày, liều lượng;
- chrF++ và ROUGE-L cho abstractive answer;
- multilingual BERTScore với model/revision được pin, không dùng `BAAI/bge-m3` làm semantic judge chính vì model này đã tham gia chọn distractor;
- item-level precision/recall/F1 cho list;
- claim-level precision/recall/F1 cho long answer;
- supported-claim rate và hallucinated-claim rate;
- citation correctness/completeness;
- answerability/abstention F1;
- correctness và faithfulness human rubric;
- RAGAS/RAGChecker chỉ là lớp bổ sung đã calibrate với human;
- latency, VRAM, throughput và token/API cost.

Riêng luật/y tế phải báo:

- current-validity/citation error ở luật;
- unsupported clinical claim, unsafe personalized advice và failure-to-abstain ở y tế.

Không score toàn bộ CoT bằng EM/F1. Parser phải tách final answer sau marker `Câu trả lời:`; CoT chỉ được đánh giá riêng về claim support/grounding. Trước khi freeze metric, phân loại câu hỏi tối thiểu thành `yes-no`, `numeric/date/unit`, `entity/short`, `list` và `abstractive`; báo per-type và macro-average để một loại câu hỏi không chi phối domain.

### 8.5.1. Context regimes bắt buộc để đo đúng giá trị của distractor training

Trên cùng `qid` và cùng output budget, chạy paired inference:

```text
G only
G + D1 + D2
D1 + D2 only
retrieved top-k thực tế
```

Từ đó tính thêm:

- `noise_robustness_delta = score(G+D1+D2) - score(G)`;
- missing-gold false-answer/abstention rate;
- gold-position sensitivity;
- distractor-capture rate;
- faithfulness/hallucination conditioned on gold present/absent.

Đây là benchmark trực tiếp cho giả thuyết stage `Q_G_D1_D2_CoT_A`; chỉ nhìn một con `eval_loss` hoặc một context regime là không đủ.

### 8.6. Phân rã lỗi

- retrieval failure: gold không vào top-k;
- reading failure: gold có nhưng answer sai;
- distractor capture: answer theo hard negative;
- memorization conflict: parametric answer mâu thuẫn context;
- unsupported answer khi no-gold;
- stale legal/medical evidence;
- parser/format/citation failure.

Báo oracle gap và performance conditioned on retrieval success để tách retriever khỏi generator.

---

## 9. Kiểm định và tính công bằng

### 9.1. Pre-register trước sealed test

Ghi vào `evaluation_protocol_v2.yaml/md`:

- exact system IDs;
- primary contrast `R2-R vs C1-R`;
- primary outcome;
- test size/strata;
- exclusion rules;
- parent/model/data revisions;
- `P`, `K_train`, negative policy;
- prompt/decoding/context budget;
- statistical tests;
- rule xử lý failed generation.

### 9.2. Statistics

- paired cluster bootstrap 10.000 lần, cluster theo source document;
- 95% CI cho score và paired delta;
- McNemar cho correctness nhị phân khi phù hợp;
- paired permutation/Wilcoxon cho score liên tục/ordinal;
- Holm correction cho secondary comparisons;
- macro-average ba domain và per-domain result;
- báo effect size, không chỉ p-value.

### 9.3. Training randomness

Ưu tiên:

- ba seeds cho `C1` và `R2` trên development domain;
- một seed cho full transfer ở hai domain còn lại nếu GPU hạn chế;
- reliability generation subset cho backend/API không deterministic.

Không dùng item-level bootstrap để giả vờ đã đo uncertainty giữa các training seed; hai nguồn uncertainty phải báo riêng.

---

## 10. Các phase thực thi mới

### Checkpoint thực thi ngày 27/08/2026

| Work package | Status | Ghi chú |
|---|---|---|
| Xác nhận baseline `Q_G_CoT_A` | `DONE` | Q + golden context -> CoT + answer |
| Chốt ba source dataset | `DONE` | Dùng lại cho mọi scenario tiếp theo |
| Build `Q_G_D1_D2_CoT_A` | `DONE` | Ba dataset Hub đã materialize |
| Full schema/retrieval/token validation | `DONE` | Ba domain pass |
| LAW run đầu `Q_G_D1_D2_CoT_A` | `EARLY_STOPPED / DIAGNOSTIC` | 12.000/22.500 step; loss collapse; không phải full model |
| Preserve LAW diagnostic evidence | `DONE` | Giữ W&B và screenshot; không dùng checkpoint run lỗi làm model kết quả |
| Dual-save + stability recipe trong common script | `FROZEN — QG2H-QLoRA-v1` | Bỏ early stopping, BF16/BS2-GA2/LR2e-5, min eval 1.000, finite-loss guard; LAW full run đã xác nhận ổn định |
| Build benchmark train/test split v1 | `PUSHED / DATASET FROZEN` | 1.000 Q+G-disjoint test/domain; ba private revision/checksum đã pin |
| Xây benchmark metrics/protocol | `IN PROGRESS / KHÔNG CHẶN DEPTH-FIRST` | Freeze evaluator trên dev/calibration trước khi dùng benchmark để chọn finalist |
| Train LAW full epoch | `DONE — ARTIFACT PIN PENDING` | 22.250/22.250 step; best eval 0,56649; hai adapter đã upload; cần pin Hub SHA và smoke-load |
| Train MEDICAL full epoch S1 | `REPLICATION QUEUE` | Không chặn scenario kế tiếp; giữ exact recipe theo domain |
| Train WIKI full epoch S1 | `REPLICATION QUEUE` | Không chặn scenario kế tiếp; giữ exact recipe theo domain |
| Close S1 ở cấp ba domain | `PENDING CROSS-DOMAIN` | LAW-PASS; chỉ đóng cross-domain sau MEDICAL/WIKI và artifact audit |
| Scenario `S2-PMIX80-3DOCS` | **`LAW-PASS / REPLICATION QUEUED`** | LAW 22.250/22.250; W&B `6xcalhz1`; best `0,5685167`; hai artifact pin commit/checksum; MEDICAL/WIKI chờ replication |
| Scenario `S3-PMIX60-3DOCS` | **`DATA READY / LAW H200 RUN IN PROGRESS`** | Repaired Hub revision + full preflight pass; người dùng đang chạy full LAW P60 |
| Scenario `S4-PMIX40-3DOCS` | **`IMPLEMENTED + REAL SMOKE PASS / FULL HUB DATASET PENDING`** | Pin repaired P60 làm parent; chỉ retrieve 18.843 P40-only D3; 41/41 regression tests pass |

Các phase phía dưới vẫn là roadmap luận văn rộng hơn. Status trong bảng trên là nguồn sự thật cho công việc đã chạy.

### Phase 0 — Security và đóng băng artifact

**Thời lượng:** 0,5–1 ngày.  
**Công việc:**

- revoke/rotate toàn bộ Hugging Face token hiện nằm plaintext trong notebook;
- chuyển token mới sang secret/env;
- snapshot notebook, report, model/dataset/retriever revisions;
- tạo artifact ledger và checksum;
- đánh dấu các bảng benchmark cũ là `UNVERIFIED — DO NOT CITE`;
- không push đè ba adapter L0.

**Exit:** token cũ hết hiệu lực; L0 có exact revision/checksum và load được.

### Phase 1 — Baseline/context provenance audit

**Thời lượng:** 3–5 ngày.  
**Scenario-label status:** đã xác nhận baseline là `Q_G_CoT_A`; không còn gate `LEGACY_POS`/top-3.
**Công việc:**

- tìm notebook/script upstream đã tạo ba dataset `*_QA_with_context_*`;
- tìm corpus/index và mapping context → chunk;
- audit 200 samples/domain;
- đo evidence coverage, quote coverage, duplicates và provenance;
- xác nhận golden context thực sự hỗ trợ target và không leakage;
- sửa bug/schema và ghi `legacy_context_audit.csv`.

**Exit:** baseline tiếp tục mang nhãn `Q_G_CoT_A`; provenance/evidence audit đủ để mô tả nguồn dữ liệu và leakage limitation trong luận văn.

### Phase 2 — Chốt protocol, corpus và reserved split

**Thời lượng:** 1–2 tuần.  
**Công việc:**

- khôi phục/snapshot corpus ba miền;
- tạo stable doc/chunk IDs và qrels;
- reserve document-level test trước continuation;
- tạo 50 dev questions/domain;
- chốt Mức A hay B, P, K, context budget và compute cap;
- chốt RQ/hypothesis/primary contrast với giảng viên.

**Exit:** không có final-test document trong continuation pool; protocol v2 được freeze.

### Phase 2A — Xây và freeze benchmark suite — ưu tiên kế tiếp

**Thời lượng:** 2–3 tuần tùy mức annotation.

**Thứ tự thực thi:** làm trước khi tiếp tục LAW/MEDICAL/WIKI full training.

**Công việc:**

- xác định stable `qid/doc_id/chunk_id`, provenance và qrels;
- tạo dev/calibration và sealed final test theo document group;
- decontaminate với cả ba source dataset và mọi scenario dataset đã materialize;
- xây bốn context regimes `G`, `G+2D`, `2D-only`, retrieved top-k;
- freeze prompt inference không chứa reference CoT/answer;
- viết parser tách `Suy luận` và `Câu trả lời`;
- triển khai Vietnamese normalization và metric theo answer type;
- triển khai correctness, groundedness, faithfulness, distractor capture và abstention;
- human calibration cho automated metrics/judges;
- lưu `evaluation_protocol_v2.yaml/md`, benchmark manifest và sealed checksum.

**Exit:** benchmark code pass unit/smoke tests trên model nhỏ; dev usable; final-test checksum sealed; không còn quyết định metric chính dựa trên kết quả final model.

### Phase 2B — Benchmark acceptance cho L0 trước khi đốt GPU

**Thời lượng:** 2–3 ngày trên dev/pilot, không dùng sealed test.  
**Công việc:**

- chạy exact base và L0 với no-context, golden/oracle context và retrieved top-k;
- chạy L0 với one-gold + hard distractors và no-gold;
- kiểm tra parser, quote/citation, oracle correctness và unsupported-answer rate;
- xác nhận adapter thực sự được apply và retrieved cache hợp lệ.

**Gate:** nếu L0 không đọc được oracle context hoặc evaluator/prompt hỏng, sửa pipeline trước khi tạo R2. Không dùng fine-tuning mới để che lỗi benchmark.

### Phase 3 — Xây RAFT scenario builder

**Thời lượng:** 1 tuần.  
**Công việc:**

- canonical table;
- hard-negative retrieval cache;
- false-negative filter;
- deterministic `C1/R1/R2/DSF` views;
- balanced gold position;
- completion-only label mask;
- data unit tests và manifest.

**Exit:** 100 sampled rows/scenario/domain qua manual audit; mọi quote/citation hợp lệ.

### Phase 4 — Smoke và pilot continuation

**Thời lượng:** 1 tuần.  
**Công việc:**

- branch từ L0, không overwrite;
- 100–500-example smoke;
- 5k–10k pilot trên development domain;
- chỉ chạy generation smoke nhỏ sau mỗi pilot kết thúc, không generation evaluation ở mỗi checkpoint;
- so C1/R1/R2 trên dev oracle, hard-negative và missing-gold sau pilot;
- đo throughput/VRAM để chốt full token budget;
- kiểm tra catastrophic forgetting ở legacy dev subset.

**Exit:** save/load ổn định; loss mask đúng; R2 không sụp format; full run budget được duyệt.

### Phase 5 — Continuation training chính

**Thời lượng:** 2–3 tuần tùy GPU.  
**Mức A:** C1 + R2 × ba domain.  
**Mức B:** thêm R1 × ba domain và DSF-law.

**Công việc:**

- chạy config đã freeze;
- log W&B/run manifest;
- checkpoint theo update;
- không early stopping; chạy đủ fixed epoch/update budget;
- không generation eval theo từng checkpoint;
- lưu riêng `best-eval-loss` và `last-full-epoch`;
- inference smoke và benchmark hai version sau khi full run kết thúc;
- lưu input/output token và GPU-hours.

**Exit:** mọi adapter dự kiến load được; không có run nào thiếu revision/config/trainer state.

### Phase 6 — Final test set và human gold completion

**Thời lượng:** 2–3 tuần; work package này được kéo lên thực thi tại Phase 2A trước full training.

**Công việc:**

- hoàn tất tối thiểu 300, mục tiêu 500 questions/domain;
- evidence/provenance/answerability;
- double annotation và adjudication;
- decontamination với toàn bộ legacy + continuation data;
- sealed checksum.

**Exit:** test không được dùng tune hoặc chọn giữa best/last; gold evidence đầy đủ; agreement/error audit đạt ngưỡng.

### Phase 7 — Retrieval benchmark

**Thời lượng:** 3–5 ngày.  
**Công việc:** BM25/base BGE/domain BGE/hybrid, metrics và error analysis.  
**Exit:** retrieval cache immutable cho generator benchmark.

### Phase 8 — Generator và end-to-end benchmark

**Thời lượng:** 1–2 tuần.  
**Công việc:** chạy core matrix, model mở/API subset, human evaluation, efficiency.  
**Exit:** primary contrast hoàn tất; raw predictions và run manifest đủ để tái tính mọi bảng.

### Phase 9 — Robustness và ablation

**Thời lượng:** 1 tuần.  
**Công việc:** top-k, gold position, noise, missing-gold, cross-domain; R1/R2 component analysis.  
**Decision gate:** chỉ lúc này mới quyết định có cần Mức C hay không.

### Phase 10 — Optional clean replication

**Thời lượng:** 1–2 tuần nếu hội đồng yêu cầu.  
**Mục tiêu:** tách khỏi confound do branch từ L0.

Trên một domain đại diện, train từ exact base với cùng qids/token budget:

- DSF;
- positive-context control;
- RAFT-PMIX.

Đây là thí nghiệm cần thiết nếu muốn claim gần với “RAFT tốt hơn DSF” của paper. Nếu không làm, luận văn gọi kết quả chính là continuation study.

### Phase 11 — Viết luận văn và reproducibility

**Thời lượng:** viết song song từ tuần 1; 3–4 tuần revise cuối.  
**Công việc:** thesis 50–55 trang, table/figure sinh từ metrics, model/data cards, environment lock, slides/demo.  
**Exit:** không còn số giả/placeholder; mọi numerical claim truy ngược về run ID.

---

## 11. Timeline 12–14 tuần

| Tuần | Thực nghiệm | Viết luận văn song song |
|---|---|---|
| 0 | Security, artifact freeze | Xóa/đánh dấu kết quả chưa chạy |
| 1 | Audit baseline/context provenance | Chương 1, skeleton toàn luận văn |
| 2 | Corpus/qrels/reserved split | RAFT/QLoRA/RAG background |
| 3 | Canonical data + negative mining | Related work và research gap |
| 4 | Scenario builder + smoke | Chương dữ liệu/phương pháp |
| 5 | Pilot C1/R1/R2 | Experimental design |
| 6–7 | Mức A/B full continuation | Training artifact/config tables |
| 6–8 | Test annotation song song | Annotation/decontamination section |
| 8 | Retrieval benchmark | Retrieval results |
| 9–10 | Generator/end-to-end | Main results |
| 11 | Robustness/component ablation | Error analysis/discussion |
| 12 | Statistics/human evaluation | Limitations/ethics/conclusion |
| 13 | Optional clean replication hoặc buffer | Full scientific review |
| 14 | Reproduction run, slides, format | Final submission package |

Nếu chỉ làm Mức A và test 300/domain, có thể nén còn 10–12 tuần. Nếu làm Mức B, human expert review đầy đủ và clean replication, nên giữ 14 tuần.

---

## 12. Bố cục luận văn 50–55 trang

Số trang không tính bìa, mục lục, references và appendix.

### Chương 1 — Giới thiệu, 5 trang

- RAG tiếng Việt và imperfect retrieval.
- Vấn đề model chưa được huấn luyện để lọc evidence.
- Ba miền và mức rủi ro khác nhau.
- Research gap, RQ và đóng góp.

### Chương 2 — Cơ sở và related work, 9–10 trang

- RAG, retriever/reranker/generator.
- LoRA/QLoRA.
- RAFT: D*, distractor, P, CoT/direct quote, top-k generalization.
- DSF, RA-DIT, Self-RAG, Finetune-RAG.
- RAG evaluation, attribution và Vietnamese QA/IR.

### Chương 3 — Artifact ban đầu và forensic audit, 7–8 trang

- Ba corpus/dataset/checkpoint.
- Cấu hình L0 QLoRA.
- Kết quả audit golden-context baseline và provenance.
- Dữ liệu synthetic, duplicates, leakage và provenance.
- Tại sao `Q_G_CoT_A` là baseline và `Q_G_D1_D2_CoT_A` mới chỉ là arm P=100, chưa phải full RAFT.

### Chương 4 — Phương pháp RAFT-style và các training scenario, 9–10 trang

- Canonical schema và hard-negative mining.
- Baseline `Q_G_CoT_A`, stage `Q_G_D1_D2_CoT_A` và optional C1/R1/R2/DSF matrix.
- P/K/context budget.
- Full-sequence loss của stage hiện tại; completion-only chỉ là optional matched-control protocol.
- Test construction, metrics, statistical protocol.

### Chương 5 — Kết quả, 14–16 trang

- Retriever benchmark.
- Legacy vs matched control.
- C1 vs R1: distractor effect.
- R1 vs R2: no-gold mixture effect.
- Oracle vs retrieved/end-to-end.
- Top-k/noise/gold-position.
- Cross-domain, human evaluation, cost.
- Error decomposition và qualitative cases.

### Chương 6 — Thảo luận, hạn chế và tác động, 4–5 trang

- Continuation vs clean from-base RAFT.
- `P` và K không nhất thiết tối ưu cho mọi miền.
- Synthetic data/contamination/training randomness.
- Legal temporal validity, medical safety, copyright/privacy.
- Negative results và external validity.

### Chương 7 — Kết luận, 2–3 trang

- Trả lời từng RQ.
- Đóng góp được chứng minh.
- Future work: full P/K/CoT ablation, abstention-aware RAFT, reranker.

### Figures/tables bắt buộc

1. RAFT gốc và pipeline continuation của đề tài.
2. Audit result về baseline golden context và provenance.
3. Canonical dataset/scenario builder.
4. C1/R1/R2 causal contrast diagram.
5. Corpus/train/dev/test statistics.
6. Retriever table.
7. Main end-to-end table.
8. Oracle gap.
9. C1→R1→R2 component chart.
10. Top-k robustness curves.
11. Gold-position/noise curves.
12. Cross-domain heatmap.
13. Error decomposition.
14. Human agreement.
15. GPU/API cost table.

---

## 13. Repo/output cần xây

Artifact code đã có cho stage hiện tại:

```text
src/scripts/
  data_processing_benchmark_train_test_splits.py
  training_raft_common.py
  q_g_d1_d2_cot_a/
    data_processing_law.py
    data_processing_medical.py
    data_processing_wiki.py
    training_law.py
    training_medical.py
    training_wiki.py
  raft_pmix_p80_3docs_cot_a/
    data_processing.py
    validate_datasets.py
    training_law.py
    training_medical.py
    training_wiki.py
```

`training_raft_common.py` là nguồn implementation/config mặc định dùng xuyên
scenario. Domain files chỉ khai báo dataset, revision, train size, instruction
intro và override phụ thuộc VRAM. Khi sửa bug/config dùng chung phải cập nhật
common file và rerun `--validate-only` cho cả `DatasetDict(train/test)`, không
tạo bản copy logic bị drift.

Repo structure dưới đây là target dài hạn cho benchmark và luận văn:

```text
configs/
  artifacts.yaml
  training/
    c1_gold.yaml
    r1_p100_hard.yaml
    r2_p80_hard.yaml
    dsf.yaml
  retrieval/
  evaluation/
data/
  canonical/
  scenario_views/
  manifests/
  qrels/
  dev/
  test_private/
  retrieval_cache/
scripts/
  audit_legacy_context.py
  build_canonical.py
  mine_hard_negatives.py
  build_training_view.py
  validate_training_view.py
  train_continuation_qlora.py
  retrieve.py
  generate.py
  score.py
  bootstrap.py
  error_analysis.py
prompts/
results/
  raw/
  metrics/
  tables/
  figures/
  manifests/
docs/
  evaluation_protocol_v2.md
  annotation_guideline.md
  thesis/
```

Mỗi training run manifest cần có:

```text
run_id, scenario_id, domain, parent_model_revision,
parent_adapter_revision, dataset_revision, builder_revision,
P, K_train, negative_policy, max_length, target_loss_mask,
seed, optimizer, lr, max_updates, examples_seen,
input_tokens_seen, target_tokens_seen, GPU, GPU_hours,
selected_checkpoint, dev_metrics
```

---

## 14. Risk register cập nhật

| Rủi ro | Mức | Xử lý |
|---|---|---|
| Gọi nhầm `qa_len == 3` là ba golden chunks | Đã xử lý | Dùng nhãn chuẩn `Q_G_CoT_A`; lưu quyết định trong Section 0 |
| Không tìm thấy upstream builder/corpus mapping | Rất cao | Audit/match corpus; chỉ dùng phần verified; ghi limitation |
| So R2 với L0 bị extra-training confound | Rất cao | Bắt buộc C1 matched continuation |
| Hard negative thực ra chứa answer | Rất cao | Qrels/exact/semantic filter + manual audit |
| No-gold RAFT làm model hallucinate | Cao | Document-disjoint/no-answer benchmark; tách ABSTAIN scenario |
| Context nhiều docs bị truncate mất gold | Rất cao | Token-aware packing và supporting-span assertion |
| Copy `MAX_LENGTH` từ scenario/domain cũ | Rất cao | Full prompt token histogram + IQR riêng cho từng dataset |
| QLoRA 8B vẫn OOM vì prompt dài | Rất cao | Worst-case GPU pilot; giữ checkpointing; giảm micro-batch và bù grad accumulation |
| `max_memory` bị hiểu nhầm là training VRAM cap | Cao | Ghi rõ chỉ là weight-placement hint; log allocated/reserved/peak thực tế |
| Validate một `Dataset` nhưng train dùng `DatasetDict` | Cao | Validate đúng split path và tokenize riêng train/test |
| Chín/mười run vượt GPU budget | Cao | Mức A trước; pilot/gate; scale bằng token budget |
| Completion-only loss khác L0 | Trung bình | Áp dụng giống nhau C1/R1/R2; không causal-compare R2 với L0 |
| P=80 không phù hợp tiếng Việt | Trung bình | Gọi replication default; R1=P100 control; optional P sweep |
| Train/test document leakage | Rất cao | Reserve documents trước continuation, group split |
| Thiếu chuyên gia luật/y tế | Cao | Giảm n theo power; ưu tiên gold/primary pair; không thay bằng judge chưa calibrate |
| Token plaintext | Rất cao | Revoke/rotate trước mọi publish/run mới |
| Report cũ có kết quả chưa chạy | Rất cao | Xóa hoặc đổi thành planned/TBD; sinh bảng từ raw output |

---

## 15. Việc phải làm trong 14 ngày đầu

### Ngày 1

- Revoke/rotate token.
- Pin L0/base/retriever/dataset revisions.
- Mark benchmark report cũ unverified.

### Ngày 2–3

- Tìm upstream code/corpus/index.
- Audit 50 context/domain đầu tiên.
- Xác định separator và thử map context về chunk IDs.

### Ngày 4–5

- Mở rộng audit lên 200/domain.
- Kết luận `1G/3G/G+D/unknown` bằng số liệu.
- Viết `legacy_context_audit.md`.

### Ngày 6–7

- Chốt development domain.
- Chốt Mức A hoặc B, compute cap, `P`, `K_train` và max length pilot.
- Viết evaluation/training protocol v2.

### Ngày 8–9

- Tạo canonical schema và stable IDs.
- Reserve test documents.
- Tạo 50 dev questions/domain hoặc chọn pilot có evidence.

### Ngày 10–11

- Mine top-50 hard negatives.
- Viết false-negative filters.
- Audit 100 negative candidates/domain.

### Ngày 12

- Materialize C1/R1/R2 views.
- Unit test P, K, gold positions, quote coverage và no overlap.

### Ngày 13

- Smoke continuation 100–500 samples.
- Verify adapter branch, completion mask, save/load.

### Ngày 14

- Chạy dev mini-matrix.
- Đo GPU-hours và chốt full schedule.
- Không unseal final test.

---

## 16. Definition of Done

### 16.1. DoD riêng cho stage `Q_G_D1_D2_CoT_A`

- [x] Chốt ba source dataset bất biến.
- [x] Materialize ba dataset `*_q_g_d1_d2_cot_a_bge_m3`.
- [x] Full audit schema, retrieval integrity và target quality.
- [x] Chốt IQR `MAX_LENGTH` riêng cho LAW/MEDICAL/WIKI.
- [x] Đồng bộ right padding và QLoRA recipe qua ba domain.
- [x] Validate đúng `DatasetDict(train/test)` preprocessing path.
- [ ] Freeze benchmark dev/calibration, sealed test, metrics và inference protocol.
- [x] Tắt early stopping và no-GPU smoke-test dual save `best-eval-loss`/`last-full-epoch`.
- [ ] GPU smoke xác minh peak VRAM, resume checkpoint và load/push thật cả hai adapter.
- [x] Giữ W&B/screenshot LAW run lỗi làm diagnostic evidence; loại checkpoint khỏi candidate benchmark.
- [x] Script benchmark split và full dry-run 1.000 test/domain pass.
- [x] Push private ba canonical `*_benchmark_split_v1`, pin revisions và test-set checksums.
- [x] Canonical alignment + cleaning/IQR + split/tokenizer/collator validation pass trên cả ba Hub datasets.
- [x] Pin exact base-model/scenario/canonical revisions trong training wrappers; giữ tối thiểu 1.000 eval records.
- [ ] LAW full training kết thúc và adapter smoke test pass.
- [ ] MEDICAL full training kết thúc và adapter smoke test pass.
- [ ] WIKI full training kết thúc và adapter smoke test pass.
- [ ] Sáu Hugging Face revisions/artifacts (`best-eval-loss` + `last-full-epoch` × ba domain) và ba W&B full-run IDs được ghi lại.
- [ ] Cả best/last được benchmark và báo cáo; không chọn model hậu nghiệm bằng sealed test.
- [ ] Peak VRAM, runtime, GPU-hours và selected checkpoint của ba run được ghi vào manifest.
- [ ] Stage status đổi từ `PENDING` sang `COMPLETED`.

### 16.2. DoD toàn luận văn

Luận văn chỉ hoàn tất khi:

- [x] Đã xác nhận baseline là `Q_G_CoT_A`; không gọi `qa_len == 3` là ba golden chunks.
- [ ] L0 của ba domain được giữ nguyên, có revision/checksum.
- [ ] Có ít nhất C1 và R2 cho cả ba domain.
- [ ] C1/R2 cùng parent, qids, update budget và selection rule.
- [ ] Nếu claim distractor/no-gold riêng, có R1 tương ứng.
- [ ] Final test reserve trước continuation, document-level split và decontaminated.
- [ ] Hard negatives đã qua false-negative audit.
- [ ] Không sample nào truncate mất supporting evidence.
- [ ] Retrieval, oracle reader và end-to-end được đánh giá riêng.
- [ ] Primary result là R2-R vs C1-R với 95% CI.
- [ ] Có top-k, gold-position, missing-gold và noise stress test.
- [ ] Có in-corpus và document-disjoint result.
- [ ] Có human calibration cho luật/y tế.
- [ ] Mọi table/figure sinh từ raw result và run manifest.
- [ ] Không còn kết quả benchmark chưa thực nghiệm.
- [ ] Luận văn đạt khoảng 50–55 trang nội dung chính.
- [ ] Có limitations rõ về P=100 hard-distractor arm, optional continuation và full RAFT replication.
- [ ] Token đã revoke và notebook được làm sạch trước khi nộp/public.

---

## 17. Tài liệu nghiên cứu trọng tâm

- Zhang et al. [RAFT: Adapting Language Model to Domain Specific RAG](https://arxiv.org/abs/2403.10131), 2024.
- Dettmers et al. [QLoRA](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1feb87871436031bdc0f2beaa62a049b-Abstract.html), NeurIPS 2023.
- Lin et al. [RA-DIT](https://proceedings.iclr.cc/paper_files/paper/2024/hash/536d18fbb454f80221465f1a42c6f389-Abstract-Conference.html), ICLR 2024.
- Asai et al. [Self-RAG](https://arxiv.org/abs/2310.11511), ICLR 2024.
- Alghisi et al. [Should We Fine-Tune or RAG?](https://aclanthology.org/2024.inlg-main.15/), INLG 2024.
- Liu et al. [Lost in the Middle](https://aclanthology.org/2024.tacl-1.9/), TACL 2024.
- Es et al. [RAGAS](https://aclanthology.org/2024.eacl-demo.16/), EACL Demo 2024.
- Saad-Falcon et al. [ARES](https://aclanthology.org/2024.naacl-long.20/), NAACL 2024.
- Ru et al. [RAGChecker](https://proceedings.neurips.cc/paper_files/paper/2024/hash/27245589131d17368cccdfa990cbf16e-Abstract-Datasets_and_Benchmarks_Track.html), NeurIPS 2024.
- Nguyen et al. [UIT-ViQuAD](https://aclanthology.org/2020.coling-main.233/), COLING 2020.
- Tran et al. [ViMedAQA](https://aclanthology.org/2024.acl-srw.31/), ACL SRW 2024.
- [ALQAC](https://alqac.github.io/) cho legal QA tiếng Việt.

---

## 18. Kết luận thực thi

Ba adapter `Q_G_CoT_A` cũ là baseline cần giữ nguyên. Stage hiện tại tạo ba adapter `Q_G_D1_D2_CoT_A` độc lập từ cùng Llama 3.1 8B base, không tiếp tục train trên LoRA baseline:

```text
Llama 3.1 8B base -> Q_G_CoT_A adapter          (baseline L0)
                  -> Q_G_D1_D2_CoT_A adapter    (S1/P100; DONE 3 domains)
                  -> PMIX-P80-3DOCS adapter     (S2; DONE 3 domains)
                  -> PMIX-P60-3DOCS adapter     (S3; DONE 3 domains)
                  -> PMIX-P40-3DOCS adapter     (S4; LAW DONE, replication queued)
                  -> P100-5DOCS adapter         (S5; WIKI running)
                  -> PMIX-P80-5DOCS CoT+A       (S6; queued)
                  -> PMIX-P80-5DOCS Answer-only (S7; ablation riêng, queued)
```

Cách tổ chức này đáp ứng đồng thời ba mục tiêu:

1. giữ toàn bộ dataset và checkpoint đã tạo;
2. cô lập tác động của từng scenario tốt hơn so với chồng nhiều LoRA không kiểm soát;
3. có đối chứng đủ sạch để bảo vệ trước hội đồng.

Full run của S1, S2 và S3 đã hoàn thành trên cả ba domain; log đồng bộ trong
repo đều cho thấy epoch 1, final step và upload cả best/last. S4 hiện mới có LAW
hoàn tất. Queue do người dùng báo đã đi tới S5/WIKI; S5 LAW/MEDICAL tạm xem là
đã chạy nhưng còn thiếu evidence/revision trong repo. Không suy diễn chất lượng
từ việc run hoàn thành hoặc từ chênh lệch eval loss giữa các mixture.

Trục nghiên cứu kế tiếp là tỷ lệ gold-present: P100 → P80 → P60 → P40, luôn
giữ ba document slots, target, exact base và update budget. Generation benchmark
chỉ chạy hậu kỳ trên artifact, không chạy ở mỗi checkpoint, và eval loss giữa
các scenario không dùng để chọn winner vì eval mixture khác nhau. Sau khi đóng
sweep P trên LAW, benchmark chung mới quyết định finalist cần replicate ưu tiên
trên MEDICAL/WIKI. Nếu hard-distractor hoặc PMIX không tốt hơn control, đây vẫn
là kết quả khoa học hợp lệ về giới hạn của RAFT-style fine-tuning tiếng Việt.

---

## 19. Session handoff — copy sang phiên làm việc mới

```text
Tôi đang làm luận văn thạc sĩ về fine-tuning RAG/RAFT tiếng Việt trên ba domain LAW, WIKI và MEDICAL. Paper chính bắt buộc là paper/2403.10131v2.pdf. Roadmap/source of truth hiện tại là docs/KE_HOACH_HOAN_THANH_LUAN_VAN_RAFT_RAG_V2.md; hãy đọc Section 0, Section 8, Phase 2A và Definition of Done trước khi làm việc.

LATEST STATUS OVERRIDE 05/09/2026: phải đọc bảng "Tiến độ training theo scenario và domain" ở đầu tài liệu trước. L0 đã có 3 legacy model. S1-P100-3DOCS, S2-P80-3DOCS và S3-P60-3DOCS đã full-run xong cả LAW/MEDICAL/WIKI và đã đồng bộ screenshot. S4-P40-3DOCS đã xong LAW, MEDICAL/WIKI còn trong queue. Người dùng báo queue hiện đang chạy S5-P100-5DOCS trên WIKI; LAW/MEDICAL S5 được ghi user-reported DONE nhưng còn chờ đồng bộ screenshot, Hub revision và smoke-load. S6-P80-5DOCS-CoT-A và S7-P80-5DOCS-Answer-only đang queued. Không mở thêm training scenario ngoài S1–S7. S7 vẫn phải infer nhưng thuộc nhóm ablation S6-vs-S7 riêng, không gộp metric CoT với L0/S1–S6. Phase kế tiếp là evaluation theo docs/KE_HOACH_BENCHMARK_7_KICH_BAN_RAFT_VI.md. Golden benchmark strongpear/vi_raft_golden_benchmark_v1@8037679f6333fd7478e6ede0de95eb235b2634b1 đã được tạo từ ba canonical test revision, chia deterministic 200 calibration/800 final mỗi domain. LAW calibration V1-G vLLM pilot dùng src/benchmark/infer_law_calibration.py; lệnh nằm trong docs/LENH_CHAY_INFERENCE_BENCHMARK_RAFT.md. Mọi câu trạng thái cũ hơn ở phần còn lại của handoff chỉ là lịch sử kỹ thuật, không được dùng để hạ trạng thái trong bảng mới nhất.

Baseline đã xác nhận là Q + golden context -> CoT + Answer (`Q_G_CoT_A`), với ba LoRA Llama 3.1 8B hiện có. S1 là Q + G + D1 + D2 -> CoT + Answer (`Q_G_D1_D2_CoT_A`, P=100), dùng hard distractors do BAAI/bge-m3 retrieve top-10 rồi bỏ G. Ba scenario dataset S1 trên Hub đã build và full validation pass:
- strongpear/law_q_g_d1_d2_cot_a_bge_m3
- strongpear/medical_q_g_d1_d2_cot_a_bge_m3
- strongpear/wiki_q_g_d1_d2_cot_a_bge_m3

Ba source dataset bất biến cho mọi scenario sau là:
- strongpear/law_QA_with_context_95k_samples
- strongpear/medical_QA_with_context_120k_samples
- strongpear/wiki_QA_with_context_150k_samples

LAW S1 diagnostic cũ W&B fjz9kvew bị early stopping/collapse và chỉ giữ làm evidence. LAW S1 full run hợp lệ là rzji3u4k: 22.250/22.250 steps, best_eval_loss=0,56649, train_loss=0,6453; best/last đã upload. MEDICAL/WIKI S1 chưa full run.

Recipe `QG2H-QLoRA-v1` đã freeze sau LAW: exact meta-llama/Llama-3.1-8B revision d04e592..., QLoRA NF4 r64 alpha256 dropout0.1, BF16, right padding, full-sequence loss, micro-batch2/eval2/GA2, LR2e-5, paged_adamw_8bit, cosine+warmup100, clip1, 1 epoch, eval1000/save500/log10, không early stopping, dual-save best/last. MEDICAL/WIKI giữ nguyên config; chỉ data/prompt/MAX_LENGTH/split theo domain được khác. Nếu OOM thì batch1/GA4 để giữ effective batch4 và phải ghi manifest.

Canonical benchmark split v1 đã freeze 1.000 test rows/domain và trainer đã whitelist canonical train. Metrics/prompt/parser chưa freeze; không generation-evaluate trong training. MAX_LENGTH hiện tại: LAW2512, MEDICAL2812, WIKI2873; train/eval: 89.000/1.048, 119.000/1.609, 144.000/1.749. Mọi scenario mới phải tính lại IQR trên full prompt và GPU pilot.

S2 là `RAFT_PMIX_P80_3DOCS_CoT_A`, train adapter mới từ cùng exact base:
- 80%: Q+G+D1+D2 -> cùng CoT+Answer;
- 20%: Q+D1+D2+D3 -> cùng CoT+Answer.

Ba P80 dataset đã full-audit: LAW @ 8dfb7ac..., MEDICAL @ 4e8120a..., WIKI @ 241a6a3...; target mismatch=0 và sealed-test leakage=0. Common trainer là src/scripts/training_raft_common.py; wrapper nằm trong src/scripts/raft_pmix_p80_3docs_cot_a/. Sau dedup+IQR+balance: LAW MAX_LENGTH2504 train/eval 89.000/1.125; MEDICAL2807 119.000/1.635; WIKI2845 144.000/1.745.

LAW S2 đã full run thành công ngày 27/08/2026. W&B 6xcalhz1; 22.250/22.250 steps, epoch1, runtime khoảng10h27m, train_loss0,6528, best_eval_loss0,5685167313 tại step22.000, last_eval_loss0,5685349107 tại step22.250. Curves ổn định, không collapse. Best repo strongpear/Llama3.1-8B-RAFT_PMIX_P80_3DOCS_CoT_A-LAW-Instruct-r64-best-eval-loss @ 00920ad2c282e5e4f793fa00df43f914fc795652; last repo strongpear/Llama3.1-8B-RAFT_PMIX_P80_3DOCS_CoT_A-LAW-Instruct-r64-last-full-epoch @ 800e6308ce4a24a78b35ab6114d6ab8937c3eb91. Hai adapter checksum khác nhau. Evidence ở src/screen_shot/raft_pmix_p80_3docs_cot_a/law/.

Quyết định mới: đi depth-first trên LAW. Khi một scenario đạt LAW-PASS (full epoch ổn định, dual artifact, manifest/revision/checksum), được chuyển sang scenario kế tiếp. MEDICAL/WIKI chuyển vào replication queue, không chặn phát triển nhưng tuyệt đối chưa được gọi là kết quả đã đo. Finalist/claim xuyên domain sau này vẫn phải replicate.

Scenario đang ở gate H200 là S3 `RAFT_PMIX_P60_3DOCS_CoT_A` trên LAW:
- 60% Q+G+D1+D2 -> original CoT+Answer;
- 40% Q+D1+D2+D3 -> original CoT+Answer.

P60 materialization cũ @ ccf963d... có đúng 94.219 rows và 60/40 nhưng không được train vì 105/18.844 common P80 no-gold IDs khác ít nhất một D3 signature (47 khác text/score/index, 58 rank-only). Repair script src/scripts/raft_pmix_p60_3docs_cot_a/repair_from_p80.py copy bốn D3 fields từ exact P80 @ 8dfb7ac... cho đủ 18.844 common IDs, rebuild context và không load BGE-M3/FAISS. Validation revision e7f09e8d45b3ccbd31fb82017bff63b730ecc24a do coding session tạo trước khi người dùng làm rõ quyền chạy cuối; remote reload full audit PASS: 94.219 rows, 56.531 gold, 37.688 no-gold, P60-only no-gold 18.844, target/canonical/leakage/document/D3/provenance errors=0, common text/score/index/rank mismatch=0, normalized duplicate=1.265. Người dùng sẽ tự chạy repair/push cuối và pin SHA mới trước training.

Common trainer src/scripts/training_raft_common.py đã tổng quát mode `raft_pmix_3docs` nhưng giữ legacy P80 mode. LAW wrapper mới là src/scripts/raft_pmix_p60_3docs_cot_a/training_law.py và hiện pin validation revision repaired SHA; nếu user-run tạo SHA mới thì phải cập nhật pin trước training. Full real `--validate-only` PASS: dedup 92.954; Q1/median/Q3=1593/1775/1954; automatic MAX_LENGTH=2496; balanced pool=90.300; train=89.000 exact 53.400 gold/35.600 no-gold; eval=1.300 exact 780/520; effective batch4 và expected updates=22.250; tokenizer right-padding, collator và no-early-stopping/dual-save config pass. Unit/regression discovery hiện 31/31 PASS. Evidence ở src/screen_shot/raft_pmix_p60_3docs_cot_a/law/data_stats/.

Trạng thái S3 hiện là DATA READY / LAW H200 RUN IN PROGRESS theo cập nhật của người dùng. Run dùng exact repaired P60 revision, config P80-compatible mặc định micro2/eval2/GA2 từ exact base d04e592..., 89.000 rows/22.250 updates, không early stopping, dual-save best/last. Chưa đánh dấu LAW-PASS cho tới khi full epoch, W&B và hai artifact được audit.

S4 `RAFT_PMIX_P40_3DOCS_CoT_A` đã implement trong lúc chờ P60. P40 pin repaired P60 e7f09e8... làm parent: 37.688 common P60 no-gold IDs phải được copy nguyên bốn D3 fields; chỉ 18.843 P40-only IDs được BGE-M3 retrieve để đạt raw 37.688 gold/56.531 no-gold trên 94.219 rows. Data processing wrapper là src/scripts/raft_pmix_p40_3docs_cot_a/data_processing.py; training wrapper là src/scripts/raft_pmix_p40_3docs_cot_a/training_law.py. Full Hub quality gate, real BGE-M3/FAISS 10-row smoke, P40 training validate-only và 41/41 regression tests đã pass. Full P40 Hub dataset chưa chạy; training wrapper cố ý để DATASET_REVISION=None và bắt buộc pin/truyền exact 40-char SHA sau post-push reload audit. Không chọn winner bằng eval loss giữa các mixture.
```
