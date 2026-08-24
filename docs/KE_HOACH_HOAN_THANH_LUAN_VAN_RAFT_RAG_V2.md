# Kế hoạch V2 hoàn thành luận văn: fine-tuning RAG/RAFT tiếng Việt

**Phạm vi:** pháp luật, Wikipedia và y tế  
**Paper phương pháp chính:** [RAFT: Adapting Language Model to Domain Specific RAG](../paper/2403.10131v2.pdf)  
**Ngày cập nhật:** 18/08/2026  
**Lý do có V2:** xác nhận mới rằng các checkpoint hiện tại chỉ tương ứng với kịch bản huấn luyện ban đầu; các kịch bản RAFT còn lại chưa được fine-tune  
**Mục tiêu:** giữ nguyên ba checkpoint hiện có, tiếp tục huấn luyện các nhánh còn thiếu với đối chứng công bằng, sau đó benchmark và hoàn thành luận văn 50–55 trang

> Tài liệu này thay thế kế hoạch V1 làm roadmap thực thi chính. Kế hoạch V1 vẫn có thể dùng như tài liệu audit benchmark, nhưng khi hai tài liệu khác nhau thì ưu tiên V2.

---

## 1. Điều chỉnh quan trọng sau thông tin mới

### 1.1. Chưa thể gọi kịch bản hiện tại là “top-3 golden chunks”

Ba notebook huấn luyện hiện có chỉ đọc một cột `context` đã được tạo từ trước rồi ghép trực tiếp vào prompt:

```text
Ngữ cảnh: {data.context}
Câu hỏi: {data.question}
Suy luận: {data.CoT}
Câu trả lời: {data.answer}
```

Trong notebook không có:

- code truy xuất top-3;
- danh sách `chunk_ids`;
- ranh giới giữa các chunk;
- nhãn chunk nào là golden/chunk nào là distractor;
- score/rank của retriever;
- logic loại golden document theo tỷ lệ `P`.

Việc notebook lọc `qa_len == 3` chỉ có nghĩa dữ liệu sinh được parse thành ba thành phần `question, CoT, answer`; nó **không có nghĩa là ba chunk**.

Trong paper RAFT, “top-3” xuất hiện ở thí nghiệm kiểm tra độ bền với số tài liệu lúc inference. Nó khác với:

- số golden documents `D*`;
- số distractors lúc training;
- tỷ lệ `P%` mẫu có golden document.

Vì vậy, trước khi tìm lại được code/data-generation provenance, tên trung lập cho checkpoint hiện tại là:

> **`LEGACY_POS`: QLoRA được huấn luyện bằng một trường positive/golden-context đã ghép sẵn, chưa xác minh số chunk.**

Nếu Phase 1 chứng minh mỗi `context` đúng là ba golden chunks, ta đổi nhãn thành `3G+0D`. Nếu không chứng minh được, luận văn phải giữ tên `LEGACY_POS`; không suy đoán từ độ dài hay số đoạn xuống dòng.

### 1.2. Những gì đã làm vẫn được giữ nguyên

Không xóa hoặc thay thế:

- ba dataset SFT hiện có;
- ba adapter QLoRA luật/Wiki/y tế;
- ba retriever BGE-M3 theo miền;
- notebook, W&B run và Hugging Face revision;
- CoT/answer và các quote marker hiện có.

Ba adapter hiện tại trở thành **parent checkpoint và baseline L0**. Các adapter mới sẽ branch từ cùng parent để tránh phải huấn luyện lại toàn bộ 90k–150k mẫu từ đầu.

### 1.3. Critical path mới

Kế hoạch cũ đặt fine-tuning ngoài critical path. Với thông tin mới, critical path phải đổi thành:

1. truy vết chính xác kịch bản `LEGACY_POS`;
2. reserve test documents trước khi tạo dữ liệu continuation;
3. tạo các view huấn luyện có distractor/no-gold;
4. branch từ checkpoint hiện tại để huấn luyện matched control và RAFT continuation;
5. chỉ sau đó mới chạy benchmark headline;
6. các thí nghiệm top-k, gold-position và missing-gold lúc inference vẫn không cần tạo checkpoint riêng.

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
| Q + context + CoT + answer | Có ở cả ba miền | Đã huấn luyện | Giữ làm `LEGACY_POS` |
| Số/ranh giới golden chunks | Không có metadata trong notebook | Chưa xác minh | Khôi phục upstream builder/corpus mapping |
| Golden + distractors | Chưa thấy | Chưa huấn luyện | Tạo `RAFT-P100` và `RAFT-PMIX` |
| Distractor-only nhưng target vẫn là answer | Chưa thấy | Chưa huấn luyện | Tạo theo tỷ lệ `(1-P)` |
| DSF, Q → A không context | Chưa thấy | Chưa huấn luyện | Baseline nên có, ít nhất ở một miền |
| CoT có direct quote | Có trong nhiều sample | Chất lượng chưa audit | Kiểm tra quote thật sự nằm trong gold context |
| CoT vs no-CoT training | Chưa có đối chứng | Chưa thể kết luận | Chỉ làm nếu còn ngân sách |
| Số distractor lúc train | Chưa có đối chứng | Chưa thể kết luận | Tối thiểu đối chiếu 0D và hard-D |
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

Chỉ dùng cụm “tái lập RAFT” nếu có ít nhất một thí nghiệm từ exact base với RAFT và DSF được match budget. Nếu chỉ continuation từ adapter cũ, dùng “RAFT-style continuation” hoặc “theo hướng RAFT”.

### 3.2. Claim chính có thể bảo vệ mà vẫn tận dụng checkpoint cũ

> Bắt đầu từ cùng một adapter QLoRA đã học trên positive context, việc tiếp tục huấn luyện bằng dữ liệu có hard distractors và một tỷ lệ không chứa golden evidence có cải thiện khả năng sử dụng retrieved context và độ bền trước imperfect retrieval so với một nhánh continuation control có cùng dữ liệu câu hỏi, target và số update hay không?

Claim này không yêu cầu phủ nhận giá trị công việc cũ. Adapter hiện tại chính là điểm xuất phát chung của thí nghiệm.

### 3.3. Research questions

- **RQ1 — Legacy checkpoint:** `LEGACY_POS` thực sự được xây từ bao nhiêu chunk, có bao nhiêu evidence và có distractor hay không?
- **RQ2 — Distractor training:** `RAFT-P100` có cải thiện so với positive-only matched continuation khi cùng parent checkpoint và cùng update budget không?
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

| ID | Khởi tạo | Input training | Target | Vai trò | Mức ưu tiên |
|---|---|---|---|---|---|
| `L0-LEGACY` | Exact base → adapter hiện có | `Q + legacy_context` | CoT + answer | Artifact đã có | Đã hoàn thành |
| `C1-GOLD` | Branch từ `L0` | `Q + G`, P=100, 0 distractor | Evidence rationale + answer | Matched continuation control | Bắt buộc |
| `R1-P100-H` | Branch từ `L0` | `Q + G + H`, P=100 | Evidence rationale + answer | Tách tác dụng distractor | Khuyến nghị mạnh |
| `R2-PMIX-H` | Branch từ `L0` | P%: `Q+G+H`; (1-P)%: `Q+H` | Answer/rationale hợp lệ | Hệ thống RAFT-continuation chính | Bắt buộc |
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

Claim hợp lệ ở Mức 0 là “RAFT-style model mới đạt kết quả X so với legacy checkpoint”; không được nói riêng distractor hay no-gold là nguyên nhân. Mức này chỉ nên dùng khi deadline/GPU không cho phép sáu continuation runs.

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

### 5.3. Nếu hệ thống thực tế bị giới hạn top-3

Nếu Phase 1 xác nhận deployment và dữ liệu cũ thật sự thiết kế quanh top-3:

- dùng `K_train = 3` cho main deployment-matched arm;
- với câu có một gold: `1G + 2H`;
- với câu có hai gold: `2G + 1H`;
- với câu cần ba gold: `3G + 0H`, và không dùng mẫu đó để đo khả năng bỏ distractor;
- chạy một secondary RAFT-fidelity subset với `K_train = 5` nếu đủ GPU.

Không được cắt bỏ required evidence chỉ để ép đủ số distractor.

### 5.4. Context budget

Không tiếp tục dùng máy móc max length 1.280/1.344 cho dữ liệu nhiều document. Đề xuất:

- pilot ở 2.048 và 4.096 tokens;
- chọn một fixed input budget phù hợp GPU;
- structural chunks khoảng 384–512 tokens khi có thể;
- token-aware packing;
- document separator và stable ID `[D1]...[Dk]`;
- lưu `effective_k`, token mỗi document và truncation flag;
- cùng một budget cho các model trong benchmark.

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

### 6.2. Truy vết legacy context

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
- không có gold theo RAFT: không được tạo quote giả hoặc citation tới distractor; target có thể đưa reasoning ngắn và answer đã biết;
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

Khuyến nghị dùng pháp luật làm development domain vì report và artifact audit hiện tập trung nhiều nhất ở luật. Tuy nhiên:

- mọi prompt/hyperparameter được chọn trên law dev;
- sau đó freeze và chuyển nguyên config sang Wiki/y tế;
- không retune từng domain trên final test;
- báo rõ law là development domain để tránh tạo cảm giác ba replication độc lập hoàn toàn.

Nếu nguồn luật chưa khôi phục được nhưng Wiki corpus sẵn sàng trước, dùng Wiki làm engineering domain và freeze protocol trước khi chạy luật/y tế.

---

## 8. Test set và benchmark sau fine-tuning

### 8.1. Test regimes

Mỗi domain có ba lớp:

1. **In-corpus QA-disjoint:** câu hỏi mới nhưng cùng document collection; gần setting RAFT gốc.
2. **Document-disjoint/temporal:** document/revision chưa xuất hiện trong continuation data; test khả năng đọc tri thức mới.
3. **External benchmark:** UIT-ViQuAD/ViMedAQA/ALQAC hoặc nguồn phù hợp đã kiểm tra overlap/license.

Mục tiêu 500 câu/domain; tối thiểu 300 câu/domain nếu annotation hạn chế. Có 50 dev questions/domain và stress subset 100/domain.

### 8.2. Generator core matrix

| ID | Generator | Context | Mục đích |
|---|---|---|---|
| `B0` | Exact base | None | Base closed-book |
| `B1` | Exact base | Retrieved | Base + RAG |
| `L0-O` | Legacy adapter | Oracle gold | Legacy reader |
| `L0-R` | Legacy adapter | Retrieved | Hệ thống trước continuation |
| `C1-O` | C1-GOLD | Oracle gold | Matched control reader |
| `C1-R` | C1-GOLD | Retrieved | Primary control |
| `R1-R` | R1-P100-H | Retrieved | Distractor-trained reader |
| `R2-O` | R2-PMIX-H | Oracle gold | RAFT reader ceiling |
| `R2-R` | R2-PMIX-H | Retrieved | Hệ thống đề xuất chính |
| `DSF-R` | DSF | Retrieved | Paper-style baseline nếu có |

**Primary contrast:** `R2-R` so với `C1-R`.  
**Component contrasts:** `R1-R` so với `C1-R`; `R2-R` so với `R1-R`.  
**Practical improvement:** `R2-R` so với `L0-R`, nhưng ghi rõ extra-training confound.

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

- EM/normalized EM/token F1 cho short answer;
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

### Phase 1 — Forensic audit “top-3/golden context”

**Thời lượng:** 3–5 ngày.  
**Công việc:**

- tìm notebook/script upstream đã tạo ba dataset `*_QA_with_context_*`;
- tìm corpus/index và mapping context → chunk;
- audit 200 samples/domain;
- đo số segment, số gold, số distractor, quote coverage;
- xác định “top-3” là training retrieval, inference retrieval hay chỉ là nhớ nhầm;
- sửa bug/schema và ghi `legacy_context_audit.csv`.

**Decision gate:**

- chứng minh được ba golden chunks → đổi L0 thành `3G+0D`;
- chứng minh được một gold context → `1G+0D`;
- phát hiện mixture → ghi phân phối chính xác;
- không khôi phục được → giữ `LEGACY_POS-OPAQUE`, không claim số chunk.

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

### Phase 2B — Benchmark acceptance cho L0 trước khi đốt GPU

**Thời lượng:** 2–3 ngày trên dev/pilot, không dùng sealed test.  
**Công việc:**

- chạy exact base và L0 với no-context, legacy/oracle context và retrieved top-3;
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
- so C1/R1/R2 trên dev oracle, hard-negative và missing-gold;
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
- dev selection theo rule;
- inference smoke sau từng checkpoint;
- lưu input/output token và GPU-hours.

**Exit:** mọi adapter dự kiến load được; không có run nào thiếu revision/config/trainer state.

### Phase 6 — Final test set và human gold completion

**Thời lượng:** 2–3 tuần, chạy song song Phase 3–5.  
**Công việc:**

- hoàn tất tối thiểu 300, mục tiêu 500 questions/domain;
- evidence/provenance/answerability;
- double annotation và adjudication;
- decontamination với toàn bộ legacy + continuation data;
- sealed checksum.

**Exit:** test không được dùng tune; gold evidence đầy đủ; agreement/error audit đạt ngưỡng.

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
| 1 | Audit top-3/context provenance | Chương 1, skeleton toàn luận văn |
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
- Kết quả audit legacy context/top-3.
- Dữ liệu synthetic, duplicates, leakage và provenance.
- Tại sao L0 là parent checkpoint chứ chưa phải full RAFT.

### Chương 4 — Phương pháp continuation RAFT, 9–10 trang

- Canonical schema và hard-negative mining.
- C1/R1/R2/DSF matrix.
- P/K/context budget.
- Completion-only loss và branch fairness.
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
2. Forensic result về legacy context.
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
| Nhớ nhầm top-3 thành ba golden chunks | Rất cao | Forensic gate; dùng `LEGACY_POS` tới khi có bằng chứng |
| Không tìm thấy upstream builder/corpus mapping | Rất cao | Audit/match corpus; chỉ dùng phần verified; ghi limitation |
| So R2 với L0 bị extra-training confound | Rất cao | Bắt buộc C1 matched continuation |
| Hard negative thực ra chứa answer | Rất cao | Qrels/exact/semantic filter + manual audit |
| No-gold RAFT làm model hallucinate | Cao | Document-disjoint/no-answer benchmark; tách ABSTAIN scenario |
| Context nhiều docs bị truncate mất gold | Rất cao | Token-aware packing và supporting-span assertion |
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

Luận văn chỉ hoàn tất khi:

- [ ] Đã xác minh hoặc trung thực gắn nhãn unknown cho legacy context/top-3.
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
- [ ] Có limitations rõ về continuation vs full RAFT replication.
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

Thông tin mới không có nghĩa ba adapter cũ vô dụng. Ngược lại, thiết kế hợp lý nhất là biến chúng thành một **điểm phân nhánh chung**:

```text
                         -> C1-GOLD matched control
L0 legacy checkpoint ---|-> R1-P100 + hard distractors
                         -> R2-PMIX + hard distractors
```

Cách này đáp ứng đồng thời ba mục tiêu:

1. không fine-tune lại toàn bộ từ đầu;
2. hoàn thành các thành phần RAFT còn thiếu;
3. có đối chứng đủ sạch để bảo vệ trước hội đồng.

Ưu tiên ngay là xác minh “top-3” thay vì xây kế hoạch dựa trên ký ức chưa chắc chắn. Sau gate đó, hoàn thành Mức A trước, Mức B nếu đủ tài nguyên, rồi benchmark trên test độc lập. Nếu kết quả không tốt hơn control, đây vẫn là một kết quả khoa học hợp lệ về giới hạn của positive-only pre-adaptation và RAFT continuation trên ba miền tiếng Việt.
