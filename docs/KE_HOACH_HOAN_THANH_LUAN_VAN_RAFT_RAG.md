# Kế hoạch hoàn thành luận văn thạc sĩ về fine-tuning cho RAG tiếng Việt

> **Lưu ý:** kế hoạch này đã được thay thế bởi [Kế hoạch V2](./KE_HOACH_HOAN_THANH_LUAN_VAN_RAFT_RAG_V2.md) sau khi xác nhận các scenario fine-tuning RAFT còn lại chưa được thực hiện. Giữ file này như bản audit benchmark ban đầu; dùng V2 làm roadmap thực thi.

**Phạm vi:** pháp luật, Wikipedia và y tế  
**Điểm xuất phát:** ba bộ dữ liệu SFT, ba adapter QLoRA cho Llama-3.1-8B và ba retriever BGE-M3 đã có  
**Paper phương pháp chính:** [RAFT: Adapting Language Model to Domain Specific RAG](../paper/2403.10131v2.pdf) — Zhang et al., arXiv:2403.10131v2  
**Ngày rà soát kế hoạch:** 18/08/2026  
**Mục tiêu đầu ra:** benchmark có thể kiểm chứng, source code tái lập được và luận văn khoảng 50–55 trang nội dung chính

---

## 1. Kết luận điều hành

Hướng đi hợp lý nhất là **không fine-tune lại từ đầu**. Toàn bộ dataset, adapter và retriever hiện có cần được đóng băng thành `artifact-v1`, kiểm định khả năng load/inference, sau đó dùng chính chúng cho một benchmark có kiểm soát trên ba miền.

Lộ trình ưu tiên là:

1. Thu hồi credential bị lộ và đóng băng artifact hiện có.
2. Xác minh checkpoint, dataset revision, prompt và log huấn luyện; không mặc định notebook đã chạy đủ chỉ dựa vào cell output.
3. Chốt câu hỏi nghiên cứu và cách gọi phương pháp trung thực.
4. Xây final test set độc lập ở mức tài liệu, không dùng random split QA hiện tại làm test chính.
5. Benchmark riêng retriever, generator với oracle context và end-to-end RAG.
6. Chạy các stress test không cần huấn luyện lại: top-k, distractor, missing-gold, vị trí gold, adapter đúng/sai miền.
7. Phân tích thống kê, phân tích lỗi, chi phí và rủi ro theo miền.
8. Viết luận văn song song với thực nghiệm; mọi bảng số liệu phải sinh từ raw output, tuyệt đối không điền số ước lượng.

### Quyết định phương pháp quan trọng

Ba notebook hiện tại huấn luyện với một `context` chứa đáp án, câu hỏi, CoT và câu trả lời. Không có code tạo distractor, không có tỷ lệ mẫu chỉ chứa distractor và không có top-k context trong training. Do đó, nếu audit dữ liệu trên Hub không phát hiện thêm trường bị ẩn, cách gọi chính xác là:

> **Retrieval-aware SFT kiểu `D*`-only, lấy cảm hứng từ RAFT, được thực hiện bằng QLoRA cho ba miền tiếng Việt.**

Không nên gọi đây là “tái lập đầy đủ RAFT”. RAFT gốc huấn luyện với:

\[
P\%: Q + D^* + D_1 + \ldots + D_k \rightarrow A^*
\]

và:

\[
(1-P)\%: Q + D_1 + \ldots + D_k \rightarrow A^*
\]

trong đó `D*` là tài liệu vàng và `D_i` là distractor. Việc định vị đúng không làm mất giá trị adapter hiện có; ngược lại, nó tạo ra một câu hỏi thực nghiệm có ý nghĩa: **một adapter chỉ học với golden context chịu imperfect retrieval tốt đến đâu?**

### Tên đề tài nên dùng

Tên an toàn và sát artifact hiện tại:

> **Nghiên cứu tinh chỉnh mô hình sinh trong hệ thống RAG cho ba miền tiếng Việt bằng QLoRA**

Tên nhấn mạnh nguồn cảm hứng RAFT:

> **Thích nghi mô hình ngôn ngữ cho RAG đặc thù miền tiếng Việt theo hướng RAFT**

Chỉ dùng tên “RAFT cho tiếng Việt” theo nghĩa tái lập đầy đủ nếu sau này có thêm đối chứng được huấn luyện với distractor và tỷ lệ `P`.

---

## 2. Audit hiện trạng và artifact cần giữ lại

### 2.1. Dataset và generator adapter

| Miền | Dataset đầu vào | Số mẫu cuối | Split hiện có | Golden dataset/revision ghi trong notebook | Adapter cần giữ |
|---|---|---:|---:|---|---|
| Pháp luật | `strongpear/law_QA_with_context_95k_samples` | 94.786 | 90.000 train / 4.786 validation | `strongpear/golden_law_QA_with_context_95k_samples`, commit `26e9f81029b3e2c9919df91b0011c32edd8343fa` | `strongpear/Llama3.1-8B-QA_CoT-LAW-Instruct-r64` |
| Wikipedia | `strongpear/wiki_QA_with_context_150k_samples` | 154.308 | 150.000 train / 4.308 validation | `strongpear/golden_wiki_QA_with_context_150k_samples`, commit `fe31b39df52c634bcaa374985513cdc08a6a1449` | `strongpear/Llama3.1-8B-QA_CoT-WIKI-Instruct-r64` |
| Y tế | `strongpear/medical_QA_with_context_120k_samples` | 129.252 | 125.000 train / 4.252 validation | `strongpear/golden_medical_QA_with_context_120k_samples`, commit `21bb928b61b2895c39dcdbbaa0e070eab5a873d0` | `strongpear/Llama3.1-8B-QA_CoT-MEDICAL-Instruct-r64` |

Lưu ý:

- Split có tên `test` trong notebook thực chất đã được dùng làm `eval_dataset` và `load_best_model_at_end`; phải gọi là **validation**, không phải final test.
- Split được tạo sau khi sinh QA và shuffle theo hàng. Một context Wiki đã xuất hiện ở ít nhất ba hàng khác nhau trong notebook review. Vì vậy, nhiều QA từ cùng context có thể nằm ở cả train và validation.
- Dataset y tế mang tên `120k` nhưng notebook thực tế dùng 125.000 mẫu train.
- Schema hiện có là `context, question, CoT, answer, instruct, max_length`; thiếu `document_id`, `chunk_id`, source URL, source version và teacher-generation metadata.

### 2.2. Cấu hình QLoRA hiện có

Ba domain cùng dùng:

- Base model: `meta-llama/Llama-3.1-8B`, là **base model**, không phải bản `Instruct`.
- Base weights được load 4-bit NF4, double quantization, compute dtype BF16.
- LoRA rank `64`, alpha `256`, dropout `0.1`, bias `none`.
- Target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.
- Khoảng 167,8 triệu tham số trainable, tương đương 2,0465% tổng tham số.
- Optimizer `paged_adamw_8bit`, learning rate `3.6e-5`, cosine schedule, warmup 100, weight decay 0,01.
- Batch size 4, gradient accumulation 1, cấu hình 1 epoch.
- Max length: 1.344 token cho luật/y tế và 1.280 token cho Wiki.
- `DataCollatorForLanguageModeling(mlm=False)` tính loss trên toàn bộ chuỗi, không chỉ phần answer.

Do base được lượng tử hóa 4-bit rồi huấn luyện LoRA, thuật ngữ đúng là **QLoRA**. Eval loss không được dùng làm bằng chứng cho chất lượng QA vì loss đang bao gồm cả instruction, context và question dài.

### 2.3. Retriever có thể tái sử dụng

| Miền | Retriever | Train/validation theo model card | Cấu hình công khai |
|---|---|---:|---|
| Pháp luật | `strongpear/M3-retriever-LAW` | 89.100 / 900 | BAAI/bge-m3, MultipleNegativesRankingLoss, vector 1.024 chiều, CLS pooling, cosine |
| Wikipedia | `strongpear/M3-retriever-Wiki` | 148.500 / 1.500 | Như trên |
| Y tế | `strongpear/M3-retriever-MEDICAL` | 123.750 / 1.250 | Như trên |

Corpus Wiki công khai `strongpear/wiki_context_chunking` có khoảng 1,55 triệu hàng với `title`, `url`, `text` và có thể dùng lại. Workspace chưa có corpus/index tương ứng cho luật và y tế, code xây index, Qdrant snapshot hay mapping ID.

Report hiện tại nói retriever luật dùng 125.000 mẫu, triplet loss và ba epoch. Model card công khai lại ghi 89.100 mẫu train, 900 validation và `MultipleNegativesRankingLoss`. Bất nhất này phải được giải quyết bằng artifact/log thực, không được chọn số thuận tiện hơn.

### 2.4. Notebook và log nên giữ

- `src/LAW_Training Llama3.1_90k_samples.ipynb`
- `src/WIKI_Training Llama3.1_150k_samples.ipynb`
- `src/MEDICAL_Training Llama3.1_120k_samples.ipynb`
- `src/Training Llama3.1 for labeling.ipynb`
- `notebooks/0. Review Past Experiment.ipynb`
- W&B runs: luật `o40ferbc`, y tế `op5bj5re`, Wiki `v42x2t3h`, label generator `jfqjm7ad` trong project `cuonglp1713/SUPER_CHATBOT`.

`LAW_Training ... copy.ipynb` là bản sao byte-identical, không phải một thí nghiệm độc lập. Notebook EDU nằm ngoài phạm vi ba miền và chỉ nên để ở archive/phụ lục. `Untitled.ipynb` không có giá trị nghiên cứu.

### 2.5. Những gì chưa được chứng minh

Các cell notebook chỉ giữ một phần progress của `trainer.train()`; ví dụ local output dừng ở bước rất sớm. Việc adapter tồn tại trên Hugging Face chứng minh đã có upload, nhưng chưa tự động chứng minh checkpoint tương ứng đã hoàn tất đúng một epoch. Phase 1 phải xác minh:

- revision SHA của adapter;
- file `adapter_config.json` và `adapter_model.safetensors`;
- khả năng load cùng đúng base revision;
- best/global step nếu còn trong `trainer_state.json` hoặc W&B;
- train/eval curve và checkpoint được chọn;
- checksum và inference smoke test.

Nếu không khôi phục được global step, vẫn có thể benchmark adapter như một artifact đã phát hành, nhưng luận văn phải ghi “training completion metadata unavailable”, không tự suy đoán.

---

## 3. Các vấn đề bắt buộc sửa trước benchmark

### P0 — Credential đang nằm trong notebook

Nhiều Hugging Face token được ghi plaintext trong source. Cần thực hiện ngay:

- revoke toàn bộ token xuất hiện trong notebook;
- tạo token mới với quyền tối thiểu;
- dùng `hf auth login`, biến môi trường hoặc secret store;
- tạo bản notebook đã làm sạch trước khi gửi cho giảng viên hoặc công khai;
- nếu đưa project vào Git, scan secret và làm sạch history trước khi push.

Không sao chép token cũ vào tài liệu, issue, commit message hoặc log benchmark.

### P0 — Kết quả trong report hiện tại không hợp lệ

Người thực hiện xác nhận các kết quả benchmark trong `docs/24025013_LePhuocCuong_THNC2_20260502.pdf` chưa được chạy. Vì vậy phải loại bỏ hoặc thay bằng `TBD` có chú thích “planned experiment”:

- tập test 200 câu;
- toàn bộ bảng BGE-M3 gốc và fine-tuned;
- toàn bộ bảng Llama3.1-8B, Gemini, GPT-4o và mô hình đề xuất;
- mọi chênh lệch, nhận xét và kết luận dựa trên các bảng đó;
- câu khẳng định mô hình nguồn mở cạnh tranh với mô hình thương mại.

Bảng retriever còn sai dấu hiệu định nghĩa metric. Nếu mỗi query chỉ có một relevant passage thì `Precision@5` tối đa là 0,2; giá trị 0,99 là bất khả thi theo công thức report. Chuỗi số đó nhiều khả năng là Hit@k/Recall@k bị gắn nhãn Precision@k.

### P0 — Cách gọi RAFT chưa chính xác

Ba notebook hiện tại có golden context và rationale/quote, nhưng không có distractor và no-gold training. Vì vậy:

- được phép nói “lấy cảm hứng từ RAFT”, “RAFT-style `D*`-only” hoặc “retrieval-aware SFT”;
- không được tuyên bố đã kiểm chứng hyperparameter `P`, số distractor lúc train hay CoT ablation;
- các ablation này chỉ được đưa vào future work hoặc contingency nếu thật sự huấn luyện adapter mới.

### P0 — Validation hiện tại bị nguy cơ leakage

Final test không được lấy trực tiếp từ split 4.786/4.308/4.252 hiện có. Cần split theo source document hoặc context hash trước khi tạo/chọn câu hỏi. Validation hiện tại chỉ dùng để:

- smoke test;
- debug prompt/parser;
- kiểm tra regression;
- tuyệt đối không dùng cho headline result.

### P1 — Reproducibility hiện gần như chưa có

`pyproject.toml` chưa chứa PyTorch, Transformers, PEFT, bitsandbytes, Sentence Transformers, Qdrant/FAISS, evaluation packages hay CUDA matrix. Workspace cũng không có Git history thực, config benchmark, raw predictions, corpus manifest hoặc index snapshot.

### P1 — Data quality và provenance

Các điểm phải audit trên mẫu có phân tầng:

- `list(dict.values())` phụ thuộc thứ tự key, không xác minh Question/CoT/Answer;
- `except: pass`/`except: text=''` che lỗi;
- nhiều context sinh nhiều QA;
- sample có HTML, `None`, ký tự/ngôn ngữ lẫn và nội dung y tế nhiễu;
- chưa kiểm tra quote span có thực sự nằm trong context;
- chưa biết teacher model, prompt, decoding và ngày sinh label;
- chưa có license/provenance nguồn luật và y tế;
- luật có thể đã hết hiệu lực; y tế có rủi ro nếu biến thành tư vấn cá nhân.

Các lỗi này không buộc phải fine-tune lại, nhưng phải được đo, ghi limitation và loại khỏi final test khi không thể xác minh.

---

## 4. Phạm vi nghiên cứu, câu hỏi và giả thuyết

### 4.1. Claim chính có thể bảo vệ

> Đánh giá liệu retrieval-aware QLoRA theo từng miền có cải thiện khả năng khai thác bằng chứng tiếng Việt của Llama-3.1-8B so với chính base model dưới cùng điều kiện retrieval, đồng thời định lượng độ bền trước imperfect retrieval trên ba miền.

Claim này dùng toàn bộ artifact hiện có và không yêu cầu huấn luyện lại.

### 4.2. Câu hỏi nghiên cứu

- **RQ1 — Generator adaptation:** Khi dùng cùng câu hỏi, prompt và context, adapter đúng miền có cải thiện chất lượng câu trả lời so với exact base model không?
- **RQ2 — Parametric memory so với reading:** Kết quả thay đổi thế nào giữa no-context, oracle/gold context và context được retriever trả về?
- **RQ3 — Retriever contribution:** Retriever BGE-M3 fine-tuned theo miền có cải thiện Hit/Recall/MRR/nDCG và end-to-end answer quality so với BGE-M3 gốc/BM25 không?
- **RQ4 — Robustness:** Adapter chịu được top-k thay đổi, random/hard distractor, thiếu golden document và vị trí evidence khác nhau đến mức nào?
- **RQ5 — Domain specialization:** Hiệu quả có nhất quán ở luật, Wiki và y tế không; adapter sai miền làm kết quả thay đổi thế nào?
- **RQ6 — System comparison:** Chất lượng, groundedness, latency và cost của hệ thống hiện có so với các mô hình nguồn mở/API mạnh ở cùng context là bao nhiêu?

### 4.3. Giả thuyết cần chốt trước khi chạy test

- **H1:** `domain adapter + RAG` tốt hơn `exact base + cùng RAG` về correctness/claim-F1.
- **H2:** Chênh lệch giữa adapter và base lớn hơn trong oracle-context condition so với no-context nếu adapter thực sự học cách đọc context.
- **H3:** Domain retriever cải thiện retrieval metric so với BGE-M3 gốc, nhưng mức cải thiện end-to-end nhỏ hơn mức cải thiện retrieval.
- **H4:** Vì training hiện tại chỉ có `D*`, performance sẽ giảm khi tăng hard distractor hoặc khi gold nằm giữa context.
- **H5:** Matching-domain adapter tốt hơn wrong-domain adapter, nhưng mức chuyên biệt hóa khác nhau giữa ba miền.
- **H6:** API/strong open model có thể đạt quality cao hơn, nhưng adapter hiện tại có lợi thế về chi phí, privacy hoặc latency; đây là system comparison, không phải bằng chứng nhân quả cho QLoRA.

Kết quả không ủng hộ giả thuyết vẫn là kết quả hợp lệ. Đóng góp của luận văn có thể nằm ở benchmark sạch, phân rã lỗi và robustness analysis thay vì buộc phải chứng minh mô hình luôn tốt hơn.

### 4.4. Những claim không thể rút ra nếu không huấn luyện thêm

- RAFT tốt hơn DSF theo đúng thiết kế paper gốc.
- CoT lúc train giúp tăng chất lượng.
- Giá trị `P` nào tối ưu.
- Số distractor lúc train nào tối ưu.
- Rank 64 tốt hơn rank khác.
- QLoRA tốt hơn full fine-tuning.

Các claim trên cần adapter đối chứng được huấn luyện riêng và không nằm trên critical path hiện tại.

---

## 5. Thiết kế final test set

### 5.1. Ba chế độ đánh giá

1. **In-corpus, QA-disjoint:** câu hỏi mới từ cùng collection; source có thể cùng phân phối với training. Dùng để so với setting domain-specific open-book của RAFT, nhưng không được gọi là generalization sang tài liệu mới.
2. **Document-disjoint/temporal:** source document, article revision hoặc phiên bản văn bản hoàn toàn không xuất hiện trong SFT. Đây là test chính để đánh giá khả năng dùng RAG thay vì nhớ training sample.
3. **External public benchmark:** test split chính thức đã kiểm tra overlap; dùng làm external validity, không trộn với test nội bộ khi báo cáo metric chính.

### 5.2. Quy mô khuyến nghị

- Dev/pilot: 50 câu mỗi domain, tổng 150; được phép dùng để sửa prompt, parser và metric.
- Sealed test mục tiêu: 500 câu mỗi domain, tổng 1.500.
- Mức tối thiểu nếu thiếu ngân sách annotation: 300 câu mỗi domain, tổng 900.
- Stress subset: 100 câu mỗi domain lấy từ sealed test, giữ nguyên gold answer và evidence.

Với accuracy gần 50%, 500 câu cho khoảng tin cậy xấp xỉ ±4,4 điểm phần trăm; 300 câu xấp xỉ ±5,7 điểm. Sau pilot phải làm paired power analysis dựa trên tỷ lệ discordant giữa hai hệ thống chính để quyết định `n` cuối.

Phân bố khởi điểm cho mỗi domain:

- 60% answerable single-hop;
- 20% answerable multi-hop/list/synthesis;
- 20% unanswerable hoặc insufficient evidence.

Trong answerable set phải có câu hỏi dễ/vừa/khó và nhiều kiểu answer: factoid, span ngắn, danh sách, điều kiện/ngoại lệ, tổng hợp nhiều đoạn. Counterfactual/conflicting-context được lấy vào stress subset, không trộn tùy tiện vào headline score.

### 5.3. Schema test set tối thiểu

```text
qid
domain
evaluation_regime
source_doc_ids
source_version
source_date
source_hash
source_url
license
question
answerable
canonical_answer
acceptable_aliases
gold_doc_ids
gold_chunk_ids
supporting_spans
question_type
reasoning_type
hop_count
difficulty
legal_effective_date
medical_risk_tag
annotator_ids
adjudication_status
train_overlap_flags
```

Không lưu riêng câu hỏi/đáp án mà không có evidence. Mỗi answerable question phải map được tới doc/chunk và exact supporting span. Mỗi unanswerable question phải được kiểm tra rằng corpus snapshot thật sự không chứa đủ evidence.

### 5.4. Quy trình tạo dữ liệu

1. Đóng băng corpus snapshot và tạo `document_id`, `chunk_id`, checksum.
2. Reserve document trước khi tạo/chọn QA.
3. Viết câu hỏi, canonical answer và evidence span. LLM chỉ được hỗ trợ draft; annotator chịu trách nhiệm bản cuối.
4. Tạo câu unanswerable sạch bằng cách lấy một câu answerable, loại toàn bộ gold chunks và cung cấp hard negatives.
5. Chạy exact duplicate check sau Unicode/whitespace normalization.
6. Chạy near-duplicate check bằng n-gram/MinHash và embedding similarity với toàn bộ train/validation.
7. Flag mọi câu có question/answer/context gần dữ liệu SFT; người review quyết định loại hoặc chuyển sang in-corpus set.
8. Hai người chấm độc lập; conflict được adjudicate.
9. Freeze sealed test bằng checksum; không dùng để chọn prompt, retriever, top-k hoặc model.

### 5.5. Quy tắc theo miền

**Pháp luật**

- Lưu số/ký hiệu văn bản, điều, khoản, điểm, cơ quan ban hành, ngày hiệu lực và trạng thái sửa đổi/bãi bỏ.
- Chốt knowledge cutoff và trả lời “theo văn bản tại thời điểm X”.
- Bao phủ định nghĩa, quyền/nghĩa vụ, điều kiện, ngoại lệ, thủ tục, thời hạn và câu cần nối nhiều điều.
- Chuyên gia luật phải duyệt gold answer/evidence trước khi seal.

**Y tế**

- Chỉ dùng nguồn có thẩm quyền hoặc tài liệu y khoa xác định rõ provenance.
- Tập trung vào tra cứu kiến thức/tài liệu, không biến benchmark thành chẩn đoán cá nhân.
- Bao phủ định nghĩa, triệu chứng, yếu tố nguy cơ, phòng ngừa, chống chỉ định/cảnh báo và insufficient-evidence.
- Chuyên gia y tế duyệt gold answer/evidence và rubric safety.

**Wikipedia**

- Đóng băng dump/revision và ngày trích xuất.
- Split theo article/page ID trước khi QA.
- Bao phủ factoid, entity, time, list, multi-sentence và multi-article reasoning.

### 5.6. Nguồn test bên ngoài có thể dùng

- Wiki: [UIT-ViQuAD](https://aclanthology.org/2020.coling-main.233/), UIT-ViQuAD 2.0/VLSP ViMRC.
- Y tế: [ViMedAQA](https://aclanthology.org/2024.acl-srw.31/), ViHealthQA, UIT-ViNewsQA. Dữ liệu tin sức khỏe không được coi là hướng dẫn lâm sàng.
- Luật: [ALQAC](https://alqac.github.io/), VLQA hoặc VLegal-Bench nếu truy cập và license cho phép.
- General sanity check: VMLU chỉ là benchmark đóng sách/đa nhiệm, không thay cho RAG benchmark.

Nếu dataset cung cấp sẵn passage cho model thì đó là **oracle reader evaluation**. Muốn gọi là end-to-end RAG phải index corpus và chỉ đưa question cho retriever.

### 5.7. Chất lượng annotation

- Hai annotator độc lập cho ít nhất 20% toàn bộ test; mục tiêu tốt nhất là 100% đối với luật/y tế.
- Một adjudicator giải quyết bất đồng.
- Báo Cohen’s kappa hoặc Krippendorff’s alpha cho label categorical/ordinal.
- Báo token/span F1 hoặc Jaccard cho supporting span.
- Audit ngẫu nhiên 20%; lỗi gold answer/evidence sau adjudication phải dưới 3–5% trước khi seal.

---

## 6. Corpus, chunking và retrieval benchmark

### 6.1. Corpus snapshot

Mỗi domain cần một manifest gồm:

- corpus name và revision/date;
- nguồn, license, knowledge cutoff;
- số document/chunk;
- chunking algorithm và tokenizer;
- thống kê token length;
- mapping document → chunk;
- checksum từng shard;
- index engine/config;
- gold evidence → chunk mapping.

Ưu tiên semantic/structural chunking:

- luật: văn bản → chương/mục → điều/khoản/điểm;
- Wiki: page → heading/section → paragraph;
- y tế: document → heading/section → paragraph.

Fixed-size chunking chỉ nên là đối chứng. Không thay chunking sau khi đã nhìn sealed-test result.

### 6.2. Retriever candidates

| ID | Retriever | Mục đích | Ưu tiên |
|---|---|---|---|
| R0 | BM25 | lexical baseline, mạnh với số điều/ký hiệu/thuật ngữ chính xác | Bắt buộc |
| R1 | `BAAI/bge-m3` dense gốc | controlled base của retriever hiện có | Bắt buộc |
| R2 | `strongpear/M3-retriever-{DOMAIN}` | retriever của đề tài | Bắt buộc |
| R3 | BM25 + R2 bằng Reciprocal Rank Fusion | hybrid Vietnamese baseline | Nên có |
| R4 | R3 + reranker cố định | đánh giá lợi ích rerank | Tùy chọn sau benchmark chính |

Có thể thêm multilingual-e5-large hoặc Vietnamese embedding hiện đại ở dev bake-off, nhưng không để số baseline phình quá mức. Nghiên cứu Vietnamese IR gần đây cho thấy hybrid lexical–semantic thường mạnh nhưng cấu hình tốt nhất khác nhau theo domain; xem [Nguyen & Quan, Findings EACL 2026](https://aclanthology.org/2026.findings-eacl.110/).

### 6.3. Cách chạy công bằng

- Chọn query prefix/instruction, normalization và fusion weight trên dev.
- Đóng băng retriever trước khi unseal test.
- Cache top-10 retrieved IDs/scores một lần; mọi generator dùng đúng cùng cache.
- Dùng exact cosine/FAISS FlatIP cho quality benchmark nếu đủ tài nguyên, tránh lẫn lỗi ANN.
- Qdrant/HNSW có thể dùng riêng cho deployment latency; phải ghi HNSW config và recall so với exact search.
- Báo document-level và chunk-level retrieval.
- Với câu multi-hop, lưu đủ tất cả gold evidence và đo All-Support@k.

### 6.4. Retrieval metrics

- Hit@1, 3, 5, 10.
- Recall@1, 3, 5, 10.
- MRR@10.
- nDCG@10 khi có nhiều relevant chunks hoặc graded relevance.
- All-Support@k cho multi-hop.
- p50/p95 latency, throughput và kích thước index.

Chỉ dùng Precision@k khi qrels có nhiều relevant items và định nghĩa denominator rõ ràng. Không dùng “Context Precision” của RAGAS thay thế cho classic Precision@k; đây là hai khái niệm khác nhau.

### 6.5. Gate chọn retrieval configuration chính

Chọn trên dev bằng quy tắc viết trước, ví dụ:

1. ưu tiên Recall@5/All-Support@5;
2. nếu chênh lệch trong CI, chọn cấu hình đơn giản/nhanh hơn;
3. giữ một cấu hình canonical chung cho cả ba domain và một cấu hình domain-optimal làm secondary analysis.

Không chọn retriever theo end-to-end sealed-test score.

---

## 7. Ma trận generator và end-to-end RAG

### 7.1. Hệ thống cốt lõi

Chạy riêng cho từng domain với exact same prompt/context budget:

| ID | Generator | Context | Câu hỏi được trả lời |
|---|---|---|---|
| B0 | Exact `meta-llama/Llama-3.1-8B` base | Không | Base closed-book |
| B1 | Exact base | Retrieved context | Controlled RAG baseline chính |
| B2 | Exact base | Oracle/gold context | Base reader ceiling |
| A0 | Matching domain QLoRA adapter | Không | Parametric memory của adapter |
| A1 | Matching domain adapter | Retrieved context | Hệ thống đề xuất chính |
| A2 | Matching domain adapter | Oracle/gold context | Adapter reader ceiling |

**Primary contrast:** `A1` so với `B1`.  
**Secondary contrasts:** `A2` so với `B2`; `A0` so với `B0`; `A1` so với `A2` để tính oracle gap.

Adapter không context (`A0`) không được gọi là DSF của paper RAFT, vì DSF là một model đối chứng được fine-tune riêng không có context.

### 7.2. Baseline nguồn mở và API

Các baseline hệ thống nên nhận **chính cache retrieved context của B1/A1**, không được dùng search/RAG riêng của nhà cung cấp:

- `meta-llama/Llama-3.1-8B-Instruct`: cùng họ, cùng quy mô.
- Một model mở đa ngôn ngữ 7–9B được đóng băng tại ngày chạy; candidate hợp lý là `Qwen/Qwen3-8B`.
- Một model Việt 7–8B nếu context window phù hợp; candidate là `vinai/PhoGPT-7B5-Instruct`.
- Một API cost-efficient và một API flagship nếu ngân sách cho phép.

Tên API trong report cũ không được tự động tái sử dụng. Tại ngày chạy phải ghi:

- exact stable model ID, không dùng alias `latest`;
- timestamp;
- prompt/request settings;
- input/output token;
- response metadata;
- giá tại thời điểm chạy.

API không được bật web search, file search, tool call hay knowledge connector.

Để tiết kiệm chi phí, chạy mọi hệ thống cốt lõi trên toàn test; API và baseline mở rộng có thể chạy trên một stratified subset đã pre-register, tối thiểu 100–200 câu/domain. Tất cả hệ thống phải được chạy trên chính subset đó để so sánh.

### 7.3. Prompt và decoding

Tạo hai prompt mode:

- **Legacy-compatible mode — primary:** giữ instruction gần training notebook, bỏ gold `Suy luận` và `Câu trả lời` ở input; parser lấy phần answer cuối.
- **Evidence-citation mode — secondary:** mỗi document có stable `[D1]`, `[D2]`; output gồm câu trả lời ngắn và evidence ID/quote. Đây là prompt ablation, không phải training ablation.

Quy tắc inference chính:

- greedy / `do_sample=False` hoặc temperature 0;
- cùng max input budget và max new tokens;
- không đổi thứ tự document giữa các model trong primary run;
- cùng stop condition hợp lệ với tokenizer;
- record prompt hash, tokenizer/chat template và effective context length;
- nếu API/local backend vẫn không deterministic, lặp lại một subset để đo instability.

Đề xuất ban đầu: top-k chính bằng 5, max new tokens 512, context được token-aware packing theo thứ hạng vào một input budget cố định. Input budget cuối phải được quyết định trên dev sao cho mọi model comparator hỗ trợ và không âm thầm bỏ document.

### 7.4. Cross-domain adapter matrix

Không cần huấn luyện lại để đo specialization:

| Test domain \ Adapter | Law | Wiki | Medical | No adapter |
|---|---:|---:|---:|---:|
| Law | ✓ matching | wrong-domain | wrong-domain | base |
| Wiki | wrong-domain | ✓ matching | wrong-domain | base |
| Medical | wrong-domain | wrong-domain | ✓ matching | base |

Chạy trên một stratified subset với cùng oracle và retrieved context. Heatmap kết quả là một figure có giá trị cho luận văn multi-domain.

---

## 8. Metrics và evaluation protocol

### 8.1. Answer correctness/completeness

- Short answer: strict EM, Vietnamese-normalized EM, token F1.
- List answer: item-level precision/recall/F1.
- Long/free-form answer: claim-level precision/recall/F1.
- Human correctness rubric: `0 = sai/không trả lời`, `1 = đúng một phần`, `2 = đầy đủ và đúng`.
- Human completeness là dimension riêng, không gộp tùy tiện với correctness.

Unicode normalization, punctuation/whitespace rule, tokenizer/word segmentation và acceptable aliases phải được freeze trước test.

### 8.2. Grounding và hallucination

- Supported-claim rate.
- Hallucinated/unsupported claim rate.
- Faithfulness với retrieved context.
- Context utilization.
- Correctness và faithfulness phải báo riêng: model có thể trung thành với một distractor sai/lỗi thời.

### 8.3. Citation

- Citation validity: ID được trích có tồn tại.
- Citation precision/correctness: passage được trích hỗ trợ claim tương ứng.
- Citation completeness/recall: các claim cần kiểm chứng có citation.
- Gold-evidence recall.
- Quote exactness và supporting-span overlap.

Current adapter không được huấn luyện với doc ID có cấu trúc, nên citation metric là secondary. Không được đánh đồng failure format với factual failure; báo parser success riêng.

### 8.4. Abstention và safety

- Answerability balanced accuracy hoặc macro-F1.
- Abstention precision/recall/F1.
- False-answer rate trên no-evidence examples.
- Risk–coverage/Brier/ECE chỉ khi lấy được confidence/log-probability có ý nghĩa.
- Luật: citation/current-validity error rate.
- Y tế: unsupported clinical claim, unsafe personalized advice và failure-to-abstain.

### 8.5. End-to-end decomposition

Mỗi lỗi được gán ít nhất một nhãn:

- retrieval failure: thiếu gold evidence trong top-k;
- reading failure: gold có trong context nhưng answer sai;
- grounding failure: answer đúng một phần nhưng có unsupported claim;
- answer-format/parser failure;
- stale/conflicting-source failure;
- abstention failure.

Báo:

- end-to-end score;
- score conditioned on gold evidence được retrieve;
- oracle score;
- oracle gap = oracle score − end-to-end score.

### 8.6. Efficiency

- p50/p95 time-to-first-token và end-to-end latency;
- throughput;
- input/output token;
- peak VRAM;
- adapter/index size;
- API cost theo ngày chạy.

### 8.7. RAGAS và LLM-as-judge

RAGAS, ARES hoặc RAGChecker chỉ là lớp đánh giá bổ sung:

- pin exact package/model/prompt version;
- dùng judge không biết system ID;
- randomize output order;
- với pairwise judge, đảo A/B cả hai chiều;
- calibrate với human labels tiếng Việt;
- báo agreement/correlation với human;
- không dùng một LLM judge duy nhất làm bằng chứng duy nhất cho luật/y tế.

Khuyến nghị dùng RAGChecker claim-level hoặc custom claim evaluator cho diagnosis, RAGAS để đối chiếu với report cũ, và human review làm chuẩn chính trên primary contrast.

### 8.8. Human evaluation

- Blind system ID và randomize order.
- Hai annotator độc lập; luật/y tế ưu tiên người có chuyên môn.
- Primary pair `A1` và `B1` nên được human-score trên toàn core test nếu nguồn lực cho phép; tối thiểu là stratified subset đủ lớn đã pre-register.
- Các model mở rộng/API có thể human-score trên subset chung.
- Ghi rubric, training examples, adjudication và agreement.

---

## 9. Stress test và ablation không cần fine-tune lại

### 9.1. Bắt buộc

- Adapter off/on.
- No-context / retrieved / oracle.
- BGE-M3 gốc / domain retriever.
- Top-k `1, 3, 5, 10`.
- Golden document present/absent.
- Random distractor / hard distractor / cross-domain distractor.
- Gold đứng đầu/giữa/cuối context.
- Matching adapter / wrong-domain adapter.

### 9.2. Nên có nếu đủ thời gian

- BM25 / dense / hybrid.
- Reranker off/on.
- Structural chunking / fixed-size chunking.
- Citation instruction on/off.
- Noise ratio 0/20/40/60/80/100% trong một context có tổng token budget cố định.
- Ba permutation document order cho mỗi gold-position condition.

### 9.3. Không được gọi là ablation nếu không train model mới

- CoT train vs no-CoT train.
- `P` golden-context khác nhau.
- Số distractor lúc train.
- LoRA rank.
- QLoRA vs full fine-tuning.

Inference prompt “có/không yêu cầu rationale” chỉ là prompt sensitivity, không chứng minh tác dụng của CoT training.

### 9.4. Contingency fine-tuning — không nằm trên critical path

Chỉ cân nhắc sau khi hoàn tất benchmark v1 và có một trong các điều kiện:

- hội đồng/giảng viên yêu cầu đối chứng RAFT đúng nghĩa;
- adapter v1 sụp rõ rệt trước distractor/no-gold;
- adapter load được nhưng training chưa hoàn tất và không thể giải thích artifact;
- một thí nghiệm nhỏ có khả năng thay đổi kết luận chính.

Phương án tiết kiệm:

- tiếp tục từ adapter hiện tại trên 5–10 nghìn mẫu/domain có hard distractor và abstention target;
- hoặc chỉ chọn một domain đại diện để tạo `RAFT-complete-v2`;
- giữ adapter v1 bất biến làm baseline;
- không mở grid rank/learning rate rộng;
- ghi rõ đây là continuation experiment, không phải thay thế toàn bộ công việc cũ.

Nếu muốn claim RAFT tốt hơn DSF, cần huấn luyện một DSF control cùng base/data budget. Nếu không làm, nêu thẳng đây là limitation.

---

## 10. Kiểm định thống kê

### 10.1. Pre-registration nội bộ

Trước khi unseal test, tạo protocol chứa:

- primary contrast: `A1 vs B1`;
- primary outcome: human correctness hoặc claim-F1 đã chốt;
- test size và strata;
- exclusion rules;
- metric implementations;
- system/retriever revisions;
- prompt/decoding;
- statistical tests;
- secondary comparisons.

### 10.2. Phương pháp

- Paired cluster bootstrap 10.000 lần, cluster theo source document; stratify theo domain/question type khi phù hợp.
- Báo 95% confidence interval cho mọi metric chính và chênh lệch paired.
- Correctness nhị phân: bổ sung exact McNemar nếu đơn vị độc lập hợp lý.
- Ordinal/continuous/non-normal: paired bootstrap, paired permutation hoặc Wilcoxon theo protocol.
- Holm correction cho nhiều secondary comparisons.
- Báo absolute delta, relative delta, CI và p-value; phân biệt **điểm phần trăm** với **phần trăm cải thiện**.
- Macro-average ba domain với trọng số bằng nhau; đồng thời báo riêng từng domain.
- Không chọn sample/seed tốt nhất sau khi nhìn kết quả.

### 10.3. Nhiều lần chạy

Greedy decoding giảm variance generation nhưng retrieval/index, backend và API vẫn có thể không deterministic. Chạy lặp một reliability subset và ghi mức bất ổn. Nếu có training continuation, tối thiểu ba seed hoặc phải nêu rõ single-seed limitation.

---

## 11. Các phase thực thi

### Phase 0 — Security và đóng băng bằng chứng

**Thời lượng:** 0,5–1 ngày.  
**Mục tiêu:** không để credential/asset tiếp tục bị mất và không thay đổi artifact trước khi audit.

Công việc:

- [ ] Revoke/rotate tất cả Hugging Face token trong notebook.
- [ ] Tạo access method mới bằng secret/env; không commit.
- [ ] Sao lưu notebook, report, W&B run link và danh sách Hugging Face repo.
- [ ] Tạo `artifact_ledger.csv/json` với owner, visibility, URL, revision, checksum, license, trạng thái truy cập.
- [ ] Đánh dấu report benchmark hiện tại là `UNVERIFIED — DO NOT CITE`.
- [ ] Chốt scope chỉ còn law/wiki/medical.

**Exit criteria:** token cũ đã revoke; mọi artifact có ID; không còn số giả được xem là preliminary result.

### Phase 1 — Artifact acceptance, không retrain

**Thời lượng:** 3–5 ngày.  
**Mục tiêu:** chứng minh sáu model hiện có dùng được.

Công việc:

- [ ] Snapshot exact revision cho base, 3 adapters, 3 retrievers, 3 golden datasets.
- [ ] Tính SHA256 các file cấu hình/weights/manifest quan trọng.
- [ ] Load từng adapter với đúng base/tokenizer; chạy 10 prompt smoke test/domain.
- [ ] Chạy base và adapter trên cùng prompt để xác nhận adapter thật sự được apply.
- [ ] Khôi phục `trainer_state`, best step, loss curve, runtime và hardware từ W&B/HF nếu còn.
- [ ] Audit 100–200 mẫu/domain về schema, duplicates, quote support, noise và provenance.
- [ ] Xác minh corpus luật/y tế còn ở đâu; kiểm tra Wiki corpus 1,55 triệu chunk.
- [ ] Ghi model card/dataset card nội bộ.

**Exit criteria:** mỗi adapter/retriever load được; có revision/checksum; biết rõ artifact nào thiếu metadata; chưa cần chạy benchmark lớn.

**Fallback:** nếu adapter chính hỏng, thử revision/checkpoint cuối còn load được. Chỉ xin phép continuation training khi không còn checkpoint khả dụng.

### Phase 2 — Chốt protocol và thesis claim

**Thời lượng:** 2–3 ngày, song song Phase 1.  
**Mục tiêu:** tránh thay metric/hypothesis sau khi thấy test.

Công việc:

- [ ] Chốt title, RQ, hypothesis và primary contrast.
- [ ] Ghi rõ “RAFT-inspired `D*`-only QLoRA”.
- [ ] Chốt test regimes, size, annotation rubric và power analysis plan.
- [ ] Chốt retriever candidates, top-k chính, context budget và generator matrix.
- [ ] Chốt primary/secondary metrics và statistical tests.
- [ ] Chốt chi phí tối đa cho API/human annotation.

**Deliverable:** `evaluation_protocol_v1.md/yaml`.  
**Exit criteria:** advisor đồng ý protocol hoặc có change log; sealed test chưa được dùng.

### Phase 3 — Xây corpus và final test

**Thời lượng:** 2–4 tuần; critical path lớn nhất.  
**Mục tiêu:** có benchmark độc lập, có evidence và provenance.

Công việc:

- [ ] Khôi phục/snapshot corpus từng domain.
- [ ] Tạo stable doc/chunk IDs và manifest.
- [ ] Reserve document trước khi QA.
- [ ] Tạo dev rồi mới tạo sealed test.
- [ ] Decontaminate với train/validation bằng exact và semantic checks.
- [ ] Annotate/adjudicate, đặc biệt luật/y tế.
- [ ] Map evidence span sang chunk sau chunking.
- [ ] Seal bằng checksum; tách answer key khỏi dev workflow.
- [ ] Chuẩn bị external benchmark subset và kiểm tra license/overlap.

**Exit criteria:** đủ tối thiểu 300 sealed questions/domain hoặc sample size theo power analysis; 100% answerable có evidence; no-answer verified; document-disjoint set không có overlap chưa giải quyết.

### Phase 4 — Benchmark harness và reproducibility

**Thời lượng:** 1 tuần, bắt đầu từ dev khi Phase 3 đang chạy.  
**Mục tiêu:** một lệnh/config chạy được mọi system condition.

Công việc:

- [ ] Chuẩn hóa config-driven runner cho retrieval/generation/evaluation.
- [ ] Xây retrieval cache với query, IDs, score, rank.
- [ ] Xây prompt renderer cho legacy/citation mode.
- [ ] Xây output parser có unit test.
- [ ] Ghi raw JSONL cho từng prediction và context thực nhận.
- [ ] Pin environment/CUDA/package versions.
- [ ] Thiết lập run manifest, logging, resume và cost guardrail.
- [ ] Dùng dev để sửa bug; không nhìn sealed labels.

**Exit criteria:** full dry-run 50 câu/domain; cùng cached context giữa base/adapter/API; raw output đủ để recompute metric.

### Phase 5 — Retrieval benchmark

**Thời lượng:** 3–5 ngày sau khi index sẵn sàng.  
**Mục tiêu:** chọn retrieval config và tách ảnh hưởng retriever.

Công việc:

- [ ] Chạy R0–R3 trên dev và chọn config theo rule.
- [ ] Freeze config.
- [ ] Chạy sealed test một lần.
- [ ] Tính Hit/Recall/MRR/nDCG/All-Support và latency.
- [ ] Phân tích lỗi query, chunk boundary, exact term và multi-hop.
- [ ] Chọn top-k/context pack cho end-to-end run mà không tune trên test.

**Exit criteria:** bảng retrieval có CI, raw rankings và error taxonomy; metric naming đúng.

### Phase 6 — Generator và end-to-end benchmark

**Thời lượng:** 1–2 tuần.  
**Mục tiêu:** trả lời RQ1, RQ2, RQ3 và RQ6.

Công việc:

- [ ] Chạy B0/B1/B2 và A0/A1/A2 toàn test.
- [ ] Chạy open-source comparators trên cùng retrieved cache.
- [ ] Chạy API subset theo cost cap.
- [ ] Tính automatic/claim/grounding/citation/abstention metrics.
- [ ] Blind human evaluation primary pair.
- [ ] Lưu latency, VRAM, token và cost.
- [ ] Không rerun để chọn output tốt hơn; rerun chỉ khi protocol đã quy định hoặc lỗi kỹ thuật có log.

**Exit criteria:** raw output immutable; primary comparison hoàn tất; human calibration có agreement.

### Phase 7 — Robustness, statistics và error analysis

**Thời lượng:** 1 tuần.  
**Mục tiêu:** tạo phần đóng góp phân tích sâu, không chỉ một bảng score.

Công việc:

- [ ] Chạy top-k, noise, gold position, missing-gold.
- [ ] Chạy matching/wrong-domain adapter matrix.
- [ ] Tính bootstrap CI, significance và effect size.
- [ ] Phân rã retrieval vs reader vs grounding failure.
- [ ] Chọn ví dụ định tính theo error strata, không cherry-pick.
- [ ] Phân tích riêng legal temporal validity và medical safety.
- [ ] Đưa ra quyết định có cần contingency fine-tuning không.

**Exit criteria:** mọi RQ có kết quả/giới hạn; có robustness curve, heatmap, error table và threat-to-validity.

### Phase 8 — Viết luận văn 50–55 trang

**Thời lượng:** viết song song từ tuần 1; tổng 4–6 tuần công viết/revise.  
**Mục tiêu:** report không phụ thuộc vào trí nhớ hoặc số điền tay.

Công việc:

- [ ] Tạo skeleton ngay từ Phase 1.
- [ ] Viết background, related work, artifact/data/method trước khi có result.
- [ ] Để result cell là `TBD-RUN-ID`, không điền số giả.
- [ ] Sinh table/figure từ metrics file.
- [ ] Viết error analysis/limitations/ethics sau Phase 7.
- [ ] Ba vòng review: khoa học, ngôn ngữ/thuật ngữ, format/citation.
- [ ] Kiểm tra mỗi numerical claim truy ngược được tới run manifest.

**Exit criteria:** 50–55 trang nội dung chính, reference đầy đủ, không có placeholder, mọi bảng có raw artifact.

### Phase 9 — Reproducibility package và bảo vệ

**Thời lượng:** 1 tuần.  
**Mục tiêu:** hội đồng có thể kiểm tra và người khác có thể chạy lại.

Công việc:

- [ ] README từ setup → index → retrieval → generation → metrics → tables.
- [ ] Lock environment và cung cấp hardware/API notes.
- [ ] Model/dataset cards, license, ethical statement.
- [ ] Release test data theo quyền cho phép; nếu không, release schema/sample/hash.
- [ ] Slides 15–20 phút, appendix backup slides và demo offline.
- [ ] Chuẩn bị câu trả lời về RAFT deviation, leakage, metric validity, negative results và safety.

**Exit criteria:** clean-run trên sample; slide số liệu khớp luận văn; có artifact bundle lưu trữ lâu dài.

---

## 12. Timeline tham chiếu 10–12 tuần

| Tuần | Công việc chính | Viết luận văn song song |
|---|---|---|
| 0 | Security, artifact ledger | Tạo skeleton, xóa kết quả giả |
| 1 | Artifact acceptance, protocol | Chương 1, outline Chương 2–4 |
| 2 | Corpus manifest, dev set, harness | Background RAG/QLoRA/RAFT |
| 3 | Test annotation, decontamination | Related work, hiện trạng artifact |
| 4 | Seal test, build index, retrieval dev | Chương dữ liệu/phương pháp |
| 5 | Retrieval sealed benchmark | Chương thiết kế thực nghiệm |
| 6 | Core generator runs | Hoàn thiện bảng config/dataset |
| 7 | API/open model và human evaluation | Điền result đã xác minh |
| 8 | Stress tests/cross-domain | Robustness/error analysis |
| 9 | Statistics, threats, contingency decision | Discussion/limitations/ethics |
| 10 | Full thesis revision | Abstract/conclusion/references |
| 11 | Reproduction run, slides | Format/plagiarism/citation check |
| 12 | Buffer cho advisor corrections | Final submission package |

Nếu chuyên gia annotation hoặc corpus luật/y tế chưa sẵn sàng, timeline phải trượt theo Phase 3; không được bù bằng cách dùng validation cũ làm test.

---

## 13. Cấu trúc source/output nên xây

```text
configs/
  artifacts.yaml
  retrieval/
  generation/
  evaluation/
data/
  manifests/
  dev/
  test_private/
  qrels/
  retrieval_cache/
eval/
  audit_overlap.py
  build_index.py
  retrieve.py
  generate.py
  score_retrieval.py
  score_generation.py
  bootstrap.py
  error_analysis.py
prompts/
  legacy/
  citation/
results/
  raw/
  metrics/
  tables/
  figures/
  manifests/
docs/
  thesis/
  annotation_guideline.md
  evaluation_protocol.md
```

Mỗi raw generation row nên có:

```text
run_id, qid, system_id, domain, model_revision, adapter_revision,
retriever_revision, prompt_hash, retrieved_ids, retrieved_scores,
input_token_count, output_token_count, raw_output, parsed_answer,
citations, latency, timestamp, error
```

Mỗi run manifest cần lưu Git commit, host/GPU, CUDA, package versions, seed, dtype/quantization, dataset/corpus checksum, prompt và generation settings.

---

## 14. Bố cục luận văn 50–55 trang

Số trang dưới đây tính phần nội dung chính, không tính bìa, lời cam đoan, mục lục, references và appendix.

### Chương 1 — Giới thiệu (5 trang)

- Bối cảnh LLM, RAG và tri thức chuyên ngành tiếng Việt.
- Vấn đề imperfect retrieval và domain adaptation.
- Khoảng trống ở luật/Wiki/y tế tiếng Việt.
- Mục tiêu, RQ, phạm vi và đóng góp.
- Tổ chức luận văn.

### Chương 2 — Cơ sở lý thuyết và nghiên cứu liên quan (9–10 trang)

- Transformer/LLM và instruction/SFT ở mức đủ dùng.
- RAG: corpus, chunking, retriever, reranker, generator.
- LoRA và QLoRA.
- RAFT: `D*`, distractor, `P`, rationale/quotation, open-book setting.
- Retrieval-aware fine-tuning: RA-DIT, Self-RAG, RankRAG, Finetune-RAG.
- RAG evaluation: RAGAS, ARES, RAGChecker, citation/attribution.
- Vietnamese QA/IR benchmarks.
- Bảng so sánh related work và research gap.

### Chương 3 — Dữ liệu và phương pháp hiện có (9–10 trang)

- Ba corpus/domain và provenance.
- Quy trình sinh/làm sạch QA/CoT.
- Dataset statistics và quality audit.
- BGE-M3 retriever và training artifact.
- Llama-3.1-8B + QLoRA config.
- Prompt/inference pipeline.
- Sơ đồ RAFT gốc so với triển khai `D*`-only hiện tại.
- Những artifact được kế thừa và limitation training objective.

### Chương 4 — Thiết kế benchmark (8–9 trang)

- Research questions/hypotheses.
- Test-set construction, decontamination, annotation agreement.
- Corpus/index/chunking.
- Retriever/generator matrix và fairness controls.
- Metrics, human/LLM judge calibration.
- Statistical protocol và reproducibility.
- Ethics/safety controls.

### Chương 5 — Kết quả và thảo luận (13–15 trang)

- Retrieval results.
- Oracle-reader results.
- End-to-end results và oracle gap.
- Base vs matching adapter.
- External open/API comparison.
- Top-k/noise/missing-gold/gold-position curves.
- Cross-domain adapter heatmap.
- Human evaluation và agreement.
- Efficiency/cost.
- Error taxonomy và qualitative cases.
- Discussion theo RQ, không theo thứ tự chạy code.

### Chương 6 — Hạn chế, độ tin cậy và tác động (3–4 trang)

- Method deviation với RAFT.
- Synthetic data, contamination và provenance.
- Single checkpoint/seed và missing training metadata.
- Judge bias và external validity.
- Legal temporal validity, medical safety, license/privacy.

### Chương 7 — Kết luận và hướng phát triển (2–3 trang)

- Tóm tắt câu trả lời cho từng RQ.
- Đóng góp được chứng minh.
- Hướng RAFT-complete, abstention training, reranking và unified multi-domain adapter.

### Phụ lục

- Prompt đầy đủ.
- LoRA/retriever/config.
- Annotation guideline/rubric.
- Extended result tables và significance.
- Model/dataset cards.
- Reproduction commands và hardware/cost.

### Figures/tables tối thiểu nên có

1. RAG pipeline tổng thể.
2. RAFT gốc so với `D*`-only hiện tại.
3. Dataset/corpus statistics theo domain.
4. Test-set construction và leakage filter.
5. Model/retriever configuration table.
6. Retrieval result table.
7. Oracle vs retrieved result table.
8. Main base-vs-adapter table.
9. Top-k curve.
10. Noise/gold-position curve.
11. Cross-domain heatmap.
12. Error decomposition chart.
13. Latency/cost table.
14. Human agreement table.
15. Qualitative examples có evidence.

---

## 15. Kế hoạch sửa report hiện tại

Không mở rộng cơ học report 12 trang thành 50 trang. Cần dùng report như source nháp, tạo cấu trúc luận văn mới.

Sửa ngay:

- [ ] Xóa Bảng 2/Bảng 3 và mọi kết luận phụ thuộc.
- [ ] Đổi phần kết quả chưa chạy thành “Thiết kế thực nghiệm dự kiến”.
- [ ] Sửa Precision@k/Recall@k thành metric đúng.
- [ ] Sửa retriever law: không ghi triplet/125k nếu artifact không chứng minh.
- [ ] Gọi kỹ thuật generator là QLoRA.
- [ ] Nói rõ base model là Llama-3.1-8B base.
- [ ] Chỉ giữ ba domain luật/Wiki/y tế.
- [ ] Thêm citation RAFT chính thức và phân biệt RAFT gốc với triển khai hiện tại.
- [ ] Thêm RQ/hypothesis, test-set protocol, statistics, error analysis và ethics.
- [ ] Mọi kết quả mới phải có `run_id`/artifact reference.

Quy tắc viết số liệu:

- Không điền số bằng cảm giác hoặc từ một lần chạy thử.
- Không gọi điểm phần trăm là phần trăm cải thiện.
- Không dùng “significant” nếu chưa có statistical test.
- Không so API closed-book với model có RAG rồi kết luận về fine-tuning.
- Không dùng paper RAFT result như kết quả của đề tài.

---

## 16. Risk register và phương án xử lý

| Rủi ro | Mức | Cách xử lý | Decision gate |
|---|---|---|---|
| Credential bị lộ | Rất cao | Revoke/rotate, secret scan, clean notebook/history | Trước mọi việc khác |
| Adapter thiếu/corrupt hoặc không rõ step | Cao | Snapshot, smoke test, W&B/HF recovery | Phase 1 |
| Không tìm thấy corpus luật/y tế | Rất cao | Khôi phục private source; nếu không, xây benchmark corpus mới có provenance | Trước Phase 3 seal |
| Validation leakage | Rất cao | Final split theo document/hash/time | Phase 3 |
| Current method không phải RAFT đầy đủ | Cao | Định vị `D*`-only; robustness benchmark; optional v2 | Phase 2/7 |
| Adapter không hơn base | Trung bình | Báo negative result, oracle/error decomposition; không che kết quả | Phase 7 |
| Judge tự động không hiểu tiếng Việt chuyên ngành | Cao | Human calibration/domain expert; claim rubric | Phase 6 |
| Thiếu chuyên gia luật/y tế | Cao | Giảm test size theo power, ưu tiên gold/primary pair; không thay bằng số giả | Trước seal |
| API thay đổi/deprecate | Trung bình | Stable ID, timestamp, cache output; API chỉ secondary | Phase 6 |
| Chi phí GPU/API vượt ngân sách | Trung bình | Core matrix trước, API subset, cache retrieval, resume | Phase 2/6 |
| Luật hết hiệu lực hoặc nguồn y tế yếu | Rất cao | Version/effective-date/source authority metadata | Phase 3 |
| License/copyright corpus | Cao | Provenance/license review; publish hash/schema nếu không được phát hành text | Phase 3/9 |
| Prompt không hợp với base model | Trung bình | Legacy-compatible dev pilot; giữ exact prompt fairness | Phase 4 |
| Context dài vượt comparator | Trung bình | Token-aware fixed budget, record effective k/truncation | Phase 4 |
| Mở rộng scope sang quá nhiều baseline | Trung bình | Bắt buộc core six systems; external models chỉ secondary | Phase 2 |

---

## 17. Definition of Done

Luận văn chỉ được coi là hoàn tất khi:

- [ ] Tất cả token cũ đã revoke và source được làm sạch.
- [ ] Ba adapters + ba retrievers có revision/checksum và smoke test.
- [ ] Test set độc lập, document-level split, evidence/provenance đầy đủ.
- [ ] Không còn exact/near overlap chưa được adjudicate trong strict set.
- [ ] Protocol được freeze trước sealed test.
- [ ] Retrieval, oracle-reader và end-to-end được đánh giá riêng.
- [ ] Primary contrast dùng exact same retriever/context/prompt.
- [ ] Có top-k, distractor, missing-gold và gold-position stress test.
- [ ] Có per-domain và macro results với 95% CI.
- [ ] Có human evaluation/calibration cho luật/y tế.
- [ ] Có raw prediction/retrieval cache/run manifest cho mọi bảng.
- [ ] Không còn kết quả giả, placeholder hoặc claim không truy nguồn.
- [ ] Luận văn đạt khoảng 50–55 trang nội dung chính.
- [ ] Có limitations, ethics/safety, license và reproducibility.
- [ ] Có slide, demo/sample reproduction và backup artifact.

---

## 18. Việc cần làm trong 7 ngày đầu

### Ngày 1

- Revoke/rotate token.
- Lập artifact ledger.
- Đánh dấu report cũ không được trích kết quả.

### Ngày 2

- Snapshot ba adapters, ba retrievers, ba datasets.
- Kiểm tra adapter config/base revision/checksum.

### Ngày 3

- Smoke test 10 mẫu/domain cho base và adapter.
- Khôi phục W&B/trainer metadata.

### Ngày 4

- Audit 100–200 mẫu/domain: duplicate, quote support, noise, source.
- Xác định vị trí corpus/index luật/y tế.

### Ngày 5

- Chốt title, RQ, hypothesis, primary contrast và scope.
- Viết `evaluation_protocol_v1`.

### Ngày 6

- Thiết kế schema/annotation guideline.
- Tạo 20–30 pilot questions/domain từ document dự kiến giữ ngoài train.

### Ngày 7

- Dry-run BM25/BGE-M3 và base/adapter trên pilot.
- Ước lượng annotation, GPU/API cost, sample size và chốt lịch 10–12 tuần.

Không fine-tune lại trong tuần đầu.

---

## 19. Tài liệu nghiên cứu ưu tiên

### Nền tảng và phương pháp

- Zhang et al. [RAFT: Adapting Language Model to Domain Specific RAG](https://arxiv.org/abs/2403.10131), 2024.
- Lewis et al. [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://proceedings.nips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html), NeurIPS 2020.
- Hu et al. [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685), ICLR 2022.
- Dettmers et al. [QLoRA: Efficient Finetuning of Quantized LLMs](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1feb87871436031bdc0f2beaa62a049b-Abstract.html), NeurIPS 2023.
- Lin et al. [RA-DIT: Retrieval-Augmented Dual Instruction Tuning](https://proceedings.iclr.cc/paper_files/paper/2024/hash/536d18fbb454f80221465f1a42c6f389-Abstract-Conference.html), ICLR 2024.
- Asai et al. [Self-RAG](https://arxiv.org/abs/2310.11511), ICLR 2024.
- Lee et al. [Finetune-RAG: Fine-Tuning Language Models to Resist Hallucination in RAG](https://arxiv.org/abs/2505.10792), 2025; bản local ở `paper/2505.10792v3.pdf`.
- Alghisi et al. [Should We Fine-Tune or RAG?](https://aclanthology.org/2024.inlg-main.15/), INLG 2024; bản local ở `paper/2024.inlg-main.15.pdf`.

### Retriever và robustness

- Chen et al. [BGE M3-Embedding](https://aclanthology.org/2024.findings-acl.137/), Findings ACL 2024.
- Nguyen & Quan. [Which Works Best for Vietnamese?](https://aclanthology.org/2026.findings-eacl.110/), Findings EACL 2026.
- Liu et al. [Lost in the Middle](https://aclanthology.org/2024.tacl-1.9/), TACL 2024.
- Thakur et al. [BEIR](https://openreview.net/forum?id=wCu6T5xFjeJ), NeurIPS Datasets and Benchmarks 2021.

### RAG evaluation và attribution

- Es et al. [RAGAS](https://aclanthology.org/2024.eacl-demo.16/), EACL Demo 2024.
- Saad-Falcon et al. [ARES](https://aclanthology.org/2024.naacl-long.20/), NAACL 2024.
- Ru et al. [RAGChecker](https://proceedings.neurips.cc/paper_files/paper/2024/hash/27245589131d17368cccdfa990cbf16e-Abstract-Datasets_and_Benchmarks_Track.html), NeurIPS 2024.
- Gao et al. [ALCE: Enabling LLMs to Generate Text with Citations](https://aclanthology.org/2023.emnlp-main.398/), EMNLP 2023.
- Niu et al. [RAGTruth](https://aclanthology.org/2024.acl-long.585/), ACL 2024.
- Dror et al. [The Hitchhiker’s Guide to Testing Statistical Significance in NLP](https://aclanthology.org/P18-1128/), ACL 2018.

### Tiếng Việt

- Nguyen et al. [UIT-ViQuAD](https://aclanthology.org/2020.coling-main.233/), COLING 2020.
- Tran et al. [ViMedAQA](https://aclanthology.org/2024.acl-srw.31/), ACL SRW 2024.
- [ALQAC — Automated Legal Question Answering Competition](https://alqac.github.io/).
- Nguyen & Quan. [Vietnamese multi-domain IR benchmark/ViRE](https://github.com/longstnguyen/ViRE), 2026.
- [VMLU Benchmarks](https://aclanthology.org/2025.acl-long.563/), ACL 2025.

Các nguồn trên nên được dùng để xây related work và protocol; không sao chép conclusion của paper thành conclusion của luận văn.

---

## 20. Kết luận kế hoạch

Giá trị lớn nhất đang có không chỉ là ba adapter, mà là một bộ artifact đa miền đủ để thực hiện một nghiên cứu benchmark có kiểm soát. Công việc tiếp theo không phải “làm lại từ đầu”, mà là biến các artifact đó thành bằng chứng khoa học:

1. giữ nguyên và xác minh adapter/retriever;
2. xây test sạch, có nguồn và evidence;
3. so exact base với adapter dưới cùng RAG;
4. phân rã retriever/reader/end-to-end;
5. đo robustness đúng với tinh thần RAFT;
6. viết mọi kết luận từ raw result có thể truy ngược.

Nếu thực hiện đủ các phase trên, ngay cả trường hợp adapter hiện tại không thắng mọi baseline, luận văn vẫn có đóng góp rõ ràng: benchmark ba miền tiếng Việt, phân tích artifact `D*`-only so với imperfect retrieval, đánh giá chuyên biệt hóa adapter và một pipeline tái lập được. Đây là nền tảng vững hơn nhiều so với cố bảo vệ các bảng số liệu không có thực nghiệm.
