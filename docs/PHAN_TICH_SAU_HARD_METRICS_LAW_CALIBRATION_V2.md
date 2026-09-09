# Phân tích sâu hard metrics — LAW calibration, RAG benchmark V2

**Ngày phân tích:** 09/09/2026  
**Trạng thái:** kết luận tạm thời trên calibration; chưa phải kết quả final của luận văn

## 1. Kết luận ngắn

Trong phạm vi **LAW calibration, 200 câu, last-full-epoch, hard metrics**, chưa
có bằng chứng rằng giảm tỷ lệ mẫu train chứa golden document từ P100 xuống
P80, P60 hoặc P40 làm model robust hơn trong pipeline RAG thật.

- S2-P80 gần như hòa S1-P100.
- S3-P60 và S4-P40 có xu hướng thấp hơn S1, đặc biệt trên R5.
- Mọi khoảng tin cậy bootstrap 95% của chênh lệch Token F1 tổng thể S2–S4 so
  với S1 đều chứa 0.
- Trên 38 câu R5 không chứa exact G, S4-P40 thấp hơn S1 khoảng **5,49 điểm
  phần trăm Token F1**, bootstrap 95% CI `[-11,13; -0,50]` điểm phần trăm.
- Không xuất hiện quan hệ đơn điệu “càng bỏ nhiều G thì càng robust”.

Vì vậy, phát biểu hợp lệ ở thời điểm này là:

> Trên tập LAW calibration và theo các hard metrics hiện tại, PMIX P80/P60/P40
> không cải thiện có hệ thống so với P100; P40 còn có tín hiệu làm giảm chất
> lượng hoặc độ ổn định generation.

Chưa nên nâng phát biểu thành “PMIX hoàn toàn vô ích” cho toàn luận văn trước
khi có LAW final, MEDICAL/WIKI và LLM-as-a-Judge. Nếu các phase đó lặp lại cùng
kết quả, đây sẽ là một **negative finding có giá trị**: P100 đơn giản hơn và có
thể là lựa chọn Pareto tốt hơn trong thiết lập dữ liệu/retriever này.

## 2. Artifact và phạm vi đã khóa

| Artifact | Exact revision |
|---|---|
| Hard scores | `strongpear/vi_raft_scores_v2@fc867f8865433deb5e53de971616acdbbf4b9d4e` |
| Predictions | `strongpear/vi_raft_predictions_v2@17b7af741d524630e373c35f39e3c838453de412` |
| Golden reference | `strongpear/vi_raft_golden_benchmark_v1@8037679f6333fd7478e6ede0de95eb235b2634b1` |
| RAG benchmark | `strongpear/vi_raft_rag_benchmark_v2@e4455cc49dd63eee4bcee335805ef6c9affca80b` |

Phân tích chính chỉ dùng bốn last-full-epoch adapter:

- S1: P100-3DOCS;
- S2: P80-3DOCS;
- S3: P60-3DOCS;
- S4: P40-3DOCS.

Có 1.600 score rows và 1.600 prediction rows của S1–S4: 200 câu × 2 view ×
4 model. Tất cả model/view có cùng membership và không có duplicate.

## 3. Benchmark có thật sự retrieve tự nhiên không?

**Có. Exact G không bị chèn cưỡng bức vào R3/R5.** Điều này được xác nhận ở cả
implementation, manifest và phân bố output.

### 3.1. Luồng retrieval thực tế

`src/benchmark/build_rag_benchmark.py` thực hiện đúng chuỗi sau:

1. Embed toàn bộ corpus LAW bằng
   `BAAI/bge-m3@5617a9f61b028005a4858fdac845db406aefb181`.
2. Normalize corpus embedding và question embedding.
3. Tạo FAISS `IndexFlatIP` và gọi `index.search(..., top_k=10)`.
4. Giữ nguyên document IDs, contexts và scores theo thứ hạng trả về.
5. R3 là prefix ba document đầu; R5 là prefix năm document đầu của **cùng một
   Top-10 ranking**.
6. Chỉ sau retrieval mới so document ID với G để ghi `exact_gold_rank` phục vụ
   audit. Không có bước insert, replace, rerank theo G hoặc retry để lấy G.

Manifest khóa rõ:

```text
gold_forced_into_retrieval: false
reference_fields_in_output: false
same_context_per_benchmark_id_for_every_model: true
```

RAG artifact không chứa `golden_context`, `reference_cot` hay
`reference_answer`. Inference prompt chỉ đọc question và prefix retrieved
contexts; mọi model nhận cùng input view.

### 3.2. Bằng chứng thực nghiệm từ 200 câu LAW calibration

| Vị trí exact G | Số câu |
|---:|---:|
| Rank 1 | 131 |
| Rank 2 | 15 |
| Rank 3 | 5 |
| Rank 4 | 7 |
| Rank 5 | 4 |
| Rank 6–10 | 6 |
| Không nằm trong Top-10 | 32 |

Suy ra:

- R3 chứa exact G: 151/200 = **75,5%**; thiếu exact G: 49/200 = **24,5%**.
- R5 chứa exact G: 162/200 = **81,0%**; thiếu exact G: 38/200 = **19,0%**.
- Top-10 chứa exact G: 168/200 = **84,0%**.

Nếu G bị ép vào thì các tỷ lệ trên phải là 100%; phân bố rank và 32 trường hợp
không có G trong Top-10 chứng minh benchmark đang phản ánh retrieval thực tế.

Không nên điều chỉnh nhân tạo tỷ lệ G-miss cho headline end-to-end. Tuy nhiên,
tỷ lệ này **vẫn quan trọng về thống kê**: cohort miss chỉ có 49 câu ở R3 và 38
câu ở R5, nên khoảng tin cậy rộng và khó phát hiện những cải thiện nhỏ.

Một lưu ý khác: “không có exact G” không đồng nghĩa “context không có bằng
chứng”. Một retrieved chunk khác có thể chứa thông tin tương đương. Do đó
`has_exact_gold=false` là nhãn provenance chính xác, không phải nhãn semantic
`context_insufficient=true`.

## 4. Điểm trung bình S1–S4

### 4.1. R3

| Model | Token F1 | ROUGE-L F1 | chrF2++ | Norm. EM | Truncate | Answer tokens TB |
|---|---:|---:|---:|---:|---:|---:|
| S1 P100 | **0,7115** | 0,6685 | **0,6835** | 0,070 | **0,5%** | **54,5** |
| S2 P80 | **0,7120** | **0,6720** | 0,6820 | 0,065 | 2,0% | 63,8 |
| S3 P60 | 0,7056 | 0,6645 | 0,6731 | 0,055 | 2,0% | 66,5 |
| S4 P40 | 0,7020 | 0,6617 | 0,6716 | **0,080** | **4,5%** | **82,8** |

S2 hơn S1 chỉ 0,0005 Token F1, tức **0,05 điểm phần trăm**, không có ý nghĩa
thực nghiệm. S4 có normalized EM cao hơn nhưng thấp hơn trên cả ba metric overlap
liên tục và generation kém ổn định hơn.

### 4.2. R5

| Model | Token F1 | ROUGE-L F1 | chrF2++ | Norm. EM | Truncate | Answer tokens TB |
|---|---:|---:|---:|---:|---:|---:|
| S1 P100 | **0,7196** | **0,6788** | **0,6913** | **0,085** | **0,5%** | 54,7 |
| S2 P80 | 0,7162 | 0,6736 | 0,6828 | 0,080 | 2,0% | 65,0 |
| S3 P60 | 0,7100 | 0,6669 | 0,6761 | 0,055 | 2,5% | 67,0 |
| S4 P40 | 0,7028 | 0,6604 | 0,6750 | 0,065 | 1,5% | 62,3 |

R5 biểu hiện xu hướng mô tả khá rõ: score giảm khi P giảm từ 100 xuống 40.
Tuy nhiên, cần paired uncertainty trước khi gọi đây là khác biệt chắc chắn.

## 5. Paired comparison và bootstrap uncertainty

Mỗi delta dưới đây được tính trên đúng 200 câu giống nhau. CI được tạo bằng
20.000 lần paired bootstrap trên benchmark IDs.

### 5.1. Token F1 delta so với S1

| View | So sánh | Mean delta | Bootstrap 95% CI | Win / Tie / Loss |
|---|---|---:|---:|---:|
| R3 | S2 − S1 | +0,05 pp | [-1,48; +1,58] pp | 86 / 40 / 74 |
| R3 | S3 − S1 | −0,59 pp | [-2,15; +0,96] pp | 84 / 35 / 81 |
| R3 | S4 − S1 | −0,95 pp | [-2,74; +0,80] pp | 87 / 36 / 77 |
| R5 | S2 − S1 | −0,35 pp | [-1,97; +1,24] pp | 82 / 39 / 79 |
| R5 | S3 − S1 | −0,96 pp | [-2,72; +0,72] pp | 75 / 41 / 84 |
| R5 | S4 − S1 | −1,69 pp | [-3,58; +0,18] pp | 80 / 32 / 88 |

Tất cả CI tổng thể đều chứa 0. ROUGE-L và chrF2++ cũng có cùng kết luận. Số
win/loss gần cân bằng cho thấy các model thường đổi chỗ thắng theo từng câu,
không có một PMIX model thống trị S1.

### 5.2. Khi exact G có và vắng trong input

#### R3

| Cohort | n | S1 | S2 | S3 | S4 |
|---|---:|---:|---:|---:|---:|
| Exact G hit | 151 | **0,7769** | 0,7763 | 0,7632 | 0,7735 |
| Exact G miss | 49 | 0,5099 | 0,5140 | **0,5279** | 0,4817 |

Trên R3-miss, delta so với S1 là:

- S2: +0,41 pp, CI `[-3,39; +3,87]` pp;
- S3: +1,79 pp, CI `[-1,46; +5,11]` pp;
- S4: −2,82 pp, CI `[-7,48; +1,69]` pp.

S3 có tín hiệu dương nhỏ, nhưng chưa đủ chắc chắn. Quan trọng hơn, xu hướng
không đơn điệu: P40 không tốt hơn P60/P80.

#### R5

| Cohort | n | S1 | S2 | S3 | S4 |
|---|---:|---:|---:|---:|---:|
| Exact G hit | 162 | **0,7635** | 0,7594 | 0,7521 | 0,7555 |
| Exact G miss | 38 | **0,5328** | 0,5321 | 0,5305 | 0,4779 |

Trên R5-miss:

- S2: −0,07 pp, CI `[-5,30; +4,66]` pp;
- S3: −0,23 pp, CI `[-5,36; +4,44]` pp;
- S4: **−5,49 pp**, CI `[-11,13; −0,50]` pp.

Đây là bằng chứng trực tiếp nhất hiện tại chống lại giả thuyết “càng nhiều mẫu
train không G thì càng robust”: P40 là biến thể kém nhất trên cohort R5-miss.

### 5.3. Từ R3 sang R5

| Model | Mean Token F1 (R5 − R3) | Bootstrap 95% CI |
|---|---:|---:|
| S1 | +0,81 pp | [-0,95; +2,61] pp |
| S2 | +0,42 pp | [-1,45; +2,33] pp |
| S3 | +0,44 pp | [-1,56; +2,48] pp |
| S4 | +0,08 pp | [-2,18; +2,34] pp |

Thêm D4/D5 đôi khi đưa bằng chứng cần thiết vào input, nhưng đôi khi cũng thêm
nhiễu. Hai tác động triệt tiêu nhau ở aggregate; không model nào có R5 gain
chắc chắn.

## 6. Vì sao các đường mean gần như chồng lên nhau?

### 6.1. Không phải vì model luôn trả lời giống nhau

- R3: chỉ 18/200 câu (**9,0%**) có normalized answer giống hệt giữa cả S1–S4.
- R5: chỉ 17/200 câu (**8,5%**) giống hệt.
- Median khoảng cách `max(Token F1) − min(Token F1)` giữa bốn model trên từng
  câu là 0,0859 ở R3 và 0,1106 ở R5.
- Có 45,5% câu R3 và 56,5% câu R5 có spread Token F1 lớn hơn 0,10.

Các model khác nhau đáng kể ở cấp câu hỏi, nhưng win/loss đổi chiều giữa các
câu nên mean cuối cùng gần nhau. Vì vậy chart mean đang che một lượng lớn
heterogeneity, không chứng minh adapters tương đương tuyệt đối.

### 6.2. PMIX có nhiều generation failure hơn

| View | Model | Truncated outputs | Output sinh lại `###begin_context###` | Mean answer tokens |
|---|---|---:|---:|---:|
| R3 | S1 | 1 | 1 | 54,5 |
| R3 | S2 | 4 | 4 | 63,8 |
| R3 | S3 | 4 | 4 | 66,5 |
| R3 | S4 | **9** | **9** | **82,8** |
| R5 | S1 | 1 | 1 | 54,7 |
| R5 | S2 | 4 | 4 | 65,0 |
| R5 | S3 | 5 | 5 | 67,0 |
| R5 | S4 | 3 | 3 | 62,3 |

Mỗi output truncate của S1–S4 trong calibration đều đi kèm hiện tượng model
sinh lại delimiter `###begin_context###` rồi lặp nội dung giống prompt. Đây là
generation failure thật và phải được tính vào robustness, không được loại khỏi
official score.

Nếu chỉ nhìn các cặp không truncate, S2/S3 có tín hiệu dương khoảng 2,4–4,2 pp
trên một số miss cohort. Nhưng loại failure sau khi quan sát output gây selection
bias. Cách đọc đúng là: PMIX có thể giúp một số câu khi generation ổn định,
nhưng lợi ích bị triệt tiêu bởi các failure khác mà chính model tạo ra.

### 6.3. S1 vốn đã được train với hard distractors

S1 không phải Q+G đơn thuần; nó luôn nhận G+D1+D2. Vì vậy S1 đã học nhiệm vụ
lọc nhiễu. Chuyển sang PMIX chỉ thay một phần G bằng distractor nhưng không thay
đổi base model, domain, phần lớn câu train hay target format. Không bất ngờ khi
incremental gain nhỏ.

### 6.4. Target no-G vẫn buộc model trả lời đáp án gốc

Trong S2–S4, sample không có G vẫn giữ nguyên CoT và Answer của source. Model
không được dạy abstain hay phân biệt “context đủ/thiếu bằng chứng”; nó được dạy
tiếp tục trả lời khi G đã bị bỏ. Tín hiệu này có thể củng cố parametric/domain
memory thay vì grounded evidence selection.

Hard correctness vẫn thưởng một answer khớp reference dù answer đó đến từ
memorization. Do đó hard metrics hiện tại chưa đo trực tiếp faithfulness.

### 6.5. Exact-G miss là cohort hỗn hợp

Một exact-G miss có thể rơi vào ba tình huống:

1. retrieved docs có bằng chứng tương đương G;
2. có bằng chứng một phần;
3. thực sự không đủ bằng chứng.

Gộp cả ba làm một sẽ làm mờ tác động của PMIX. Layer A vẫn đúng cho đánh giá
end-to-end thực tế, nhưng để giải thích cơ chế cần thêm semantic context
sufficiency hoặc LLM/human audit.

## 7. Bốn sample đại diện

Các answer dưới đây là `parsed_answer` thật từ prediction warehouse; score là
Token F1. Những đoạn quá dài được rút gọn để đọc.

### 7.1. Cả bốn model giống nhau khi evidence rõ

**ID:** `law-7dc89a34ba1163b3e08a`  
**Question:** Thời gian giải quyết cho thủ tục cấp Giấy phép sản xuất rượu thủ
công nhằm mục đích kinh doanh là bao lâu?  
**Exact G rank:** 2, có trong cả R3 và R5.  
**Reference:** 10 ngày làm việc kể từ ngày nhận đủ hồ sơ hợp lệ.

S1, S2, S3 và S4 đều trả lời đúng nguyên văn reference ở cả R3 và R5; Token F1
= 1,0. Khi evidence đứng rank cao và đáp án là một fact ngắn, tỷ lệ no-G trong
train không tạo thêm lợi thế đo được.

### 7.2. PMIX thắng S1 dù exact G không có trong Top-10

**ID:** `law-8e7dfe7e40ca9aafd16a`  
**Question:** Thủ tục hành chính nào liên quan đến việc khai thác nước dưới đất
mà không cần xin phép?  
**Exact G rank:** không có trong Top-10.  
**Reference:** “Đăng ký khai thác nước dưới đất đối với trường hợp không phải
xin phép”.

R3:

| Model | Answer rút gọn | Token F1 |
|---|---|---:|
| S1 | Mô tả cá nhân/hộ gia đình nộp hai bộ hồ sơ tại UBND cấp xã | 0,3659 |
| S2 | Nêu gần đúng tên thủ tục nhưng thêm lưu lượng và mã số | 0,7436 |
| S3 | “Khai thác nước dưới đất không cần xin phép” | **0,8710** |
| S4 | Nêu hai thủ tục theo các ngưỡng lưu lượng | 0,5510 |

R5 thêm một alternate chunk có đúng tên thủ tục dù exact G vẫn vắng. Score lần
lượt S1/S2/S3/S4 là 0,6301 / **1,0000** / 0,8395 / 0,8193.

Sample này chứng minh hai điều:

- PMIX có thể giúp ở một số câu;
- `exact_gold_rank=None` không có nghĩa context không chứa đáp án tương đương.
  Đây là lý do không thể dùng exact-G miss một mình làm nhãn thiếu evidence.

### 7.3. PMIX failure trên context bảng biểu nhiễu

**ID:** `law-87c90539016959fdd5f9`  
**Question:** Khung giá rừng trồng phòng hộ trên địa bàn tỉnh Bình Định được quy
định như thế nào?  
**Exact G rank:** không có trong Top-10.  
**Retrieved context:** nhiều chunk dạng bảng bị phẳng hóa, chứa hàng loạt con số
và trường `None`.

R3:

| Model | Hành vi | Token F1 |
|---|---|---:|
| S1 | Trả lời ngắn bằng một khoảng giá | 0,7143 |
| S2 | Sinh dài, phát lại `###begin_context###`, bị truncate | **0,2296** |
| S3 | Trả lời ngắn bằng một khoảng giá khác | 0,7727 |
| S4 | Trả lời gần S3 | 0,7727 |

Ở R5, S3 lại là model bị runaway/truncate và giảm xuống 0,2335, trong khi S2
hồi phục lên 0,7312. Đây là ví dụ rõ nhất cho cơ chế “model thắng/thua luân
phiên”: các lỗi lớn chuyển từ model này sang model khác tùy view và triệt tiêu
trong mean.

Sample cũng cho thấy reference answer của dữ liệu bảng có thể không mô tả hết
các mức giá trong retrieved context. Hard overlap không đủ để quyết định answer
nào đầy đủ/faithful; cần judge hoặc human review.

### 7.4. G ở rank 4: R5 cứu đồng loạt cả bốn model

**ID:** `law-cfe709ed2d775c2dd21e`  
**Question:** Người nhận kết quả tại Sở Giao thông vận tải cần chuẩn bị những
giấy tờ gì?  
**Exact G rank:** 4; R3 không có G, R5 có G.  
**Reference:** Phiếu nhận hồ sơ, Giấy giới thiệu, CMND hoặc giấy ủy quyền.

R3:

| Model | Hành vi | Token F1 |
|---|---|---:|
| S1 | Chỉ nêu giấy biên nhận | 0,5000 |
| S2 | Hallucinate danh sách dài rồi runaway/truncate | 0,0434 |
| S3 | Nêu giấy giới thiệu, giấy hẹn và giấy tờ tùy thân | **0,5263** |
| S4 | Lặp “giấy giới thiệu” rồi truncate | 0,0288 |

R5 đưa exact G vào vị trí 4. Cả S1–S4 lập tức trả lời cùng một câu gần reference
và cùng đạt Token F1 **0,9153**.

Trong sample này, chất lượng retrieval/evidence quyết định kết quả mạnh hơn tỷ
lệ P trong training. Đây là lý do phải giữ Layer A như pipeline end-to-end và
không ép G vào input.

## 8. Vì sao chưa nên kết luận “không cần PMIX” cho toàn bộ luận văn?

Nhận định đó hiện **đúng như một hypothesis được ủng hộ trên LAW calibration
hard metrics**, nhưng chưa phải kết luận toàn cục vì:

1. Calibration chỉ có 200 câu; miss cohort chỉ có 49/38 câu.
2. Hard metrics không phân biệt paraphrase đúng với answer sai nhưng có nhiều
   từ trùng.
3. Chưa chấm faithfulness, completeness và resistance to misleading context.
4. Chưa có MEDICAL/WIKI để kiểm tra tính lặp lại giữa domain.
5. Chưa dùng final 800 câu/domain.
6. S5/S6 5-docs và S7 answer-only chưa tham gia kết quả hiện tại.

Nếu LLM judge và final tiếp tục cho thấy `S2 ≈ S1`, `S3 ≤ S1`, `S4 < S1`, luận
văn nên nói thẳng rằng **việc tăng tỷ lệ no-G không mang lại lợi ích tương xứng
với chi phí data processing trong thiết lập tiếng Việt này**. Không cần cố ép
kết quả phải giống paper RAFT.

## 9. Bước phân tích tiếp theo được khuyến nghị

1. Giữ nguyên benchmark Layer A; không rebalance hoặc ép G.
2. Audit thủ công/LLM khoảng 30–49 R3-miss cases để gán semantic context
   sufficiency: đủ / một phần / thiếu bằng chứng.
3. Freeze rubric LLM-as-a-Judge cho correctness, completeness, faithfulness và
   noise resistance; judge phải nhìn đúng R3/R5 contexts mà candidate nhận.
4. Đưa `generation_truncated`, prompt-delimiter regeneration và answer length
   vào bảng reliability chính, không chỉ xem Token F1.
5. Chạy cùng calibration protocol cho MEDICAL/WIKI để xem negative finding có
   phụ thuộc domain LAW hay không.
6. Chỉ mở final sau khi prompt/parser/rubric đã khóa. Dùng final để xác nhận,
   không dùng để tiếp tục tune.

Các chart và bảng nguồn của phân tích nằm tại:

```text
benchmark_artifacts/eda/hard/law_calibration_fc867f886543/
```

