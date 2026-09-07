# Nhận xét EDA hard metrics — LAW calibration V1-G

> **ARCHIVE — oracle pilot, 07/09/2026:** tài liệu này không phải kết quả
> benchmark Lớp A và không được dùng để xếp hạng/kết luận hiệu quả RAFT.
> Benchmark chính đã chuyển sang retrieval thật R3/R5, prediction/score v2.

## 1. Phạm vi và provenance

Tài liệu này phân tích artifact:

```text
benchmark_artifacts/eda/hard/law_calibration_2fbbda582935
```

| Thành phần | Giá trị |
|---|---|
| Score dataset | `strongpear/vi_raft_scores_v1` |
| Config / split | `hard` / `law_calibration` |
| Exact score revision | `2fbbda58293525bafbe1f905aaef1715fe66feb5` |
| Prediction revision | `fe68cec08ce048a9f40381182c2a5b9c4f265b28` |
| Golden benchmark revision | `8037679f6333fd7478e6ede0de95eb235b2634b1` |
| Hard metric protocol | `vi_hard_metrics_v1` |
| EDA protocol | `vi_raft_hard_eda_v1` |
| Evaluation view | `V1-G`: question + duy nhất golden context |
| Benchmark subset | Calibration, 200 benchmark IDs |
| Candidate coverage | 10 model keys, 200 score rows/model, tổng 2.000 rows |
| Primary checkpoint | `last-full-epoch` |

Audit artifact đạt yêu cầu:

- mọi model có cùng đúng 200 `benchmark_id`;
- paired membership PASS;
- đủ B0, L0 và best/last của S1–S4;
- không có score giả cho model chưa chạy;
- S5–S7, so sánh 3D-vs-5D, CoT ablation và test-time Top-k được ghi
  `missing/skipped` đúng cách.

Do đó các hình và CSV nhất quán về mặt kỹ thuật. Giới hạn của kết quả nằm ở
phạm vi thí nghiệm, không nằm ở lỗi EDA.

## 2. Kết luận ngắn

Nhận xét quick look rằng các đường S1–S4 không cách xa nhau là **đúng**, nhưng
chưa nên diễn giải thành “RAFT không hiệu quả”. Kết quả hiện tại cho thấy ba
điểm tách biệt:

1. **Fine-tuning theo domain mang lại cải thiện rất lớn so với pretrained B0.**
   Tất cả L0/S1–S4 vượt B0 khoảng 39–55 điểm phần trăm trên các lexical metric.
2. **Trong clean oracle view `V1-G`, L0 Q+G đang tốt hơn S1–S4 trên Token F1,
   ROUGE-L và chrF2++.** Việc thêm distractor/P-mix chưa tạo lợi ích trong điều
   kiện test không có distractor.
3. **Giữa S1–S4, P100 và P80 gần như ngang nhau; P60/P40 giảm nhẹ.** Dữ liệu
   calibration gợi ý giảm tỷ lệ mẫu có G xuống dưới 80% có thể làm yếu năng lực
   bám sát reference trên clean context, nhưng đây chưa phải kết luận final.

Nói chính xác nhất ở thời điểm này:

> Domain SFT đã thành công rõ ràng. Lợi ích riêng của distractor-aware RAFT và
> P-mix chưa được chứng minh trên `V1-G`; cần các view có nhiễu `V3-G2H`,
> `V5-G4H`, retrieval thật `R3/R5` và missing-gold `N3/N5` để kiểm tra đúng giả
> thuyết mà các kịch bản RAFT được thiết kế để giải quyết.

## 3. Kết quả primary checkpoint

Các giá trị dưới đây dùng `last-full-epoch`, đúng policy đã đăng ký trước.

| Model | Normalized EM | Token F1 | ROUGE-L F1 | chrF2++ | Đúng format | Không truncate | Answer/reference length |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 Base | 0,0% | 26,60% | 24,59% | 34,55% | 37,0% | 45,0% | 11,66× |
| L0 Q+G | 11,0% | **81,80%** | **79,95%** | **78,02%** | 100% | 100% | 1,04× |
| S1 P100-3D | 11,0% | 78,99% | 75,03% | 75,37% | 100% | 100% | 1,04× |
| S2 P80-3D | **12,5%** | 78,83% | 74,91% | 75,35% | 99,0% | 99,0% | 1,16× |
| S3 P60-3D | 10,0% | 77,29% | 73,53% | 73,77% | 99,5% | 99,5% | 1,11× |
| S4 P40-3D | 11,0% | 77,17% | 73,31% | 73,71% | 98,0% | 98,0% | 1,30× |

![Tổng quan hard metrics](../benchmark_artifacts/eda/hard/law_calibration_2fbbda582935/01_primary_hard_metrics_by_scenario.png)

### 3.1. B0 → L0: hiệu ứng lớn nhất hiện quan sát được

So với B0, L0 cải thiện:

- Normalized EM: `+11,0` điểm phần trăm;
- Token F1: `+55,20` điểm phần trăm;
- ROUGE-L F1: `+53,95` điểm phần trăm;
- chrF2++: `+43,48` điểm phần trăm.

Win/tie/loss theo từng benchmark ID củng cố rằng đây không chỉ là một vài
outlier kéo mean lên: L0 thắng B0 trên 97,5% câu, hòa 0,5% và thua 2,0% theo
Token F1.

Kết quả này là bằng chứng tốt cho luận điểm **domain adaptation và SFT output
format có giá trị**. Tuy vậy, nó chưa tách được bao nhiêu gain đến từ tri thức
domain và bao nhiêu đến từ việc model học cách trả lời ngắn, đúng marker.

### 3.2. Vì sao B0 thấp bất thường?

B0 không chỉ kém về nội dung lexical mà còn có hành vi sinh khác hoàn toàn:

- 55% output kết thúc vì length limit;
- chỉ 37% tuân thủ strict output format;
- trung bình 504,49 candidate tokens;
- answer dài gấp 11,66 lần reference;
- Token recall vẫn cao `0,832`, nhưng precision chỉ `0,202`.

Điều này cho thấy B0 thường sinh rất dài, bắt được nhiều token của reference
nhưng thêm quá nhiều nội dung. Các model fine-tuned đưa output về khoảng 50–65
token và tỷ lệ answer/reference gần 1. Đây là một cải thiện thực tế quan trọng,
nhưng hard lexical score của B0 đồng thời bị ảnh hưởng bởi format và verbosity.

![Độ tin cậy format và generation](../benchmark_artifacts/eda/hard/law_calibration_2fbbda582935/04_format_and_generation_reliability.png)

## 4. L0 so với các kịch bản RAFT 3-doc

Trên ba lexical metric chính, L0 là model tốt nhất của snapshot hiện tại:

| Contrast | Δ Token F1 | Δ ROUGE-L F1 | Δ chrF2++ |
|---|---:|---:|---:|
| S1 P100 − L0 | −2,81 pp | −3,51 pp | −2,65 pp |
| S2 P80 − L0 | −2,97 pp | −5,04 pp | −2,68 pp |
| S3 P60 − L0 | −4,51 pp | −6,42 pp | −4,26 pp |
| S4 P40 − L0 | −4,62 pp | −6,64 pp | −4,32 pp |

Paired win/tie/loss Token F1 khi lấy L0 làm mốc:

| Model | Thắng L0 | Hòa L0 | Thua L0 |
|---|---:|---:|---:|
| S1 P100 | 27,0% | 23,0% | 50,0% |
| S2 P80 | 29,0% | 23,5% | 47,5% |
| S3 P60 | 24,5% | 24,0% | 51,5% |
| S4 P40 | 26,0% | 19,5% | 54,5% |

S1–S4 vẫn thắng L0 trên khoảng một phần tư số câu, nên không phải mọi output
đều tệ hơn. Tuy nhiên mean và paired distribution đều chưa cho thấy RAFT model
vượt L0 ở clean `V1-G`.

Đây là kết quả hợp lý về mặt phân phối input:

- L0 được train trực tiếp với `Q + G`, gần đúng input `V1-G` lúc test;
- S1 được train với `Q + G + D1 + D2`;
- S2–S4 còn có một tỷ lệ mẫu không chứa G;
- `V1-G` loại toàn bộ distractor, nên không đặt model vào điều kiện mà
  distractor-aware training dự kiến mang lại lợi thế.

Vì vậy không nên viết “RAFT làm model tệ hơn” từ kết quả này. Cách diễn đạt phù
hợp là: **có dấu hiệu trade-off nhỏ về lexical fit trên clean oracle context;
lợi ích robustness vẫn chưa được đo**.

## 5. P-sweep P100/P80/P60/P40

![P-sweep 3 documents](../benchmark_artifacts/eda/hard/law_calibration_2fbbda582935/02_p_sweep_3docs_raft_style.png)

### 5.1. P80 gần như ngang P100

S2 P80 so với S1 P100:

- Normalized EM: `+1,5` điểm phần trăm;
- Token F1: `−0,16` điểm phần trăm;
- ROUGE-L F1: `−0,11` điểm phần trăm;
- chrF2++: `−0,03` điểm phần trăm.

Trên từng câu theo Token F1, S2 thắng S1 38,0%, hòa 29,0% và thua 33,0%.
Chênh lệch mean gần bằng 0. Với hard metrics hiện tại, chưa có lý do để tuyên
bố P80 hơn P100 hoặc ngược lại.

### 5.2. P60 và P40 giảm nhẹ so với P100

So với S1 P100:

- S3 P60 giảm khoảng `1,50–1,70` điểm phần trăm trên ba lexical metrics;
- S4 P40 giảm khoảng `1,67–1,82` điểm phần trăm;
- S3 và S4 gần như ngang nhau: chênh Token F1 chỉ `0,11` điểm phần trăm.

Mẫu hình hiện tại gợi ý một plateau P80–P100, sau đó giảm nhẹ khi P xuống
P60/P40. Một giả thuyết hợp lý là tỷ lệ no-gold cao hơn làm giảm mức bám sát
golden reference khi test luôn cung cấp G. Giả thuyết này cần được kiểm tra trên
final và trên view nhiễu; không được chọn P80 làm optimum chỉ từ calibration.

### 5.3. Vì sao line plot trông rất phẳng?

Có hai nguyên nhân cùng lúc:

1. Gap thực giữa S1–S4 đúng là nhỏ, tối đa khoảng 1,8 điểm phần trăm trên các
   core lexical metrics.
2. Trục y `[0,1]` và đường B0 được giữ trong hình để thể hiện gain tổng thể,
   khiến gap nhỏ giữa các fine-tuned model bị nén thị giác.

Khi viết report nên giữ figure full-scale để cho thấy B0 → fine-tuned, đồng
thời bổ sung một figure zoom hoặc heatmap delta lấy L0/S1 làm mốc để trình bày
P-sweep. Không nên chỉ zoom mà bỏ B0 vì sẽ làm chênh lệch nhỏ trông lớn quá mức.

## 6. Paired bootstrap bổ sung

Để kiểm tra quick look, một audit bổ sung đã resample theo cùng 200
`benchmark_id`, 10.000 bootstrap samples, seed `20260906`. Các khoảng dưới đây
là **exploratory 95% bootstrap CI trên calibration**, không phải kiểm định final
được đăng ký trước.

| Contrast | Δ Token F1, 95% CI | Δ ROUGE-L F1, 95% CI | Δ chrF2++, 95% CI |
|---|---:|---:|---:|
| L0 − B0 | +55,20 `[+51,45; +58,75]` | +53,95 `[+50,22; +57,60]` | +43,48 `[+39,76; +47,21]` |
| S1 − L0 | −2,81 `[−4,24; −1,46]` | −3,51 `[−5,26; −1,87]` | −2,65 `[−4,13; −1,22]` |
| S2 − S1 | −0,16 `[−1,47; +1,15]` | −0,11 `[−1,72; +1,51]` | −0,03 `[−1,34; +1,27]` |
| S3 − S1 | −1,70 `[−3,09; −0,35]` | −1,50 `[−3,08; +0,06]` | −1,61 `[−2,99; −0,26]` |
| S4 − S1 | −1,82 `[−3,52; −0,18]` | −1,72 `[−3,57; +0,12]` | −1,66 `[−3,17; −0,19]` |

Diễn giải thận trọng:

- gain L0 so với B0 rất lớn và ổn định trên calibration;
- P80 và P100 không phân biệt được bằng ba metric này;
- P60/P40 có dấu hiệu giảm nhỏ trên Token F1 và chrF2++ so với P100;
- không dùng các CI này để tuyên bố significance chính thức vì calibration đã
  được dùng để xây và quan sát protocol.

Normalized EM củng cố sự không ổn định của ranking: S2 cao nhất 12,5%, nhưng
S2 − S1 chỉ `+1,5` điểm phần trăm với bootstrap CI `[−1,0; +4,0]`. EM tuyệt đối
chỉ 10–12,5% ở các model fine-tuned, phù hợp với việc reference answer có thể
được diễn đạt theo nhiều cách và cho thấy không nên lấy EM làm metric chính.

## 7. Metric chuyên biệt

![Metric chuyên biệt](../benchmark_artifacts/eda/hard/law_calibration_2fbbda582935/05_answer_type_metrics.png)

### 7.1. Yes/No

Chỉ có `n=4` câu applicable/model. Điểm 0,75 và 1,00 tương ứng khác nhau đúng
một câu, nên không đủ để xếp hạng hay suy luận xu hướng.

### 7.2. Numeric F1

Có `n=83`, đủ để dùng như diagnostic ban đầu:

| Model | Numeric F1 |
|---|---:|
| B0 | 0,265 |
| L0 | **0,826** |
| S1 | 0,746 |
| S2 | 0,755 |
| S3 | 0,717 |
| S4 | 0,699 |

L0 tiếp tục dẫn đầu. S1 và S2 gần nhau; P60/P40 thấp hơn. Đây có thể là dấu
hiệu no-gold ratio cao làm model kém bám các con số cụ thể trong G, nhưng cần
error analysis để phân biệt sai số, sai điều/khoản và số được diễn đạt khác.

### 7.3. Legal citation F1

Chỉ có `n=8` câu applicable/model:

- L0: `0,729`;
- B0: `0,636`;
- S1/S2/S3: `0,604`;
- S4: `0,479`.

Không nên kết luận model nào trích dẫn luật tốt hơn từ tám câu. Kết quả này chủ
yếu chỉ ra rằng final benchmark hoặc một legal citation audit subset cần nhiều
case có Điều/Khoản/Điểm hơn nếu citation là đóng góp quan trọng của luận văn.

## 8. Best-eval-loss so với last-full-epoch

![Checkpoint sensitivity](../benchmark_artifacts/eda/hard/law_calibration_2fbbda582935/08_best_vs_last_checkpoint_sensitivity.png)

Mọi chênh lệch best-minus-last trên ba core metrics đều nhỏ hơn `0,6` điểm phần
trăm. Paired bootstrap CI đều cắt qua 0, ngoại trừ một chênh lệch EM nhỏ của S2
có biên dưới bằng 0.

Không có checkpoint role nào thắng nhất quán:

- S1: last nhỉnh hơn best;
- S2: best nhỉnh hơn last;
- S3/S4: kết quả trộn lẫn theo metric.

Điều này ủng hộ policy đã chốt:

- dùng `last-full-epoch` cho primary comparisons;
- giữ `best-eval-loss` làm sensitivity analysis;
- không đổi checkpoint chính hậu nghiệm theo metric đẹp nhất.

## 9. Những điều chưa được phép kết luận

Kết quả này **không đủ** để kết luận:

- RAFT nói chung không hiệu quả;
- P80 là tỷ lệ tối ưu;
- 3 documents tốt hơn hoặc kém hơn 5 documents;
- CoT tốt hơn Answer-only;
- model nào tốt nhất trên RAG thực tế;
- kết quả LAW có thể khái quát sang medical/wiki;
- một câu có lexical score cao là correct/faithful về pháp lý.

Lý do:

1. Chỉ có `V1-G`, được định nghĩa là oracle reader diagnostic.
2. Chưa có S5–S7 trong score revision này.
3. Chỉ dùng 200 calibration rows, chưa mở 800 final rows.
4. Hard metrics chủ yếu đo bề mặt lexical; chưa có LLM judge/human audit.
5. Yes/No và citation subset quá nhỏ.

Trong [RAFT paper](../paper/2403.10131v2.pdf), P-sweep được phân tích trong
thiết lập test có golden document đi cùng distractors. Kết quả hiện tại của luận
văn test P-sweep trên duy nhất G, nên giống nhau về ý tưởng quét P nhưng chưa
tương đương về điều kiện robustness.

## 10. Các bước tiếp theo được ưu tiên bởi kết quả này

### Ưu tiên 1 — đo đúng lợi ích distractor-aware training

Chạy cùng B0/L0/S1–S4, cùng 200 LAW calibration IDs trên:

1. `V3-G2H`: G + 2 hard distractors, đối chứng trực tiếp cho 3-doc training;
2. `V5-G4H`: kiểm tra generalization khi nhiễu tăng;
3. `R3/R5`: retrieval thật, dùng làm headline end-to-end sau khi protocol khóa;
4. `N3/N5`: xem P-mix giúp thế nào khi retriever không đưa G vào context.

Nếu S1–S4 vượt L0 trên noisy/retrieved views trong khi L0 thắng nhẹ trên
`V1-G`, đó sẽ là một kết quả nghiên cứu có giá trị: distractor-aware training
đổi một phần clean-context fit lấy robustness. Nếu vẫn không vượt L0, khi đó mới
có cơ sở mạnh hơn để nghi ngờ recipe/dataset.

### Ưu tiên 2 — hoàn tất candidate coverage

Append hard scores của:

- S5 P100-5DOCS;
- S6 P80-5DOCS CoT+A;
- S7 P80-5DOCS Answer-only.

Khi đó mới kích hoạt được 3D-vs-5D và CoT ablation.

### Ưu tiên 3 — bổ sung figure làm rõ gap nhỏ

Giữ figure full-scale có B0, đồng thời thêm:

- heatmap delta so với L0;
- heatmap/dot plot delta so với S1 P100;
- P-sweep zoom panel có cảnh báo calibration;
- paired CI/error bars trên final set.

### Ưu tiên 4 — LLM judge và human audit

Hard metrics đã phát hiện rõ vấn đề verbosity/format nhưng chưa trả lời được:

- đáp án có đúng pháp lý không;
- có được G hỗ trợ không;
- có thêm thông tin không được context chứng minh không;
- reasoning có dùng đúng evidence hay không.

Do đó LLM judge vẫn cần thiết, nhưng nên được calibration sau khi các
controlled noisy views đã tồn tại để rubric được kiểm tra trên đúng loại lỗi mà
RAFT hướng tới.

## 11. Đoạn nhận xét có thể tái sử dụng cho bản thảo luận văn

> Trên tập LAW calibration gồm 200 câu hỏi và oracle view chỉ chứa golden
> context, mọi mô hình đã fine-tune đều vượt đáng kể pretrained Llama 3.1-8B.
> So với pretrained base, mô hình Q+G tăng 55,20 điểm phần trăm Token F1, 53,95
> điểm ROUGE-L F1 và 43,48 điểm chrF2++, đồng thời giảm tỷ lệ sinh bị cắt từ 55%
> xuống 0%. Tuy nhiên, các mô hình được huấn luyện với distractor chưa vượt mô
> hình Q+G trong điều kiện clean context. Trong nhóm ba documents, P80 gần như
> tương đương P100, trong khi P60 và P40 giảm nhẹ khoảng 1,6–1,8 điểm phần trăm
> so với P100 trên một số lexical metrics. Kết quả này chưa phủ định hiệu quả
> của RAFT vì `V1-G` không chứa distractor và chỉ đóng vai trò oracle reader
> diagnostic. Lợi ích về khả năng chống nhiễu cần được đánh giá tiếp trên các
> controlled views có hard distractors và trên retrieval end-to-end.

Đoạn trên chỉ là bản nháp calibration. Không chuyển nguyên văn thành kết luận
final trước khi có LAW final, medical/wiki, LLM judge và các retrieval/noisy
views.
