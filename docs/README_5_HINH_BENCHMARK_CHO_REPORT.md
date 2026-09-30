# Năm hình benchmark chính cho báo cáo luận văn

Tài liệu này khóa năm **câu hỏi thực nghiệm cấp độ hình vẽ** dùng để viết
phần kết quả của luận văn. Đây không phải năm sample định tính; năm sample đã
được giữ riêng tại `PHAN_TICH_5_CASE_LLM_JUDGE_CHO_REPORT.md`.

## 1. Phạm vi và quy ước đọc

- Kết quả LLM-as-a-Judge hiện đã hoàn tất cho `LAW final` và `WIKI final`, mỗi
  domain có 800 benchmark IDs, hai view R3/R5 và 16 model/checkpoint.
- `MEDICAL` sẽ được điền vào cùng bộ hình sau khi judge output hoàn tất. Vì vậy
  claim liên-domain dưới đây đang được khóa theo LAW/WIKI và phải kiểm tra lại
  với MEDICAL trước khi viết câu kết luận cuối cùng cho cả ba domain.
- Judge: `gpt-4o-mini-2024-07-18`; điểm official dùng policy `diagnostic`, trong
  đó response judge lỗi đã nhận failure penalty cố định và không bị xóa.
- Mọi delta đã được căn chiều lợi ích: số dương luôn ủng hộ biến thể đang xét;
  riêng `domain_risk` đã được đảo dấu vì điểm gốc thấp hơn mới tốt hơn.
- Dấu `*` nghĩa là paired bootstrap CI 95% không cắt 0. Không dùng dấu `*` như
  một kiểm định giả thuyết độc lập hay tuyên bố quan hệ nhân quả tuyệt đối.
- Headline dùng checkpoint `last-full-epoch`, trừ B0 (`base-model`) và L0
  (`legacy-final`). Best-eval checkpoint chỉ dùng phân tích độ nhạy phụ.

## 2. Năm hình được chọn

| Thứ tự report | Câu hỏi | Hình headline | Vai trò |
|---:|---|---|---|
| 1 | Fine-tuning có cải thiện so với pretrained base không? | `10_finetuning_gain_vs_base_paired_delta` | Kết quả dương chính của luận văn |
| 2 | Giảm tỷ lệ mẫu có golden context từ P100 xuống P80/P60/P40 có tăng robustness không? | `09_p_sweep_by_context_sufficiency` | Phân tích PMIX và độ nhạy theo context |
| 3 | Train 5 documents có tốt hơn 3 documents không? | `07_train_document_count_paired_delta` | Ablation chi phí/hiệu quả lúc train |
| 4 | Target CoT+A có tốt hơn Answer-only không? | `06_cot_vs_answer_only_paired_delta` | Ablation vai trò CoT |
| 5 | Tăng context infer từ R3 lên R5 có cải thiện không? | `11_r5_vs_r3_paired_delta` | Ablation chi phí/hiệu quả lúc inference |

Thứ tự này đi từ câu hỏi quan trọng nhất — fine-tuning có tạo giá trị hay
không — tới các quyết định thiết kế cụ thể. Nó cũng tách rõ **số document lúc
train** ở Hình 3 và **Top-k lúc infer** ở Hình 5.

## 3. Hình 1 — Fine-tuning so với pretrained base

### Câu hỏi nghiên cứu

Các mô hình đã fine-tune theo dữ liệu domain/RAFT có tốt hơn B0
`meta-llama/Llama-3.1-8B` chưa fine-tune hay không?

### Artifact

- LAW: `benchmark_artifacts/official/eda/llm/law_final_v6/10_finetuning_gain_vs_base_paired_delta.png`
- WIKI: `benchmark_artifacts/official/eda/llm/wiki_final_v6/10_finetuning_gain_vs_base_paired_delta.png`
- Số liệu: `finetuning_vs_base_summary.csv` trong hai thư mục trên.
- Bằng chứng hard-metric bổ trợ: `benchmark_artifacts/official/eda/hard/<domain>_final/03_delta_vs_base_heatmap.png` và `delta_vs_base.csv`.

### Phát hiện đã quan sát

- LAW R3: S1–S7 tăng correctness khoảng `+1.66` đến `+1.87`; WIKI R3 tăng
  khoảng `+1.29` đến `+1.42` điểm so với B0.
- Tất cả S1–S7 trên LAW/WIKI, cả R3 và R5, đều có delta dương và CI 95% không
  cắt 0 trên sáu metric đã căn chiều.
- Hard metrics đồng thuận mạnh: token-F1 tăng khoảng `+54.7` đến `+57.3` điểm
  phần trăm ở LAW và `+51.9` đến `+54.5` điểm phần trăm ở WIKI.

### Claim được phép viết

> Trong thiết lập benchmark RAG tiếng Việt hiện tại, supervised fine-tuning
> theo domain tạo cải thiện lớn và nhất quán so với pretrained base trên cả
> semantic judge metrics và hard overlap metrics.

### Không được overclaim

B0 là pretrained base, không phải một generic instruction-tuned control. Vì
vậy chênh lệch này gồm cả hiệu ứng học định dạng/instruction và học dữ liệu
domain; nó **không tự chứng minh toàn bộ gain là do riêng cơ chế RAFT**. Việc
S1–S7 chỉ hơn/kém L0 khá ít phải được trình bày riêng khi bàn về giá trị tăng
thêm của distractor training.

## 4. Hình 2 — P-sweep theo mức đầy đủ của retrieved context

### Câu hỏi nghiên cứu

Trong nhóm train 3 documents, việc giảm tỷ lệ mẫu chứa golden context từ P100
sang P80/P60/P40 có giúp model chống trường hợp retriever trả context thiếu
hay không?

### Artifact

- LAW: `benchmark_artifacts/official/eda/llm/law_final_v6/09_p_sweep_by_context_sufficiency.png`
- WIKI: `benchmark_artifacts/official/eda/llm/wiki_final_v6/09_p_sweep_by_context_sufficiency.png`
- Số liệu và cỡ mẫu: `context_stratified_p_sweep.csv`.
- Hình mean tổng quát bổ trợ: `03_p_sweep_3docs.png`.

### Phát hiện đã quan sát

- LAW: P100 nhìn chung mạnh nhất ở cả context insufficient, partial và
  sufficient. Ví dụ correctness R3/insufficient tăng từ `1.96` ở P40 lên
  `2.38` ở P100.
- WIKI R3 có tín hiệu cục bộ cho P80 khi context insufficient (`2.63`, n=38)
  hoặc partial (`3.36`, n=33), nhưng các nhóm này nhỏ; ở context sufficient
  (n=727), P100 vẫn cao nhất (`4.29`).
- Không có một P thấp hơn nào thắng nhất quán giữa domain, view, context
  stratum và metric.

### Claim được phép viết

> Việc chủ động bỏ golden context theo PMIX không tạo robustness phổ quát.
> P100 là mặc định ổn định hơn; P80 chỉ cho lợi ích cục bộ ở một số nhóm context
> thiếu của WIKI và cần được xem là hiệu ứng phụ thuộc domain.

### Không được overclaim

Không được kết luận P80 “tốt nhất” từ một mean của nhóm n=33 hoặc n=38. Hình
này phân tầng bằng chính context judge nên phải đọc kèm CI và cỡ mẫu; đây là
phân tích tương tác, không phải bằng chứng rằng thay đổi P trực tiếp làm
retriever tốt hơn.

## 5. Hình 3 — Train 5 documents so với 3 documents

### Câu hỏi nghiên cứu

Giữ cùng tỷ lệ P và target CoT+A, tăng số document lúc train từ 3D lên 5D có
mang lại lợi ích đủ rõ để bù chi phí train hay không?

### Artifact

- LAW: `benchmark_artifacts/official/eda/llm/law_final_v6/07_train_document_count_paired_delta.png`
- WIKI: `benchmark_artifacts/official/eda/llm/wiki_final_v6/07_train_document_count_paired_delta.png`
- Số liệu: các comparison `p100_5docs_vs_3docs` và
  `p80_5docs_vs_3docs` trong `paired_ablation_summary.csv`.
- Hard-metric bổ trợ: `benchmark_artifacts/official/eda/hard/<domain>_final/09_train_document_count_ablation.png`.

### Phát hiện đã quan sát

- LAW P100/R3: 5D thấp hơn 3D ở correctness `-0.089`, completeness `-0.063`
  và benefit-aligned domain risk `-0.094`; CI 95% của cả ba đều dưới 0.
- P80: phần lớn CI cắt 0, tức chưa có gain nhất quán từ 5D.
- WIKI chỉ xuất hiện vài suy giảm cục bộ, như completeness P100/R5 `-0.066`
  và domain risk P80/R3 `-0.071`; không có mẫu hình 5D thắng ổn định.

### Claim được phép viết

> Với model 8B, retriever và ngân sách context của nghiên cứu này, tăng từ 3D
> lên 5D lúc train không cải thiện nhất quán và đôi khi làm giảm chất lượng.
> Cấu hình 3D là lựa chọn mặc định hiệu quả chi phí hơn.

### Không được overclaim

Không viết rằng 5D luôn có hại cho mọi model/RAG pipeline. Kết luận chỉ áp dụng
cho cặp 3D–5D, retriever, dữ liệu và giới hạn token hiện tại; nghiên cứu không
quét các mốc document khác.

## 6. Hình 4 — CoT+A so với Answer-only

### Câu hỏi nghiên cứu

Giữ cùng P80 và 5 documents, việc huấn luyện target gồm CoT+A có tốt hơn chỉ
huấn luyện Answer hay không?

### Artifact

- LAW: `benchmark_artifacts/official/eda/llm/law_final_v6/06_cot_vs_answer_only_paired_delta.png`
- WIKI: `benchmark_artifacts/official/eda/llm/wiki_final_v6/06_cot_vs_answer_only_paired_delta.png`
- Số liệu: comparison `cot_vs_answer_only` trong `paired_ablation_summary.csv`.
- Hard-metric bổ trợ: `benchmark_artifacts/official/eda/hard/<domain>_final/10_cot_vs_answer_only_ablation.png`.

### Phát hiện đã quan sát

- LAW R3: CoT có gain nhỏ nhưng có CI dương ở correctness `+0.070` và
  completeness `+0.079`; các metric còn lại và R5 chủ yếu cắt 0.
- WIKI R3: answer relevance giảm `-0.073` với CI 95% dưới 0; hầu hết metric
  còn lại không phân biệt rõ hai target.
- Tác động CoT nhỏ hơn rất nhiều so với gain fine-tuning so với B0 và đổi dấu
  theo domain.

### Claim được phép viết

> CoT không tạo lợi ích phổ quát: nó hỗ trợ nhẹ cho câu trả lời pháp luật ở R3
> nhưng không tái hiện trên WIKI. Quyết định dùng CoT nên phụ thuộc domain và
> yêu cầu giải thích, thay vì mặc định coi CoT luôn nâng accuracy.

### Không được overclaim

Không kết luận CoT vô dụng chỉ vì mean gần 0: LAW có tín hiệu correctness và
completeness. Ngược lại, cũng không dùng LAW để khẳng định CoT tốt cho mọi
domain.

## 7. Hình 5 — Tăng Top-k lúc infer: R5 so với R3

### Câu hỏi nghiên cứu

Cùng model và cùng benchmark ID, tăng retrieved context lúc infer từ R3 lên
R5 có cải thiện chất lượng hay chỉ thêm nhiễu/chi phí?

### Artifact

- LAW: `benchmark_artifacts/official/eda/llm/law_final_v6/11_r5_vs_r3_paired_delta.png`
- WIKI: `benchmark_artifacts/official/eda/llm/wiki_final_v6/11_r5_vs_r3_paired_delta.png`
- Số liệu: `r5_vs_r3_summary.csv`.
- Hình line theo phong cách RAFT Figure 6: `08_test_document_topk_robustness_raft_style.png`.
- Hard-metric bổ trợ: `benchmark_artifacts/official/eda/hard/<domain>_final/11_test_document_topk_robustness_raft_style.png`.

### Phát hiện đã quan sát

- LAW: với các model fine-tuned, đa số delta R5−R3 nhỏ và CI cắt 0; không có
  lợi ích R5 nhất quán. B0 còn giảm rõ ở faithfulness (`-0.27`) và noise
  resistance (`-0.36`).
- WIKI: R5 thường kém R3. S2 giảm có CI dưới 0 trên cả sáu metric; S3, S4, S6
  và S7 cũng có nhiều suy giảm đáng tin cậy.
- Như vậy thêm hai document không chữa được model yếu và có thể đưa thêm nhiễu.

### Claim được phép viết

> Trong pipeline hiện tại, R5 không cải thiện so với R3 và thường làm giảm
> chất lượng ở WIKI. R3 là cấu hình inference mặc định hợp lý hơn vì vừa tiết
> kiệm context/latency vừa không hy sinh chất lượng quan sát được.

Kết hợp với Hình 3, nghiên cứu có thể đề xuất cấu hình gọn **train 3D + infer
R3** làm mặc định thực dụng.

### Không được overclaim

Đây chỉ là so sánh R3–R5, không phải sweep R1–R10 như paper RAFT. Không được
khẳng định top-3 là tối ưu toàn cục, và không được suy ra retriever kém chỉ từ
reader score. Claim phải gắn với retriever, corpus và model hiện tại.

## 8. Narrative đề xuất cho chương kết quả

1. Mở bằng Hình 1: fine-tuning thực sự tạo gain lớn so với pretrained base.
2. Thu hẹp câu hỏi: trong các biến thể đã fine-tune, giảm P không tạo gain phổ
   quát (Hình 2).
3. Tiếp tục ablation chi phí: train 5D không hơn 3D (Hình 3).
4. Phân tích target: CoT chỉ có lợi theo domain, không phải quy luật chung
   (Hình 4).
5. Kết thúc bằng deployment insight: R5 không hơn R3; chọn train 3D + infer R3
   là cấu hình gọn và phù hợp nhất với bằng chứng hiện có (Hình 5).

Narrative này vẫn tạo đóng góp ngay cả khi các biến thể RAFT gần nhau: kết quả
dương là fine-tuning vượt base; kết quả âm/null giúp loại bỏ ba giả định tốn
chi phí — giảm P sẽ luôn robust hơn, 5D sẽ luôn tốt hơn 3D, và R5 sẽ luôn tốt
hơn R3.

## 9. Checklist trước khi đưa vào bản luận văn cuối

- [ ] Chạy LLM judge + EDA v6 cho MEDICAL và thêm panel/số liệu tương ứng.
- [ ] Kiểm tra kết luận của cả năm case sau khi có MEDICAL; nếu domain này đảo
  chiều, đổi wording từ “nhất quán liên-domain” thành “phụ thuộc domain”.
- [ ] Dùng PDF khi chèn vào báo cáo; PNG chỉ dùng preview.
- [ ] Caption ghi rõ `n`, R3/R5, judge model, failure policy và CI method.
- [ ] Với Hình 2, luôn nêu cỡ mẫu từng context stratum.
- [ ] Giữ hard metrics làm bằng chứng bổ trợ, không thay semantic judge bằng
  một weighted overall score tự đặt.

