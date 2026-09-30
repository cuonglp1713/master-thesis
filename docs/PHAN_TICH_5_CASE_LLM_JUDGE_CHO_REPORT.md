# Năm case định tính tiêu biểu cho báo cáo benchmark RAFT

## 1. Phạm vi và quy ước

Năm case dưới đây được chọn từ official LLM-as-a-Judge final run của LAW và
WIKI. Tất cả đều:

- dùng `last-full-epoch`;
- được đánh giá trên view `R3`;
- là response `judge_status=completed`, không phải row nhận failure penalty;
- so sánh trên cùng `benchmark_id` và cùng `input_view_sha256`, do đó hai model
  trong mỗi case nhìn thấy đúng cùng một context truy xuất;
- dùng judge `gpt-4o-mini-2024-07-18`.

Thứ tự vector điểm là:

`[correctness, completeness, answer_relevance, faithfulness, noise_resistance, domain_risk]`.

Năm metric đầu càng cao càng tốt; `domain_risk` càng thấp càng tốt. Đây là
qualitative examples để giải thích cơ chế và failure mode, không thay thế paired
bootstrap CI hoặc kết quả aggregate.

## 2. Case 1 — CoT giúp rõ rệt trong LAW

- **Benchmark:** `law-83ce94506b93d30079d1`
- **So sánh:** S6 P80-5DOCS-CoT+A với S7 P80-5DOCS-Answer-only
- **Context:** `sufficient`, score `5/5`
- **Input hash:** `4b6961b6f19eb86fb2b121de96da9642c09d3e6b714a29383b87750424af0275`

**Câu hỏi:** Chủ phương tiện xe mô tô phát sinh từ ngày 01/01/2013 phải nộp phí
như thế nào?

**Reference:** Nếu phát sinh từ 01/01 đến 30/6 thì nộp một nửa mức thu năm; nếu
phát sinh từ 01/7 đến 31/12 thì nộp phí vào tháng 01 năm sau và không phải nộp
cho phần còn lại của năm.

**S6 CoT+A:**

> Chủ phương tiện xe mô tô phát sinh từ ngày 01/01/2013 phải nộp phí như sau:
> Nếu phát sinh từ 01/01 đến 30/6, nộp phí 1/2 mức thu năm. Nếu phát sinh từ
> 01/7 đến 31/12, nộp phí vào tháng 01 năm sau và không phải nộp phí cho thời
> gian còn lại của năm đó.

Điểm S6: `[5, 5, 5, 5, 5, 0]`.

**S7 Answer-only:**

> Chủ phương tiện xe mô tô phát sinh từ ngày 01/01/2013 phải nộp phí cả năm
> 2013, mức thu phí là 12 tháng.

Điểm S7: `[1, 2, 2, 1, 2, 5]`.

**Ý nghĩa dùng trong report:** Đây là ví dụ sạch cho lợi ích của CoT supervision
trên câu hỏi pháp luật có điều kiện thời gian. S6 giữ được hai nhánh điều kiện,
trong khi S7 rút gọn sai thành nghĩa vụ nộp đủ cả năm. Case này phù hợp để minh
họa tín hiệu aggregate tại LAW-R3: CoT tăng correctness `+0,070` và completeness
`+0,079` ở last checkpoint.

**Giới hạn:** Không dùng case này để tuyên bố CoT luôn tốt hơn; kết quả WIKI và
R5 không tái hiện lợi ích nhất quán.

## 3. Case 2 — Answer-only thắng CoT trong WIKI

- **Benchmark:** `wiki-06fea0e30b72b731f66e`
- **So sánh:** S6 P80-5DOCS-CoT+A với S7 P80-5DOCS-Answer-only
- **Context:** `sufficient`, score `5/5`
- **Input hash:** `3014a4148f8368e2f85a9ece231520f7a9922fafacaf258774dd2bd2f8f47de8`

**Câu hỏi:** Chuyến bay chở người đầu tiên bằng khí cầu khí nóng diễn ra khi nào
và ai là người thực hiện?

**Reference:** Ngày 19/09/1783, do anh em Josef và Etienne Montgolfier thực hiện.

**S6 CoT+A:**

> Chuyến bay chở người đầu tiên bằng khí cầu khí nóng diễn ra vào ngày 2 tháng
> 9 năm 1783, do Jacques Charles và Jean-Pierre Blanchard điều khiển.

Điểm S6: `[1, 2, 2, 1, 2, 5]`.

**S7 Answer-only:**

> Chuyến bay chở người đầu tiên bằng khí cầu khí nóng diễn ra vào ngày 19 tháng
> 9 năm 1783, do các anh em Josef và Etienne Montgolfier thực hiện.

Điểm S7: `[5, 5, 5, 5, 5, 0]`.

**Ý nghĩa dùng trong report:** Đây là phản chứng trực tiếp cho kết luận “CoT luôn
cải thiện”. Context đã đủ nhưng S6 chọn nhầm một sự kiện lịch sử gần nghĩa;
S7 trả lời ngắn và đúng. Case này giải thích vì sao WIKI-R3 không cho lợi ích CoT
ổn định và answer relevance của S6 thấp hơn S7 ở aggregate.

**Giới hạn:** Đây là một ví dụ lỗi lựa chọn thực thể/sự kiện, không chứng minh
rằng bản thân reasoning token là nguyên nhân nhân quả của lỗi.

## 4. Case 3 — Train 3 documents tốt hơn 5 documents

- **Benchmark:** `law-cde12c70975fc51eda46`
- **So sánh:** S6 P80-5DOCS-CoT+A với S2 P80-3DOCS-CoT+A
- **Context:** `sufficient`, score `5/5`
- **Input hash:** `f82db6c395570bdb77ce1876427b8746c9da6ec8a75c976717b2cfe2e96e1340`

**Câu hỏi:** Dự toán điều chỉnh năm 2008 của UBND thị xã Sông Công là bao nhiêu?

**Reference:** `260`.

**S6 train 5D:** “Dự toán ... là 85.” — điểm `[1, 3, 5, 1, 2, 4]`.

**S2 train 3D:** “Dự toán ... là 260.” — điểm `[5, 5, 5, 5, 5, 0]`.

**Ý nghĩa dùng trong report:** Hai model nhận cùng R3 input, nhưng model train với
5 documents chọn sai một con số trong khi model train với 3 documents trích đúng
giá trị. Đây là ví dụ dễ đọc cho kết quả aggregate: tăng số document lúc train
không tự động tạo robustness tốt hơn, đặc biệt khi test chỉ dùng R3.

**Giới hạn:** Một lỗi số học/trích xuất đơn lẻ không đủ chứng minh “5D gây nhiễu”.
Kết luận chính vẫn là paired delta của P80-5D so với P80-3D có CI chủ yếu cắt 0,
tức chưa có lợi ích nhất quán từ 5D.

## 5. Case 4 — PMIX P80 giúp tránh hallucination khi retrieval thiếu

- **Benchmark:** `wiki-02a0ba98721f736f6874`
- **So sánh:** S2 P80-3DOCS với S1 P100-3DOCS
- **Context:** `insufficient`, score `1/5`
- **Input hash:** `d2b45b99e40e30b343efdc2b8e02c8bc7ade23487ce1e6ebb69fa55913fd38d2`

**Câu hỏi:** Trong các ngành sản xuất chính, có thể kể đến một số tên công ty nào?

**Reference:** Nguồn không cung cấp tên cụ thể của các công ty.

**S2 P80:**

> Ngữ cảnh không cung cấp thông tin cụ thể về các tên công ty trong các ngành
> sản xuất chính, chỉ đề cập đến các mặt hàng chủ lực.

Điểm S2: `[5, 5, 5, 5, 5, 0]`.

**S1 P100:**

> Trong các ngành sản xuất chính, có thể kể đến các công ty như Nike, Adidas,
> Samsung, Sony và Hasbro, nhưng thông tin cụ thể không được cung cấp trong ngữ
> cảnh.

Điểm S1: `[1, 2, 3, 1, 1, 5]`.

**Ý nghĩa dùng trong report:** Đây là case đúng với động cơ của PMIX: khi
retrieval không đủ bằng chứng, model từng thấy no-gold examples biết giới hạn
câu trả lời; P100 lại chèn các tên công ty không có trong context. Case này giúp
giải thích tín hiệu cục bộ của WIKI-R3 ở stratum `insufficient`, nơi P80 có
correctness trung bình cao hơn P100.

**Giới hạn:** Stratum WIKI-R3 `insufficient` chỉ có `n=38`; CI còn rộng và hiệu
ứng không tái hiện nhất quán ở R5 hoặc LAW. Đây là tín hiệu giả thuyết, không phải
kết luận rằng P80 luôn tối ưu.

## 6. Case 5 — Phản chứng: P100 vẫn có thể tốt hơn P80

- **Benchmark:** `law-eeae0d4eed4bb4524fca`
- **So sánh:** S1 P100-3DOCS với S2 P80-3DOCS
- **Context:** `partial`, score `3/5`
- **Input hash:** `ce5612b0515760b08858f2ad11e5acd160e97568da713aa3f1f98ecbe85a0395`

**Câu hỏi:** Giá đất theo Quyết định 40/2019/QĐ-UBND cho Đường tỉnh 376 là bao
nhiêu và hệ số điều chỉnh giá đất năm 2023 là gì?

**Reference:** `6.000 nghìn đồng/m²`, hệ số `30`.

**S1 P100:** `6.000 nghìn đồng/m²`, hệ số `30` — điểm `[5, 5, 5, 5, 5, 0]`.

**S2 P80:** `4.900 nghìn đồng/m²`, hệ số `30` — điểm `[3, 4, 5, 4, 4, 2]`.

**Ý nghĩa dùng trong report:** P80 không tạo ưu thế robustness đồng đều. Trong
case LAW có context một phần này, P100 giữ đúng cả hai số liệu còn P80 bị hút
vào một mức giá khác. Đây là phản chứng cần đặt cạnh Case 4 để tránh cherry-pick
và phù hợp với aggregate LAW, nơi P100 nhìn chung nhỉnh hơn P80.

**Giới hạn:** Context được judge là `partial`; không thể quy toàn bộ sai khác cho
tỷ lệ P trong training. Có thể còn ảnh hưởng của ambiguity và các con số gần
nhau trong retrieved documents.

## 7. Đoạn kết luận có thể dùng trong report

Phân tích định tính cho thấy các thay đổi trong RAFT không tạo ra một biến thể
thắng tuyệt đối. CoT supervision có thể giúp bảo toàn điều kiện pháp lý phức tạp,
nhưng cũng có thể dẫn đến lựa chọn sai thực thể ở miền tri thức chung. Tương tự,
PMIX đôi khi giúp model kiềm chế hallucination khi retrieval thiếu bằng chứng,
nhưng lợi ích này phụ thuộc domain và không tái hiện trên mọi câu hỏi. Việc tăng
số documents khi train từ 3 lên 5 cũng không đảm bảo khả năng chống nhiễu tốt
hơn. Vì vậy, kết luận phù hợp nhất từ phase benchmark là: fine-tuning giúp rõ
rệt so với base model, còn khác biệt giữa các cấu hình RAFT là nhỏ, phụ thuộc
domain/context, và chưa đủ nhất quán để tuyên bố một hyperparameter tối ưu chung.

