# LLM judge EDA

Kết quả dùng `gpt-4o-mini-2024-07-18` trên fixed cohort `800` MEDICAL final IDs. Đây là full official run đủ điều kiện dùng trong luận văn.

- Mode: `full`
- Score policy: `diagnostic`
- Batch: `batch_mergedac468d55bf395db76e841ff9`
- Parser: `vi_raft_llm_judge_ingest_v4`
- Strict valid: `26906/27200`
- Penalized failure rows: `294`
- Failure score policy: `zero_quality_max_risk_v1`
- Paired bootstrap: `2000` lần; CI 95%.
- `domain_risk`: điểm thấp hơn tốt hơn; các metric còn lại: cao hơn tốt hơn.
- Paired delta ở Figure 06–07 đã căn chiều: giá trị dương luôn ủng hộ biến thể ghi bên trái.
- Figure 08 chỉ có R3/R5 nên là kiểm tra độ nhạy hai mốc Top-k, chưa phải sweep R1–R10 đầy đủ như RAFT Figure 6.
- Figure 09 phân tầng theo context judge; luôn đọc CI cùng `n`, đặc biệt nhóm insufficient/partial nhỏ hơn nhiều nhóm sufficient.
- Figure 10 là paired delta giữa từng cấu hình chính và B0; số dương luôn có nghĩa fine-tuned model tốt hơn base.
- Figure 11 là paired delta R5 − R3; số dương luôn có nghĩa R5 tốt hơn R3. Dấu `*` ở Figure 10–11 nghĩa là CI 95% không cắt 0.
