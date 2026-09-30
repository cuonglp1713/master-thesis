# LLM judge EDA

Kết quả dùng `gpt-4o-mini-2024-07-18` trên fixed cohort `800` LAW final IDs. Đây là full official run đủ điều kiện dùng trong luận văn.

- Mode: `full`
- Score policy: `diagnostic`
- Batch: `batch_merged9ca5fa11beea2b998aa181ae`
- Parser: `vi_raft_llm_judge_ingest_v4`
- Strict valid: `26955/27200`
- Penalized failure rows: `245`
- Failure score policy: `zero_quality_max_risk_v1`
- `domain_risk`: điểm thấp hơn tốt hơn; các metric còn lại: cao hơn tốt hơn.
