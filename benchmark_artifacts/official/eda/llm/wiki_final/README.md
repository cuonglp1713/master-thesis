# LLM judge EDA

Kết quả dùng `gpt-4o-mini-2024-07-18` trên fixed cohort `800` WIKI final IDs. Đây là full official run đủ điều kiện dùng trong luận văn.

- Mode: `full`
- Score policy: `diagnostic`
- Batch: `batch_mergedb97ba507265e2a8a099880c8`
- Parser: `vi_raft_llm_judge_ingest_v4`
- Strict valid: `26855/27200`
- Penalized failure rows: `345`
- Failure score policy: `zero_quality_max_risk_v1`
- `domain_risk`: điểm thấp hơn tốt hơn; các metric còn lại: cao hơn tốt hơn.
