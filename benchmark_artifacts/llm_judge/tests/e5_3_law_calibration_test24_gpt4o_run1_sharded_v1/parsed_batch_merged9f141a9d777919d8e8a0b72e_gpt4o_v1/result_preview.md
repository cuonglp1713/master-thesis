# E5.2 LLM judge test ingest

- Status: `PASS_WITH_REPAIR_REQUIRED`
- Batch: `batch_merged9f141a9d777919d8e8a0b72e`
- Submitted model: `gpt-4o-2024-11-20`
- Returned models: `gpt-4o-2024-11-20`
- Requests: `336`
- Completed judge rows: `335`
- Failed/repair rows: `1`
- Eligible for official benchmark: `false`

## Answer metrics: strict và diagnostic salvage

| metric | strict mean | strict n | diagnostic mean | diagnostic n | salvaged |
|---|---:|---:|---:|---:|---:|
| `correctness` | 2.8955 | 287 | 2.8955 | 287 | 0 |
| `completeness` | 2.9199 | 287 | 2.9199 | 287 | 0 |
| `answer_relevance` | 3.5958 | 287 | 3.5958 | 287 | 0 |
| `faithfulness` | 3.1260 | 262 | 3.1260 | 262 | 0 |
| `noise_resistance` | 3.6289 | 256 | 3.6289 | 256 | 0 |
| `domain_risk` | 1.3345 | 287 | 1.3345 | 287 | 0 |

> Diagnostic salvage chỉ phục vụ test-local E5.2/E5.3. Row semantic-failed vẫn nằm trong repair manifest và không đủ chuẩn làm score chính thức.

## Failures

| custom_id | type | prediction_id | error |
|---|---|---|---|
| `ans-2798d0f681a6cd365294879fff2bda58837b18e5f67efd56` | answer | `9273bad71270591baa7e8610e55eb82cf2095e1dc01017dc032e0886ed2c846e` | `finish_reason_length` |
