# E5.2 LLM judge test ingest

- Status: `PASS_WITH_REPAIR_REQUIRED`
- Batch: `batch_6aa178b8eeac8190a99e184c6759180a`
- Submitted model: `gpt-4o-mini`
- Returned models: `gpt-4o-mini-2024-07-18`
- Requests: `336`
- Completed judge rows: `333`
- Failed/repair rows: `3`
- Eligible for official benchmark: `false`

## Mean answer metrics (diagnostic only)

- `correctness`: 3.2972
- `completeness`: 3.3322
- `answer_relevance`: 4.0979
- `faithfulness`: 3.4773
- `noise_resistance`: 4.0644
- `domain_risk`: 2.0559

## Failures

| custom_id | type | prediction_id | error |
|---|---|---|---|
| `ctx-4bb7f4d603689d5abf9796ad4248ca67a0791a30875ce505` | context | `` | `unknown_document_id` |
| `ans-49972693b36151c0eb20eba3d4ca0d74b7340d0e916f7bd2` | answer | `48cb961caeb1a0673b6dded73a5fc1e91866b8e1e4ba90277193627df44240d7` | `finish_reason_length` |
| `ans-2e8fd41a619b8fd67ecc4e5ffe7b688349d7431a593c89ac` | answer | `a0ff0191901052d0d0e97667ee127ea9b1cb9b93df1560f2e8754e8c9565984e` | `schema_validation_error` |
