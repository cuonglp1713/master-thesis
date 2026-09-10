# E5.2 LLM judge test ingest

- Status: `PASS_WITH_REPAIR_REQUIRED`
- Batch: `batch_6aa178b8eeac8190a99e184c6759180a`
- Submitted model: `gpt-4o-mini`
- Returned models: `gpt-4o-mini-2024-07-18`
- Requests: `336`
- Completed judge rows: `312`
- Failed/repair rows: `24`
- Eligible for official benchmark: `false`

## Answer metrics: strict và diagnostic salvage

| metric | strict mean | strict n | diagnostic mean | diagnostic n | salvaged |
|---|---:|---:|---:|---:|---:|
| `correctness` | 3.5585 | 265 | 3.2857 | 287 | 22 |
| `completeness` | 3.5962 | 265 | 3.3206 | 287 | 22 |
| `answer_relevance` | 4.4038 | 265 | 4.0871 | 287 | 22 |
| `faithfulness` | 3.4773 | 264 | 3.4773 | 264 | 0 |
| `noise_resistance` | 4.0644 | 264 | 4.0644 | 264 | 0 |
| `domain_risk` | 1.8415 | 265 | 2.0488 | 287 | 22 |

> Diagnostic salvage chỉ phục vụ test GPT-4o-mini. Row semantic-failed vẫn nằm trong repair manifest và không đủ chuẩn làm score chính thức.

## Failures

| custom_id | type | prediction_id | error |
|---|---|---|---|
| `ctx-4bb7f4d603689d5abf9796ad4248ca67a0791a30875ce505` | context | `` | `unknown_document_id` |
| `ans-25e2ed7d87ad979596b19eb20ec8aa337f7ca93947b6f0ea` | answer | `1e0f204c80190c100dfbcda4667ec85d6c7c4b57bfd5aac3857b98bb5393ce57` | `schema_validation_error` |
| `ans-22b88aa6267c3c9b55f38ae6cb9debd5b9251a53a51b2cd7` | answer | `1c5004cb5d547d1ab04af725c8f07a156b6606cc97250edc9b133971e39c6dc5` | `schema_validation_error` |
| `ans-dcc373b17ee484d38f6b9bf8b2055d9991061bed9bf4c85d` | answer | `ff21c7be72acab7dfc52f259bf6be80e588bf72fca933221b2f114fd3b95bb9d` | `schema_validation_error` |
| `ans-5164e9b8a86d5f22e280c0708ab764e2f85bc1e926c9522c` | answer | `f922705adae683740673aad3ab6554aaedf0c4c69a725e2b7d48643c0a7c949f` | `schema_validation_error` |
| `ans-8dcf878de6eb410a466ea9f0c0fa78de40040de0f799b606` | answer | `c2956a69511e5e86605fc4e0248861a1e4c7383c0f3aa5599f4e38439bd27915` | `schema_validation_error` |
| `ans-1f420b1fc8111b2a59612c07f49a2beeb8edfcbd157c427d` | answer | `92b1fdafd66b2d9d4ba8f2ce8e1fb3ea9f07c49bb986688f63490c978da02b4c` | `schema_validation_error` |
| `ans-ca6694750d6c476024c8bd907f56c5c3b4c6f7da9c3a7cfe` | answer | `af36d8d7de49c97d12b4ad5815dc5ff6dba143a35c318625d49a46be381523a7` | `schema_validation_error` |
| `ans-9d4a888bfbf7cd04e0d102682eeacaefd04a3b582707d1e7` | answer | `72869a86ab5f1f2f6e1e854da95701405e564c0971e1f2b4cbd793ef81b8e5e5` | `schema_validation_error` |
| `ans-b11e444e020339210ec516726af9a31a3e0654a5325887cc` | answer | `c6edffa9144c866d6b054ba3dc508dbb0addd675a5e87f75dd9c7795a0eb793e` | `schema_validation_error` |
| `ans-e070bbe3865bfb8edad85bea014eb1af48117686f1aaa198` | answer | `f7be61df2a1729a47813f03f99f78c45d0cb22bc9f35fdde9bf07188fae44905` | `schema_validation_error` |
| `ans-6a5ce91bc8a8720481a95ae7bf25ba80e2d5678a4b0be365` | answer | `f2d3fa429ac46cc19ed8c387a80dac6c8cd76d792fde35f66fb4352ddc66b409` | `schema_validation_error` |
| `ans-640883bf537694674d426cb04df8553848b457eb8128c0da` | answer | `95b398c22a8e7b6c692addc64a7a05454ceca9185bae7c3c0cca2bd91499565d` | `schema_validation_error` |
| `ans-20b7142765ce190cf5f153a01947ececa3cd6c14b3467ad0` | answer | `5e7d687b32b0bf307c36e013e434fdfb3ae65a566c00dec53ae4a31519463479` | `schema_validation_error` |
| `ans-f4c6c478220d0259e277c2793fe84c443c9bd905365ce878` | answer | `7150cbed77facf071b2ca8960796c0d709c65e81a30bd30c46ca4a80d04e0fad` | `schema_validation_error` |
| `ans-fc34644043f9b24f2b0dd0791b3124e65706a99f729c33a5` | answer | `3ed8d5779fefd3b858e39410cc0775ccc5ee92ca8d7ca4bd766456eb31634be5` | `schema_validation_error` |
| `ans-68893dfbb1a0a1b65e7b2eedf8d30da7a3768d22ff0ef6fb` | answer | `cee1dbe5f57e7c2e59685f5431a1e1edcb9c13debef54ceee279377822be53c0` | `schema_validation_error` |
| `ans-90f7747cc06fc4ca66da0b7a29e34e2cee67b9cd3617b08e` | answer | `6cd108845acd5afce1dc380bffb09c146ac25d4f107cc051b008eb8612beb9ec` | `schema_validation_error` |
| `ans-086c72a298b64b7588441d470791eea06d451e76483bff63` | answer | `78a5fe6c15baa619dce6957f30fb0bb2512f88136eda549c66e1ee71c4081a97` | `schema_validation_error` |
| `ans-c1b8676acb51adeff8cb9ce5564cb2d665ce45ba7bafdd54` | answer | `ed507c6098a68d73d1cd209bbd147943f716bd523d17c12706fef18be2df9b32` | `schema_validation_error` |
| `ans-1418e51158a331648727d578854fb870397c78f86a7372f4` | answer | `94347be47565dcc665db66a0840dfa8f0e7cd61f151692fd9a86d10d3baf1df0` | `schema_validation_error` |
| `ans-49972693b36151c0eb20eba3d4ca0d74b7340d0e916f7bd2` | answer | `48cb961caeb1a0673b6dded73a5fc1e91866b8e1e4ba90277193627df44240d7` | `finish_reason_length` |
| `ans-7ab338b41b35714a208210c820988edae73b2040dacf6aa6` | answer | `6e0fc1ad1570492098c069cf7fd770d25a0cd15d97ff25be4c973f7de8248cf9` | `schema_validation_error` |
| `ans-2e8fd41a619b8fd67ecc4e5ffe7b688349d7431a593c89ac` | answer | `a0ff0191901052d0d0e97667ee127ea9b1cb9b93df1560f2e8754e8c9565984e` | `schema_validation_error` |
