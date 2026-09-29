import unittest
from types import SimpleNamespace

from datasets import Dataset

from src.benchmark.infer_rag import (
    ANSWER_ONLY_TARGET_FORMAT,
    BASE_MODEL_ID,
    COT_ANSWER_TARGET_FORMAT,
    PREDICTION_FEATURES,
    RAG_BENCHMARK_VERSION,
    build_prompt,
    combine_contexts,
    input_view_hash,
    materialize_predictions,
    merge_predictions,
    prepare_prompts,
    validate_predictions,
    validate_rag_cases,
    validate_runtime_args,
)
from src.benchmark.inference_runtime import decoding_config, parse_model_identity


LAW_S2_LAST = (
    "strongpear/Llama3.1-8B-RAFT_PMIX_P80_3DOCS_CoT_A-"
    "LAW-Instruct-r64-last-full-epoch"
)
LAW_S7_BEST = (
    "strongpear/Llama3.1-8B-RAFT_PMIX_P80_5DOCS_A-"
    "LAW-Instruct-r64-best-eval-loss"
)
MODEL_REVISION = "8" * 40
RAG_REVISION = "9" * 40


def make_args(**overrides):
    values = {
        "model_revision": MODEL_REVISION,
        "domain": "law",
        "subset": "calibration",
        "evaluation_view": "R3",
        "rag_benchmark_dataset_id": "strongpear/vi_raft_rag_benchmark_v2",
        "rag_benchmark_revision": RAG_REVISION,
        "rag_benchmark_file": None,
        "limit": None,
        "allow_final": False,
        "max_model_len": 8192,
        "max_tokens": 1024,
        "max_num_seqs": 8,
        "gpu_memory_utilization": 0.4,
        "tensor_parallel_size": 1,
        "seed": 20260905,
        "enforce_eager": False,
        "validate_only": False,
        "push_to_hub": True,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def make_cases(size=200):
    rows = []
    for index in range(size):
        contexts = [f"Tài liệu retrieved {index}-{rank}." for rank in range(1, 11)]
        rows.append(
            {
                "benchmark_id": f"law-{index:04d}",
                "domain": "law",
                "benchmark_subset": "calibration",
                "question": f"Câu hỏi số {index}?",
                "benchmark_version": RAG_BENCHMARK_VERSION,
                "gold_dataset_id": "strongpear/vi_raft_golden_benchmark_v1",
                "gold_revision": "8037679f6333fd7478e6ede0de95eb235b2634b1",
                "corpus_dataset_id": "strongpear/law-corpus",
                "corpus_revision": "1" * 40,
                "corpus_fingerprint_sha256": "2" * 64,
                "retrieval_model_id": "BAAI/bge-m3",
                "retrieval_model_revision": "3" * 40,
                "retrieval_top_k": 10,
                "retrieved_document_ids": [f"doc-{index}-{rank}" for rank in range(1, 11)],
                "retrieved_contexts": contexts,
                "retrieval_scores": [1.0 - rank * 0.05 for rank in range(10)],
                "retrieval_ranks": list(range(1, 11)),
                "exact_gold_rank": 2 if index % 2 == 0 else 4,
                "retrieval_result_sha256": f"result-{index}",
            }
        )
    return Dataset.from_list(rows)


class FakeTokenizer:
    eos_token_id = 128001

    def __call__(self, text, **kwargs):
        return {"input_ids": list(range(max(1, len(text.split()))))}


def fake_outputs(prompts, answer_only=False):
    rows = []
    for index, prompt in enumerate(prompts):
        text = (
            f"Câu trả lời: Đáp án {index}."
            if answer_only
            else f"Phân tích chứng cứ.\nCâu trả lời: Đáp án {index}."
        )
        rows.append(
            SimpleNamespace(
                prompt=prompt,
                prompt_token_ids=list(range(20)),
                outputs=[
                    SimpleNamespace(
                        text=text,
                        token_ids=list(range(8)),
                        finish_reason="stop",
                        stop_reason=128001,
                    )
                ],
            )
        )
    return rows


class InferRagTest(unittest.TestCase):
    def test_rag_gate_requires_top10_and_has_no_reference(self):
        cases = make_cases()
        validate_rag_cases(cases, make_args())
        rows = cases.to_list()
        rows[0]["retrieved_contexts"] = rows[0]["retrieved_contexts"][:9]
        with self.assertRaisesRegex(ValueError, "Top-10"):
            validate_rag_cases(Dataset.from_list(rows), make_args())

    def test_prompt_uses_ordered_retrieval_prefix(self):
        case = make_cases(1)[0]
        context = combine_contexts(case["retrieved_contexts"][:3])
        prompt = build_prompt(context, case["question"], COT_ANSWER_TARGET_FORMAT, "law")
        self.assertIn("[Tài liệu 1]", prompt)
        self.assertIn("retrieved 0-1", prompt)
        self.assertIn("retrieved 0-3", prompt)
        self.assertNotIn("retrieved 0-4", prompt)
        self.assertTrue(prompt.endswith("Suy luận:"))

    def test_model_contract_still_supports_base_and_answer_only(self):
        base = parse_model_identity(BASE_MODEL_ID, expected_domain="law")
        self.assertFalse(base.uses_lora)
        self.assertEqual(base.scenario_id, "B0-BASE")
        answer_only = parse_model_identity(LAW_S7_BEST, expected_domain="law")
        self.assertEqual(answer_only.target_format, ANSWER_ONLY_TARGET_FORMAT)

    def test_r3_prediction_stores_hit_status_without_input_text(self):
        args = make_args()
        cases = make_cases(2)
        identity = parse_model_identity(LAW_S2_LAST)
        prompts, counts = prepare_prompts(cases, identity, FakeTokenizer(), args)
        decoding = decoding_config(args, 128001)
        predictions = materialize_predictions(
            cases,
            prompts,
            counts,
            fake_outputs(prompts),
            identity,
            MODEL_REVISION,
            decoding,
            "test-vllm",
            args,
        )
        audit = validate_predictions(predictions, cases, identity, MODEL_REVISION, args)
        self.assertEqual(audit["rows"], 2)
        self.assertTrue(predictions[0]["has_exact_gold"])
        self.assertFalse(predictions[1]["has_exact_gold"])
        self.assertEqual(predictions[1]["exact_gold_rank"], 4)
        self.assertEqual(predictions[0]["input_document_count"], 3)
        self.assertEqual(set(predictions.column_names), set(PREDICTION_FEATURES))
        for forbidden in ("question", "retrieved_contexts", "golden_context", "reference_answer", "prompt"):
            self.assertNotIn(forbidden, predictions.column_names)

    def test_r3_and_r5_are_distinct_rows_for_same_model_case(self):
        cases = make_cases(1)
        identity = parse_model_identity(LAW_S2_LAST)
        outputs = []
        for view in ("R3", "R5"):
            args = make_args(evaluation_view=view)
            prompts, counts = prepare_prompts(cases, identity, FakeTokenizer(), args)
            outputs.append(
                materialize_predictions(
                    cases,
                    prompts,
                    counts,
                    fake_outputs(prompts),
                    identity,
                    MODEL_REVISION,
                    decoding_config(args, 128001),
                    "test-vllm",
                    args,
                )
            )
        merged, stats = merge_predictions(outputs[0], outputs[1])
        self.assertEqual(len(merged), 2)
        self.assertEqual(stats["rows_added"], 1)
        self.assertNotEqual(input_view_hash(cases[0], 3), input_view_hash(cases[0], 5))

    def test_empty_completion_is_persisted_instead_of_aborting_batch(self):
        args = make_args()
        cases = make_cases(2)
        identity = parse_model_identity(BASE_MODEL_ID, expected_domain="law")
        prompts, counts = prepare_prompts(cases, identity, FakeTokenizer(), args)
        outputs = fake_outputs(prompts)
        outputs[1].outputs[0].text = ""
        outputs[1].outputs[0].token_ids = []

        predictions = materialize_predictions(
            cases,
            prompts,
            counts,
            outputs,
            identity,
            MODEL_REVISION,
            decoding_config(args, 128001),
            "test-vllm",
            args,
        )
        audit = validate_predictions(
            predictions, cases, identity, MODEL_REVISION, args
        )

        self.assertEqual(len(predictions), 2)
        self.assertEqual(predictions[1]["raw_output"], "")
        self.assertEqual(predictions[1]["parsed_answer"], "")
        self.assertEqual(predictions[1]["parse_status"], "failed_empty")
        self.assertEqual(
            predictions[1]["generation_status"], "failed_empty_output"
        )
        self.assertEqual(audit["generation_status"]["failed_empty_output"], 1)

    def test_runtime_guards_final_and_real_inference(self):
        validate_runtime_args(make_args())
        validate_runtime_args(make_args(validate_only=True, push_to_hub=False, limit=3))
        with self.assertRaisesRegex(ValueError, "allow-final"):
            validate_runtime_args(make_args(subset="final"))
        with self.assertRaisesRegex(ValueError, "push-to-hub"):
            validate_runtime_args(make_args(push_to_hub=False))


if __name__ == "__main__":
    unittest.main()
