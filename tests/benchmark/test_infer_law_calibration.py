import unittest
from types import SimpleNamespace

from datasets import Dataset, DatasetDict

from src.benchmark.infer_law_calibration import (
    ANSWER_ONLY_TARGET_FORMAT,
    BASE_MODEL_ID,
    BASE_MODEL_REVISION,
    BENCHMARK_DATASET_ID,
    BENCHMARK_REVISION,
    BENCHMARK_VERSION,
    COT_ANSWER_TARGET_FORMAT,
    PREDICTION_FEATURES,
    PROTOCOL_VERSION,
    build_prompt,
    decoding_config,
    merge_prediction_datasets,
    materialize_predictions,
    parse_generation,
    parse_model_identity,
    select_pending_cases,
    validate_runtime_args,
    validate_golden_calibration,
    validate_prediction_dataset,
    validate_warehouse_split,
    vllm_engine_config,
)


LAW_S2_LAST = (
    "strongpear/Llama3.1-8B-RAFT_PMIX_P80_3DOCS_CoT_A-"
    "LAW-Instruct-r64-last-full-epoch"
)
LAW_S7_BEST = (
    "strongpear/Llama3.1-8B-RAFT_PMIX_P80_5DOCS_A-"
    "LAW-Instruct-r64-best-eval-loss"
)
MEDICAL_S2_LAST = LAW_S2_LAST.replace("LAW", "MEDICAL")
MODEL_REVISION = "8" * 40


def make_cases(size=200):
    rows = []
    for index in range(size):
        rows.append(
            {
                "benchmark_id": f"law-benchmark-{index:04d}",
                "source_row_id": index,
                "domain": "law",
                "benchmark_subset": "calibration",
                "question": f"Câu hỏi pháp luật số {index}?",
                "golden_context": f"Golden context pháp luật số {index}.",
                "reference_cot": f"Reference CoT số {index}.",
                "reference_answer": f"Reference answer số {index}.",
                "qg_identity_sha256": f"qg-{index}",
                "qa_fingerprint_sha256": f"qa-{index}",
                "benchmark_version": BENCHMARK_VERSION,
                "canonical_dataset_id": "strongpear/law-canonical",
                "canonical_revision": "1" * 40,
            }
        )
    return Dataset.from_list(rows)


def fake_outputs(prompts, answer_only=False):
    outputs = []
    for index, prompt in enumerate(prompts):
        text = (
            f"Câu trả lời: Đáp án số {index}."
            if answer_only
            else f"Phân tích chứng cứ số {index}.\nCâu trả lời: Đáp án số {index}."
        )
        outputs.append(
            SimpleNamespace(
                prompt=prompt,
                prompt_token_ids=list(range(20)),
                outputs=[
                    SimpleNamespace(
                        text=text,
                        token_ids=list(range(12)),
                        finish_reason="stop",
                        stop_reason=128001,
                    )
                ],
            )
        )
    return outputs


def args_for_decoding():
    return SimpleNamespace(max_tokens=1024, seed=20260905)


def runtime_args(**overrides):
    values = {
        "model_revision": None,
        "benchmark_revision": BENCHMARK_REVISION,
        "limit": None,
        "max_tokens": 1024,
        "max_model_len": 8192,
        "max_num_seqs": 8,
        "tensor_parallel_size": 1,
        "gpu_memory_utilization": 0.35,
        "benchmark_dataset_id": BENCHMARK_DATASET_ID,
        "benchmark_file": None,
        "push_to_hub": True,
        "validate_only": False,
        "seed": 20260905,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def make_predictions(
    model_id=LAW_S2_LAST,
    size=3,
    answer_only=False,
    model_revision=None,
):
    cases = make_cases(size)
    identity = parse_model_identity(model_id)
    prompts = [
        build_prompt(row["golden_context"], row["question"], identity.target_format)
        for row in cases
    ]
    decoding = decoding_config(args_for_decoding(), eos_token_id=128001)
    predictions = materialize_predictions(
        cases,
        prompts,
        [20] * size,
        fake_outputs(prompts, answer_only=answer_only),
        identity,
        model_revision or (BASE_MODEL_REVISION if model_id == BASE_MODEL_ID else MODEL_REVISION),
        BENCHMARK_REVISION,
        decoding,
        "test-vllm",
    )
    return cases, identity, prompts, decoding, predictions


class InferLawCalibrationTest(unittest.TestCase):
    def test_model_name_enforces_domain_scenario_and_checkpoint(self):
        identity = parse_model_identity(LAW_S2_LAST)
        self.assertEqual(identity.domain, "law")
        self.assertEqual(identity.scenario_id, "S2-PMIX-P80-3DOCS")
        self.assertEqual(identity.checkpoint_role, "last-full-epoch")
        self.assertEqual(identity.target_format, COT_ANSWER_TARGET_FORMAT)

        answer_only = parse_model_identity(LAW_S7_BEST)
        self.assertEqual(answer_only.scenario_id, "S7-PMIX-P80-5DOCS-A")
        self.assertEqual(answer_only.target_format, ANSWER_ONLY_TARGET_FORMAT)

        base = parse_model_identity(BASE_MODEL_ID)
        self.assertEqual(base.scenario_id, "B0-BASE")
        self.assertEqual(base.checkpoint_role, "base-model")
        self.assertEqual(base.target_format, COT_ANSWER_TARGET_FORMAT)
        self.assertFalse(base.uses_lora)
        with self.assertRaisesRegex(ValueError, "Domain mismatch"):
            parse_model_identity(MEDICAL_S2_LAST, expected_domain="law")
        with self.assertRaisesRegex(ValueError, "hậu tố"):
            parse_model_identity(LAW_S2_LAST.removesuffix("-last-full-epoch"))

    def test_base_engine_disables_lora_but_adapter_engine_keeps_it(self):
        args = runtime_args(enforce_eager=False)
        base_config = vllm_engine_config(parse_model_identity(BASE_MODEL_ID), args)
        self.assertFalse(base_config["enable_lora"])
        self.assertNotIn("max_lora_rank", base_config)
        self.assertEqual(base_config["revision"], BASE_MODEL_REVISION)

        adapter_config = vllm_engine_config(parse_model_identity(LAW_S2_LAST), args)
        self.assertTrue(adapter_config["enable_lora"])
        self.assertEqual(adapter_config["max_lora_rank"], 64)

    def test_base_predictions_share_long_schema_with_adapters(self):
        _, _, _, _, base_predictions = make_predictions(
            model_id=BASE_MODEL_ID,
            size=3,
        )
        _, _, _, _, adapter_predictions = make_predictions(size=3)
        merged, _ = merge_prediction_datasets(base_predictions, adapter_predictions)
        audit = validate_warehouse_split(merged, make_cases())
        self.assertEqual(
            audit["rows_by_model_key"],
            {"b0_base:base": 3, "s2_p80d3:last": 3},
        )

    def test_prompt_reuses_training_contract_without_reference_leakage(self):
        cot_prompt = build_prompt(
            "Golden evidence chỉ dùng làm input.",
            "Câu hỏi kiểm thử?",
            COT_ANSWER_TARGET_FORMAT,
        )
        answer_prompt = build_prompt(
            "Golden evidence chỉ dùng làm input.",
            "Câu hỏi kiểm thử?",
            ANSWER_ONLY_TARGET_FORMAT,
        )
        self.assertTrue(cot_prompt.endswith("Suy luận:"))
        self.assertTrue(answer_prompt.endswith("Câu trả lời:"))
        self.assertIn("Không trình bày chuỗi suy luận nội bộ", answer_prompt)
        self.assertNotIn("Reference answer", cot_prompt)

    def test_parser_separates_reasoning_and_answer(self):
        reasoning, answer, status = parse_generation(
            "Bước một.\nCâu trả lời: Kết quả đúng.", COT_ANSWER_TARGET_FORMAT
        )
        self.assertEqual(reasoning, "Bước một.")
        self.assertEqual(answer, "Kết quả đúng.")
        self.assertEqual(status, "marker")

        reasoning, answer, status = parse_generation(
            "Trả lời trực tiếp.", ANSWER_ONLY_TARGET_FORMAT
        )
        self.assertIsNone(reasoning)
        self.assertEqual(answer, "Trả lời trực tiếp.")
        self.assertEqual(status, "fallback_answer_only")

    def test_golden_gate_rejects_wrong_domain_or_incomplete_split(self):
        valid = make_cases()
        validate_golden_calibration(valid)
        with self.assertRaisesRegex(ValueError, "đúng 200"):
            validate_golden_calibration(valid.select(range(10)))
        rows = valid.to_list()
        rows[0]["domain"] = "medical"
        with self.assertRaisesRegex(ValueError, "domain/subset"):
            validate_golden_calibration(Dataset.from_list(rows))

    def test_partial_push_is_valid_but_real_inference_requires_hub(self):
        validate_runtime_args(runtime_args(limit=10))
        with self.assertRaisesRegex(ValueError, "phải có --push-to-hub"):
            validate_runtime_args(runtime_args(push_to_hub=False))
        validate_runtime_args(
            runtime_args(push_to_hub=False, validate_only=True, limit=10)
        )
        with self.assertRaisesRegex(ValueError, "khóa max_tokens/seed"):
            validate_runtime_args(runtime_args(max_tokens=512))
        with self.assertRaisesRegex(ValueError, "benchmark-file"):
            validate_runtime_args(runtime_args(benchmark_file="local.parquet"))

    def test_prediction_dataset_is_lean_joinable_and_audited(self):
        cases = make_cases(3)
        identity = parse_model_identity(LAW_S2_LAST)
        prompts = [
            build_prompt(row["golden_context"], row["question"], identity.target_format)
            for row in cases
        ]
        decoding = decoding_config(args_for_decoding(), eos_token_id=128001)
        predictions = materialize_predictions(
            cases,
            prompts,
            [20, 20, 20],
            fake_outputs(prompts),
            identity,
            MODEL_REVISION,
            BENCHMARK_REVISION,
            decoding,
            "test-vllm",
        )
        audit = validate_prediction_dataset(
            predictions,
            cases,
            prompts,
            identity,
            MODEL_REVISION,
            BENCHMARK_REVISION,
            decoding,
        )
        self.assertEqual(audit["rows"], 3)
        self.assertEqual(audit["parse_status"], {"marker": 3})
        self.assertEqual(
            predictions["benchmark_id"], cases["benchmark_id"]
        )
        for forbidden in (
            "question",
            "golden_context",
            "reference_cot",
            "reference_answer",
            "prompt",
        ):
            self.assertNotIn(forbidden, predictions.column_names)
        self.assertTrue(
            all(value == BENCHMARK_DATASET_ID for value in predictions["benchmark_dataset_id"])
        )
        self.assertTrue(
            all(value == PROTOCOL_VERSION for value in predictions["protocol_version"])
        )

    def test_prediction_validator_detects_output_tampering(self):
        cases = make_cases(2)
        identity = parse_model_identity(LAW_S7_BEST)
        prompts = [
            build_prompt(row["golden_context"], row["question"], identity.target_format)
            for row in cases
        ]
        decoding = decoding_config(args_for_decoding(), eos_token_id=128001)
        predictions = materialize_predictions(
            cases,
            prompts,
            [20, 20],
            fake_outputs(prompts, answer_only=True),
            identity,
            MODEL_REVISION,
            BENCHMARK_REVISION,
            decoding,
            "test-vllm",
        )
        rows = predictions.to_list()
        rows[0]["raw_output"] = "Nội dung bị sửa sau generation."
        with self.assertRaisesRegex(AssertionError, "output_text_sha256"):
            validate_prediction_dataset(
                Dataset.from_list(rows),
                cases,
                prompts,
                identity,
                MODEL_REVISION,
                BENCHMARK_REVISION,
                decoding,
            )

    def test_row_based_merge_resume_idempotency_and_conflict(self):
        cases, identity, _, _, predictions = make_predictions(size=3)
        empty = Dataset.from_dict(
            {column: [] for column in PREDICTION_FEATURES},
            features=PREDICTION_FEATURES,
        )
        merged, stats = merge_prediction_datasets(empty, predictions)
        self.assertEqual(stats["rows_added"], 3)
        self.assertEqual(len(merged), 3)

        pending, skipped = select_pending_cases(
            make_cases(5), merged, identity, MODEL_REVISION
        )
        self.assertEqual(skipped, 3)
        self.assertEqual(len(pending), 2)

        unchanged, stats = merge_prediction_datasets(merged, predictions)
        self.assertEqual(stats["rows_added"], 0)
        self.assertEqual(stats["idempotent_rows"], 3)
        self.assertEqual(len(unchanged), 3)

        tampered_rows = predictions.to_list()
        tampered_rows[0]["raw_output"] = "Payload khác trên cùng unique key."
        tampered = Dataset.from_list(tampered_rows, features=PREDICTION_FEATURES)
        with self.assertRaisesRegex(RuntimeError, "Warehouse conflict"):
            merge_prediction_datasets(merged, tampered)

        audit = validate_warehouse_split(merged, make_cases())
        self.assertEqual(audit["rows_by_model_key"], {"s2_p80d3:last": 3})

    def test_multiple_models_add_rows_not_columns_and_s7_nullable_schema(self):
        _, _, _, _, cot_predictions = make_predictions(size=3)
        _, _, _, _, answer_predictions = make_predictions(
            model_id=LAW_S7_BEST,
            size=3,
            answer_only=True,
        )
        merged, first_stats = merge_prediction_datasets(
            Dataset.from_dict(
                {column: [] for column in PREDICTION_FEATURES},
                features=PREDICTION_FEATURES,
            ),
            cot_predictions,
        )
        merged, second_stats = merge_prediction_datasets(merged, answer_predictions)
        self.assertEqual(first_stats["rows_added"], 3)
        self.assertEqual(second_stats["rows_added"], 3)
        self.assertEqual(len(merged), 6)
        self.assertNotIn("s2_p80d3:last", merged.column_names)
        self.assertTrue(
            all(
                row["parsed_reasoning"] is None
                for row in merged
                if row["model_key"] == "s7_p80d5a:best"
            )
        )
        audit = validate_warehouse_split(merged, make_cases())
        self.assertEqual(
            audit["rows_by_model_key"],
            {"s2_p80d3:last": 3, "s7_p80d5a:best": 3},
        )


if __name__ == "__main__":
    unittest.main()
