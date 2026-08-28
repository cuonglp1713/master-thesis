import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from datasets import Dataset

from src.scripts.q_g_d1_d2_cot_a.training_law import CONFIG as LAW_CONFIG
from src.scripts.training_raft_common import (
    align_scenario_to_canonical_train,
    build_training_arguments,
    calculate_length_statistics,
    finalize_runtime_args,
    parse_args,
    save_dual_final_artifacts,
    validate_split_size,
    validate_training_schedule,
)


class TrainingPipelineTest(unittest.TestCase):
    def test_iqr_threshold_has_deterministic_minimum_pool_floor(self):
        import pandas as pd

        # Q1=2, Q3=4 -> IQR fence=7, nhưng fixed budget cần giữ 9 rows nên
        # threshold phải tăng đến order statistic 100 thay vì giảm train size.
        lengths = pd.Series([1, 2, 2, 3, 4, 4, 5, 7, 100, 200])
        statistics = calculate_length_statistics(
            lengths,
            iqr_multiplier=1.5,
            minimum_records_to_keep=9,
        )
        self.assertEqual(statistics["minimum_pool_max_length"], 100)
        self.assertEqual(statistics["selected_max_length"], 100)
        self.assertEqual(
            statistics["method"], "iqr_upper_fence_with_minimum_pool_floor"
        )

    def test_explicit_stratified_floor_overrides_global_order_statistic(self):
        import pandas as pd

        lengths = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        statistics = calculate_length_statistics(
            lengths,
            iqr_multiplier=1.5,
            minimum_records_to_keep=8,
            minimum_pool_max_length=100,
        )
        self.assertEqual(statistics["minimum_pool_max_length"], 100)
        self.assertEqual(statistics["selected_max_length"], 100)

    def test_canonical_train_is_exact_whitelist(self):
        scenario = Dataset.from_list(
            [
                {
                    "source_row_id": 0,
                    "golden_context": "G0",
                    "question": "Q0",
                    "distractor_1": "D1",
                    "distractor_2": "D2",
                },
                {
                    "source_row_id": 1,
                    "golden_context": "G1",
                    "question": "Q1",
                    "distractor_1": "D1",
                    "distractor_2": "D2",
                },
                {
                    "source_row_id": 2,
                    "golden_context": "G0",
                    "question": "Q0",
                    "distractor_1": "D1",
                    "distractor_2": "D2",
                },
            ]
        )
        canonical_train = Dataset.from_list(
            [{"source_row_id": 1, "context": "G1", "question": "Q1"}]
        )
        canonical_test = Dataset.from_list(
            [{"source_row_id": 0, "context": "G0", "question": "Q0"}]
        )

        aligned = align_scenario_to_canonical_train(
            scenario, canonical_train, canonical_test, "synthetic"
        )

        self.assertEqual(list(aligned["source_row_id"]), [1])

    def test_minimum_eval_size_is_enforced(self):
        self.assertEqual(validate_split_size(90_048, 89_000, 1_000), 1_048)
        with self.assertRaisesRegex(ValueError, "min_eval_size"):
            validate_split_size(90_048, 90_000, 1_000)

    def test_training_arguments_and_schedule(self):
        argv = ["check", "--validate-only", "--no-wandb", "--no-push-to-hub"]
        with patch.object(sys, "argv", argv):
            args = finalize_runtime_args(parse_args(LAW_CONFIG), LAW_CONFIG)
        with (
            patch(
                "transformers.training_args.is_torch_bf16_gpu_available",
                return_value=True,
            ),
            patch(
                "transformers.training_args.is_torch_tf32_available",
                return_value=True,
            ),
        ):
            training_args = build_training_arguments(args)

        self.assertEqual(training_args.eval_strategy.value, "steps")
        self.assertEqual(training_args.save_strategy.value, "steps")
        self.assertFalse(training_args.load_best_model_at_end)
        self.assertFalse(training_args.save_only_model)
        self.assertEqual(training_args.metric_for_best_model, "eval_loss")
        self.assertFalse(training_args.greater_is_better)
        self.assertEqual(validate_training_schedule(89_000, args), 22_250)

    def test_dual_save_keeps_best_and_last_separate(self):
        class FakeTokenizer:
            def save_pretrained(self, directory):
                Path(directory, "tokenizer.json").write_text(
                    "{}", encoding="utf-8"
                )

        class FakeTrainer:
            def __init__(self, state):
                self.state = state

            def save_model(self, directory):
                directory = Path(directory)
                directory.mkdir(parents=True, exist_ok=True)
                (directory / "adapter_config.json").write_text(
                    '{"role":"last"}', encoding="utf-8"
                )
                (directory / "adapter_model.safetensors").write_bytes(b"last")

        with tempfile.TemporaryDirectory(dir="/tmp") as temp_dir:
            root = Path(temp_dir)
            checkpoint = root / "rolling" / "checkpoint-2000"
            checkpoint.mkdir(parents=True)
            (checkpoint / "adapter_config.json").write_text(
                '{"role":"best"}', encoding="utf-8"
            )
            (checkpoint / "adapter_model.safetensors").write_bytes(b"best")
            state = SimpleNamespace(
                global_step=22_250,
                max_steps=22_250,
                best_model_checkpoint=str(checkpoint),
                best_metric=0.42,
                best_global_step=2_000,
                epoch=1.0,
                log_history=[
                    {"step": 2_000, "epoch": 0.09, "eval_loss": 0.42},
                    {"step": 22_000, "epoch": 0.99, "eval_loss": 0.51},
                ],
            )
            args = SimpleNamespace(
                model_base="meta-llama/Llama-3.1-8B",
                model_revision="model-revision",
                dataset_file=None,
                dataset_id="scenario",
                dataset_revision="scenario-revision",
                benchmark_dataset_id="benchmark",
                benchmark_dataset_revision="benchmark-revision",
                benchmark_train_split="train",
                benchmark_test_split="test",
                max_length=2_512,
                train_batch_size=2,
                eval_batch_size=2,
                gradient_accumulation_steps=2,
                learning_rate=2e-5,
                attn_implementation="sdpa",
                train_size=89_000,
                min_eval_size=1_000,
                last_output_dir=str(root / "last"),
                best_output_dir=str(root / "best"),
                output_dir=str(root / "rolling"),
                hub_last_model_id="org/last",
                hub_best_model_id="org/best",
            )

            summary = save_dual_final_artifacts(
                FakeTrainer(state), FakeTokenizer(), args, LAW_CONFIG
            )

            best_bytes = (root / "best" / "adapter_model.safetensors").read_bytes()
            last_bytes = (root / "last" / "adapter_model.safetensors").read_bytes()
            self.assertEqual(best_bytes, b"best")
            self.assertEqual(last_bytes, b"last")
            self.assertNotEqual(best_bytes, last_bytes)
            self.assertEqual(summary["final_global_step"], 22_250)
            best_manifest = json.loads(
                (root / "best" / "artifact_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            last_manifest = json.loads(
                (root / "last" / "artifact_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(best_manifest["artifact_role"], "best-eval-loss")
            self.assertEqual(last_manifest["artifact_role"], "last-full-epoch")


if __name__ == "__main__":
    unittest.main()
