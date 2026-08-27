import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from datasets import Dataset

from src.scripts.q_g_d1_d2_cot_a.training_law import CONFIG as LAW_P100_CONFIG
from src.scripts.raft_pmix_p60_3docs_cot_a.training_law import (
    CONFIG as LAW_P60_CONFIG,
    REPAIRED_DATASET_REVISION,
)
from src.scripts.raft_pmix_p80_3docs_cot_a.training_law import (
    CONFIG as LAW_P80_CONFIG,
)
from src.scripts.training_raft_common import (
    MODEL_BASE,
    MODEL_REVISION,
    balance_pmix_pool,
    build_training_arguments,
    clean_and_shuffle_dataframe,
    combine_documents,
    create_instruction,
    finalize_runtime_args,
    parse_args,
    split_dataset,
    validate_training_schedule,
)


def make_row(index, has_gold):
    return {
        "source_row_id": index,
        "golden_context": f"GOLD_VISIBLE_{index}",
        "distractor_1": f"D1_{index}",
        "distractor_2": f"D2_{index}",
        "distractor_3": None if has_gold else f"D3_{index}",
        "has_gold": has_gold,
        "question": f"Đây là câu hỏi pháp luật đủ dài số {index}?",
        "CoT": f"Suy luận nguyên bản {index}",
        "answer": f"Đáp án nguyên bản {index}",
    }


class PmixP60TrainingPipelineTest(unittest.TestCase):
    def setUp(self):
        self.clean_args = SimpleNamespace(
            min_question_chars=10,
            deduplicate=True,
            shuffle_documents=False,
        )

    def runtime_args(self, config=LAW_P60_CONFIG):
        argv = ["check", "--validate-only", "--no-wandb", "--no-push-to-hub"]
        with patch.object(sys, "argv", argv):
            return finalize_runtime_args(parse_args(config), config)

    def test_config_pins_repaired_revision_and_exact_scenario(self):
        self.assertEqual(
            LAW_P60_CONFIG.dataset_id,
            "strongpear/law_raft_pmix_p60_3docs_cot_a_bge_m3",
        )
        self.assertEqual(
            REPAIRED_DATASET_REVISION,
            "e7f09e8d45b3ccbd31fb82017bff63b730ecc24a",
        )
        self.assertEqual(
            LAW_P60_CONFIG.dataset_revision, REPAIRED_DATASET_REVISION
        )
        self.assertNotEqual(
            LAW_P60_CONFIG.dataset_revision,
            "ccf963d9bebbf4b2d8730b2d56a9d71337d75b9c",
        )
        self.assertEqual(LAW_P60_CONFIG.document_mode, "raft_pmix_3docs")
        self.assertEqual(
            LAW_P60_CONFIG.scenario_name, "RAFT_PMIX_P60_3DOCS_CoT_A"
        )
        self.assertEqual(
            LAW_P60_CONFIG.version_prefix, "RAFT_PMIX_P60_3DOCS_CoT_A"
        )
        self.assertEqual(LAW_P60_CONFIG.mix_gold_percent, 60)
        self.assertEqual(LAW_P60_CONFIG.train_size, 89_000)
        self.assertFalse(LAW_P60_CONFIG.require_complete_canonical_train)
        self.assertEqual(MODEL_BASE, "meta-llama/Llama-3.1-8B")
        self.assertEqual(
            MODEL_REVISION, "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"
        )

    def test_law_instruction_intro_is_identical_to_p80(self):
        self.assertEqual(
            LAW_P60_CONFIG.instruction_intro,
            LAW_P80_CONFIG.instruction_intro,
        )

    def test_prompt_composition_preserves_original_targets(self):
        source_rows = [make_row(index, index < 6) for index in range(10)]
        dataframe, statistics = clean_and_shuffle_dataframe(
            Dataset.from_list(source_rows), self.clean_args, LAW_P60_CONFIG
        )

        self.assertEqual(
            statistics["mix_after_deduplication"],
            {"gold": 6, "no_gold": 4},
        )
        gold_row = dataframe.iloc[0]
        no_gold_row = dataframe.iloc[6]
        self.assertEqual(
            gold_row["context"],
            combine_documents(["GOLD_VISIBLE_0", "D1_0", "D2_0"]),
        )
        self.assertEqual(
            no_gold_row["context"],
            combine_documents(["D1_6", "D2_6", "D3_6"]),
        )
        self.assertNotIn("GOLD_VISIBLE_6", no_gold_row["context"])
        self.assertEqual(no_gold_row["CoT"], source_rows[6]["CoT"])
        self.assertEqual(no_gold_row["answer"], source_rows[6]["answer"])
        prompt = create_instruction(no_gold_row, LAW_P60_CONFIG)
        self.assertNotIn("has_gold", prompt)
        self.assertIn(source_rows[6]["CoT"], prompt)
        self.assertIn(source_rows[6]["answer"], prompt)

    def test_pool_and_train_eval_splits_are_exact_60_40(self):
        source_rows = [make_row(index, index < 60) for index in range(100)]
        dataframe, _ = clean_and_shuffle_dataframe(
            Dataset.from_list(source_rows), self.clean_args, LAW_P60_CONFIG
        )
        dataframe["max_length"] = 128
        balanced, statistics = balance_pmix_pool(dataframe, 60)
        self.assertEqual(
            statistics["after"], {"gold": 60, "no_gold": 40, "total": 100}
        )

        splits = split_dataset(
            balanced,
            train_size=50,
            min_eval_size=1,
            mix_gold_percent=60,
        )
        for split_name in ("train", "test"):
            contexts = list(splits[split_name]["context"])
            gold = sum("GOLD_VISIBLE" in context for context in contexts)
            self.assertEqual(gold, 30)
            self.assertEqual(len(contexts) - gold, 20)

    def test_effective_batch_schedule_and_dual_destinations(self):
        args = self.runtime_args()
        self.assertEqual(args.train_batch_size, 2)
        self.assertEqual(args.eval_batch_size, 2)
        self.assertEqual(args.gradient_accumulation_steps, 2)
        self.assertEqual(
            args.train_batch_size * args.gradient_accumulation_steps, 4
        )
        self.assertEqual(validate_training_schedule(89_000, args), 22_250)
        self.assertNotEqual(args.best_output_dir, args.last_output_dir)
        self.assertNotEqual(args.hub_best_model_id, args.hub_last_model_id)
        self.assertEqual(
            args.hub_best_model_id,
            "strongpear/Llama3.1-8B-RAFT_PMIX_P60_3DOCS_CoT_A-LAW-"
            "Instruct-r64-best-eval-loss",
        )
        self.assertEqual(
            args.hub_last_model_id,
            "strongpear/Llama3.1-8B-RAFT_PMIX_P60_3DOCS_CoT_A-LAW-"
            "Instruct-r64-last-full-epoch",
        )

    def test_one_epoch_no_early_stopping_recipe_is_unchanged(self):
        args = self.runtime_args()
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

        self.assertEqual(training_args.num_train_epochs, 1)
        self.assertFalse(training_args.load_best_model_at_end)
        self.assertTrue(training_args.prediction_loss_only)
        self.assertEqual(training_args.optim.value, "paged_adamw_8bit")
        self.assertEqual(training_args.lr_scheduler_type.value, "cosine")
        self.assertEqual(training_args.warmup_steps, 100)
        self.assertEqual(training_args.max_grad_norm, 1.0)
        self.assertEqual(training_args.learning_rate, 2e-5)

    def test_legacy_p80_and_p100_modes_and_output_ids_are_unchanged(self):
        p80_args = self.runtime_args(LAW_P80_CONFIG)
        p100_args = self.runtime_args(LAW_P100_CONFIG)
        self.assertEqual(LAW_P80_CONFIG.document_mode, "raft_pmix_p80_3docs")
        self.assertEqual(LAW_P80_CONFIG.mix_gold_percent, 80)
        self.assertEqual(
            p80_args.hub_model_id,
            "strongpear/Llama3.1-8B-RAFT_PMIX_P80_3DOCS_CoT_A-LAW-Instruct-r64",
        )
        self.assertEqual(LAW_P100_CONFIG.document_mode, "q_g_d1_d2")
        self.assertIsNone(LAW_P100_CONFIG.mix_gold_percent)
        self.assertEqual(
            p100_args.hub_model_id,
            "strongpear/Llama3.1-8B-Q_G_D1_D2_CoT_A-LAW-Instruct-r64",
        )


if __name__ == "__main__":
    unittest.main()
