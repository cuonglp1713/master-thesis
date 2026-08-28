import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from datasets import Dataset

from src.scripts.q_g_d1_d2_cot_a.training_law import CONFIG as LAW_P100_CONFIG
from src.scripts.raft_pmix_p40_3docs_cot_a.training_law import (
    CONFIG as LAW_P40_CONFIG,
    DATASET_REVISION,
)
from src.scripts.raft_pmix_p60_3docs_cot_a.training_law import (
    CONFIG as LAW_P60_CONFIG,
)
from src.scripts.raft_pmix_p80_3docs_cot_a.training_law import (
    CONFIG as LAW_P80_CONFIG,
)
from src.scripts.training_raft_common import (
    MODEL_BASE,
    MODEL_REVISION,
    balance_pmix_pool,
    build_training_arguments,
    calculate_pmix_minimum_pool_max_length,
    clean_and_shuffle_dataframe,
    combine_documents,
    finalize_runtime_args,
    parse_args,
    split_dataset,
    validate_hub_revision_pins,
    validate_training_schedule,
)


PINNED_TEST_REVISION = "1" * 40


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


class PmixP40TrainingPipelineTest(unittest.TestCase):
    def setUp(self):
        self.clean_args = SimpleNamespace(
            min_question_chars=10,
            deduplicate=True,
            shuffle_documents=False,
        )

    def runtime_args(self, config=LAW_P40_CONFIG, revision=PINNED_TEST_REVISION):
        argv = ["check", "--validate-only", "--no-wandb", "--no-push-to-hub"]
        if revision is not None:
            argv.extend(["--dataset-revision", revision])
        with patch.object(sys, "argv", argv):
            return finalize_runtime_args(parse_args(config), config)

    def test_config_is_p40_and_pins_audited_hub_sha(self):
        self.assertEqual(
            LAW_P40_CONFIG.dataset_id,
            "strongpear/law_raft_pmix_p40_3docs_cot_a_bge_m3",
        )
        self.assertEqual(
            DATASET_REVISION,
            "fca96ea6fd9948d0a0be0636844554790da1beb4",
        )
        self.assertEqual(LAW_P40_CONFIG.mix_gold_percent, 40)
        self.assertEqual(LAW_P40_CONFIG.train_size, 89_000)
        self.assertEqual(LAW_P40_CONFIG.document_mode, "raft_pmix_3docs")
        self.assertEqual(
            LAW_P40_CONFIG.scenario_name, "RAFT_PMIX_P40_3DOCS_CoT_A"
        )
        self.assertEqual(MODEL_BASE, "meta-llama/Llama-3.1-8B")
        self.assertEqual(
            MODEL_REVISION, "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"
        )
        validate_hub_revision_pins(self.runtime_args(revision=None))
        validate_hub_revision_pins(self.runtime_args())

    def test_pmix_length_floor_accounts_for_post_iqr_balance(self):
        import pandas as pd

        # Overall 5th smallest length is 5, but P40 needs 2 gold + 3 no-gold.
        # The second gold row is length 100, so a global-only floor would leave
        # too few gold rows after exact 40/60 pool balancing.
        dataframe = pd.DataFrame(
            {
                "has_gold": [True, True, True, False, False, False, False],
                "max_length": [1, 100, 101, 2, 3, 4, 5],
            }
        )
        threshold = calculate_pmix_minimum_pool_max_length(
            dataframe,
            minimum_records_to_keep=5,
            mix_gold_percent=40,
        )
        self.assertEqual(threshold, 100)

    def test_prompt_and_original_targets_follow_same_common_pipeline(self):
        source_rows = [make_row(index, index < 4) for index in range(10)]
        dataframe, statistics = clean_and_shuffle_dataframe(
            Dataset.from_list(source_rows), self.clean_args, LAW_P40_CONFIG
        )
        self.assertEqual(
            statistics["mix_after_deduplication"], {"gold": 4, "no_gold": 6}
        )
        gold_row = dataframe.iloc[0]
        no_gold_row = dataframe.iloc[4]
        self.assertEqual(
            gold_row["context"],
            combine_documents(["GOLD_VISIBLE_0", "D1_0", "D2_0"]),
        )
        self.assertEqual(
            no_gold_row["context"], combine_documents(["D1_4", "D2_4", "D3_4"])
        )
        self.assertEqual(no_gold_row["CoT"], source_rows[4]["CoT"])
        self.assertEqual(no_gold_row["answer"], source_rows[4]["answer"])

    def test_pool_train_and_eval_are_exact_40_60(self):
        rows = [make_row(index, index < 40) for index in range(100)]
        dataframe, _ = clean_and_shuffle_dataframe(
            Dataset.from_list(rows), self.clean_args, LAW_P40_CONFIG
        )
        dataframe["max_length"] = 128
        balanced, statistics = balance_pmix_pool(dataframe, 40)
        self.assertEqual(
            statistics["after"], {"gold": 40, "no_gold": 60, "total": 100}
        )
        splits = split_dataset(
            balanced,
            train_size=50,
            min_eval_size=1,
            mix_gold_percent=40,
        )
        for split_name in ("train", "test"):
            contexts = list(splits[split_name]["context"])
            gold = sum("GOLD_VISIBLE" in context for context in contexts)
            self.assertEqual(gold, 20)
            self.assertEqual(len(contexts) - gold, 30)

    def test_schedule_dual_destinations_and_recipe_match_p60(self):
        args = self.runtime_args()
        self.assertEqual(args.train_batch_size, 2)
        self.assertEqual(args.eval_batch_size, 2)
        self.assertEqual(args.gradient_accumulation_steps, 2)
        self.assertEqual(validate_training_schedule(89_000, args), 22_250)
        self.assertIn("P40", args.hub_best_model_id)
        self.assertTrue(args.hub_best_model_id.endswith("-best-eval-loss"))
        self.assertTrue(args.hub_last_model_id.endswith("-last-full-epoch"))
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
        self.assertEqual(training_args.save_steps, 500)
        self.assertEqual(training_args.eval_steps, 1_000)

    def test_legacy_configs_and_law_instruction_are_unchanged(self):
        self.assertEqual(LAW_P40_CONFIG.instruction_intro, LAW_P60_CONFIG.instruction_intro)
        self.assertEqual(LAW_P60_CONFIG.mix_gold_percent, 60)
        self.assertEqual(LAW_P80_CONFIG.mix_gold_percent, 80)
        self.assertIsNone(LAW_P100_CONFIG.mix_gold_percent)
        self.assertEqual(LAW_P80_CONFIG.document_mode, "raft_pmix_p80_3docs")
        for config in (LAW_P60_CONFIG, LAW_P80_CONFIG, LAW_P100_CONFIG):
            args = self.runtime_args(config, revision=config.dataset_revision)
            validate_hub_revision_pins(args)


if __name__ == "__main__":
    unittest.main()
