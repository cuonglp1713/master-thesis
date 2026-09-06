import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.scripts.raft_p100_5docs_cot_a import (
    resume_training_law_checkpoint_21500 as resume_script,
)
from src.scripts.training_raft_common import (
    build_training_arguments,
    finalize_runtime_args,
    parse_args,
)


def matching_training_arguments(**overrides):
    values = dict(resume_script.EXPECTED_SAVED_TRAINING_ARGUMENTS)
    values.update(overrides)
    return SimpleNamespace(**values)


def create_checkpoint(root, *, global_step=21_500, max_steps=22_250):
    checkpoint = Path(root) / "checkpoint-21500"
    checkpoint.mkdir()
    for filename in resume_script.REQUIRED_CHECKPOINT_FILES:
        (checkpoint / filename).write_bytes(b"placeholder")
    (checkpoint / "adapter_model.safetensors").write_bytes(b"adapter")
    (checkpoint / "trainer_state.json").write_text(
        json.dumps(
            {
                "global_step": global_step,
                "max_steps": max_steps,
                "epoch": global_step / max_steps,
            }
        ),
        encoding="utf-8",
    )
    return checkpoint


class ResumeLawCheckpoint21500Test(unittest.TestCase):
    def test_valid_checkpoint_reports_exact_remaining_schedule(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            checkpoint = create_checkpoint(directory)
            with patch.object(
                resume_script,
                "_load_saved_training_arguments",
                return_value=matching_training_arguments(),
            ):
                report = resume_script.validate_resume_checkpoint(checkpoint)

        self.assertEqual(report["global_step"], 21_500)
        self.assertEqual(report["max_steps"], 22_250)
        self.assertEqual(report["remaining_optimizer_steps"], 750)
        self.assertEqual(report["remaining_train_records"], 3_000)
        self.assertEqual(
            report["dataset_revision"],
            "62978c379c309c35869598979388eb57c08ca94b",
        )
        self.assertEqual(report["source_wandb_run_name"], resume_script.WANDB_V2_RUN_NAME)
        self.assertTrue(report["wandb_run_name"].endswith("-v3"))

    def test_rejects_state_from_wrong_global_step(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            checkpoint = create_checkpoint(directory, global_step=21_499)
            with patch.object(
                resume_script,
                "_load_saved_training_arguments",
                return_value=matching_training_arguments(),
            ):
                with self.assertRaisesRegex(RuntimeError, "global_step"):
                    resume_script.validate_resume_checkpoint(checkpoint)

    def test_rejects_checkpoint_without_rng_state(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            checkpoint = create_checkpoint(directory)
            (checkpoint / "rng_state.pth").unlink()
            with self.assertRaisesRegex(RuntimeError, "rng_state.pth"):
                resume_script.validate_resume_checkpoint(checkpoint)

    def test_rejects_ignore_data_skip_or_batch_recipe_drift(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            checkpoint = create_checkpoint(directory)
            with patch.object(
                resume_script,
                "_load_saved_training_arguments",
                return_value=matching_training_arguments(
                    ignore_data_skip=True,
                    gradient_accumulation_steps=2,
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "ignore_data_skip"):
                    resume_script.validate_resume_checkpoint(checkpoint)

    def test_source_checkpoint_must_come_from_v2_run(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            checkpoint = create_checkpoint(directory)
            with patch.object(
                resume_script,
                "_load_saved_training_arguments",
                return_value=matching_training_arguments(
                    run_name=resume_script.ORIGINAL_WANDB_RUN_NAME
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "run_name"):
                    resume_script.validate_resume_checkpoint(checkpoint)

    def test_forwarded_arguments_are_locked_and_max_length_is_dynamic(self):
        argv = resume_script.build_common_training_argv()
        self.assertEqual(
            argv[argv.index("--dataset-revision") + 1],
            resume_script.DATASET_REVISION,
        )
        self.assertEqual(
            argv[argv.index("--resume-from-checkpoint") + 1],
            str(resume_script.CHECKPOINT_DIR),
        )
        self.assertEqual(
            argv[argv.index("--wandb-run-name") + 1],
            resume_script.WANDB_V3_RUN_NAME,
        )
        self.assertNotIn("--max-length", argv)
        self.assertIn("--deduplicate", argv)
        self.assertIn("--shuffle-documents", argv)

    def test_current_trainer_recipe_keeps_data_skip_enabled(self):
        argv = ["resume-test", *resume_script.build_common_training_argv()]
        with patch("sys.argv", argv):
            args = finalize_runtime_args(
                parse_args(resume_script.CONFIG), resume_script.CONFIG
            )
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

        self.assertFalse(training_args.ignore_data_skip)
        self.assertFalse(training_args.save_only_model)
        self.assertEqual(training_args.run_name, resume_script.WANDB_V3_RUN_NAME)
        self.assertEqual(training_args.gradient_accumulation_steps, 4)

    def test_new_wandb_run_drops_old_resume_identity(self):
        environment = {
            "WANDB_RUN_ID": "old-id",
            "WANDB_RESUME": "must",
            "WANDB_NAME": "old-name",
            "WANDB_ENTITY": "keep-me",
        }
        with patch.dict(os.environ, environment, clear=True):
            resume_script._force_new_wandb_run()
            self.assertNotIn("WANDB_RUN_ID", os.environ)
            self.assertNotIn("WANDB_RESUME", os.environ)
            self.assertNotIn("WANDB_NAME", os.environ)
            self.assertEqual(os.environ["WANDB_ENTITY"], "keep-me")

    def test_rejects_distributed_world_size_that_changes_effective_batch(self):
        with patch.dict(os.environ, {"WORLD_SIZE": "2"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "WORLD_SIZE=2"):
                resume_script._validate_single_process_resume()


if __name__ == "__main__":
    unittest.main()
