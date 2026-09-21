import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.scripts.raft_pmix_p80_5docs_a import (
    resume_training_medical_checkpoint_18000 as resume_script,
)
from src.scripts.training_raft_common import (
    ANSWER_ONLY_TARGET_FORMAT,
    build_training_arguments,
    finalize_runtime_args,
    parse_args,
)


def matching_training_arguments(**overrides):
    values = dict(resume_script.EXPECTED_SAVED_TRAINING_ARGUMENTS)
    values.update(overrides)
    return SimpleNamespace(**values)


def create_checkpoint(root, *, global_step=18_000, max_steps=29_000):
    checkpoint = Path(root) / "checkpoint-18000"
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


class ResumeMedicalCheckpoint18000Test(unittest.TestCase):
    def test_valid_checkpoint_reports_exact_remaining_schedule(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            checkpoint = create_checkpoint(directory)
            with patch.object(
                resume_script,
                "_load_saved_training_arguments",
                return_value=matching_training_arguments(),
            ):
                report = resume_script.validate_resume_checkpoint(checkpoint)

        self.assertEqual(report["global_step"], 18_000)
        self.assertEqual(report["max_steps"], 29_000)
        self.assertEqual(report["remaining_optimizer_steps"], 11_000)
        self.assertEqual(report["remaining_train_records"], 44_000)
        self.assertEqual(
            report["dataset_revision"],
            "633aa27ce157492af0970867c8cb69db83cba93e",
        )
        self.assertEqual(report["target_format"], ANSWER_ONLY_TARGET_FORMAT)
        self.assertEqual(
            report["source_wandb_run_name"],
            resume_script.ORIGINAL_WANDB_RUN_NAME,
        )
        self.assertTrue(report["wandb_run_name"].endswith("-v2"))

    def test_rejects_wrong_step_or_schedule(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            checkpoint = create_checkpoint(directory, global_step=17_999)
            with patch.object(
                resume_script,
                "_load_saved_training_arguments",
                return_value=matching_training_arguments(),
            ):
                with self.assertRaisesRegex(RuntimeError, "global_step"):
                    resume_script.validate_resume_checkpoint(checkpoint)

        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            checkpoint = create_checkpoint(directory, max_steps=28_999)
            with self.assertRaisesRegex(RuntimeError, "max_steps"):
                resume_script.validate_resume_checkpoint(checkpoint)

    def test_rejects_incomplete_checkpoint(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            checkpoint = create_checkpoint(directory)
            (checkpoint / "optimizer.pt").unlink()
            with self.assertRaisesRegex(RuntimeError, "optimizer.pt"):
                resume_script.validate_resume_checkpoint(checkpoint)

    def test_rejects_recipe_or_source_run_drift(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            checkpoint = create_checkpoint(directory)
            with patch.object(
                resume_script,
                "_load_saved_training_arguments",
                return_value=matching_training_arguments(
                    gradient_accumulation_steps=2,
                    ignore_data_skip=True,
                    run_name="wrong-run",
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "gradient_accumulation_steps"):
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
            resume_script.RESUME_WANDB_RUN_NAME,
        )
        self.assertNotIn("--max-length", argv)
        self.assertIn("--deduplicate", argv)
        self.assertIn("--shuffle-documents", argv)

    def test_current_trainer_recipe_keeps_exact_resume_state(self):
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
        self.assertEqual(training_args.run_name, resume_script.RESUME_WANDB_RUN_NAME)
        self.assertEqual(training_args.per_device_train_batch_size, 1)
        self.assertEqual(training_args.gradient_accumulation_steps, 4)

    def test_new_wandb_run_and_single_process_gate(self):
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

        with patch.dict(os.environ, {"WORLD_SIZE": "2"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "WORLD_SIZE=2"):
                resume_script._validate_single_process_resume()


if __name__ == "__main__":
    unittest.main()
