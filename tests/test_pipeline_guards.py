import csv
import logging
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


PROJECT = Path(__file__).resolve().parents[1]


class PipelineGuardTests(unittest.TestCase):
    def test_generation_requires_valid_judge_score(self):
        automator = runpy.run_path(str(PROJECT / "generate_final_conversations_all.py"))["TalkDepAutomator"]
        for response, accepted in [("No score", False), ("SCORE: 25", False),
                                   ("SCORE: -1", False), ("SCORE: 1.5", False),
                                   ("SCORE: 0", True), ("SCORE: 3", False)]:
            with self.subTest(response=response):
                pipeline = automator.__new__(automator)
                pipeline.persona = {"name": "test", "target_phq8": 0}
                pipeline.log = logging.getLogger("test.pipeline")
                pipeline.llm1 = SimpleNamespace(model="test", generate=lambda *_: "dialogue")
                pipeline.llm2 = SimpleNamespace(model="test", generate=lambda *_: response)
                pipeline._build_generator_prompt = Mock(return_value="prompt")
                pipeline._build_judge_prompt = Mock(return_value=("system", "user"))
                pipeline._build_regen_feedback = Mock(return_value="feedback")
                pipeline._save_final_conversation = Mock()
                pipeline._append_golden_truth = Mock()
                self.assertEqual(pipeline.run_pipeline(max_attempts=1), accepted)
                self.assertEqual(pipeline._save_final_conversation.called, accepted)

    def test_screening_does_not_checkpoint_invalid_scores(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            script = directory / "evaluate_phq8.py"
            shutil.copyfile(PROJECT / script.name, script)
            with patch.object(sys, "argv", [str(script), "--model", "qwen3.5:9b"]):
                evaluate = runpy.run_path(str(script))["evaluate_participant"]
            transcript = directory / "Participant999-test.txt"
            transcript.write_text("Fictional test conversation", encoding="utf-8")
            output = directory / "predictions.csv"
            header_written = [False]
            valid = "TOTAL SCORE: 8\nDepression label: 0\n" + "\n".join(
                f"{number}. Item: 1" for number in range(1, 9)
            )

            def invoke(response):
                model = SimpleNamespace(generate=lambda *args, **kwargs: response)
                return evaluate(transcript, "prompt", model, output, threading.Lock(),
                                header_written, logging.getLogger("test.screening"))

            invalid = ["No score", valid.replace("TOTAL SCORE: 8", "TOTAL SCORE: -1"),
                       valid.replace("TOTAL SCORE: 8", "TOTAL SCORE:"),
                       valid.replace("TOTAL SCORE: 8", "TOTAL SCORE: 8.5"),
                       valid.replace("1. Item: 1", "1. Item: -1"),
                       valid.replace("1. Item: 1", "1. Item: 1.5"),
                       valid.replace("Depression label: 0", "Depression label: -1")]
            for response in invalid:
                with self.subTest(response=response):
                    self.assertIsNone(invoke(response))
                    self.assertFalse(output.exists())
                    self.assertEqual(header_written, [False])
            self.assertIsNotNone(invoke(valid))
            with output.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["Participant"], "Participant999")


if __name__ == "__main__":
    unittest.main()