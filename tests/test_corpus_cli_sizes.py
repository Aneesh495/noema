"""The CLI must reject invalid corpus sizes before touching outputs."""

from pathlib import Path
from unittest import TestCase

from click.testing import CliRunner

from noema.cli import main


class TestCorpusCliSizes(TestCase):
    def test_negative_counts_leave_both_existing_outputs_untouched(self):
        runner = CliRunner()
        with runner.isolated_filesystem():
            output = Path("corpus")
            output.mkdir()
            train = output / "train_controlled.jsonl"
            evaluation = output / "eval_controlled.jsonl"
            train.write_text("existing training\n", encoding="utf-8")
            evaluation.write_text("existing evaluation\n", encoding="utf-8")

            for option in ("--num-train", "--num-eval"):
                with self.subTest(option=option):
                    result = runner.invoke(main, [
                        "data", "--output", str(output),
                        "--num-train", "-1" if option == "--num-train" else "1",
                        "--num-eval", "-1" if option == "--num-eval" else "1",
                    ])
                    self.assertEqual(result.exit_code, 2, result.output)
                    self.assertIn(option, result.output)
                    self.assertEqual(train.read_text(encoding="utf-8"), "existing training\n")
                    self.assertEqual(evaluation.read_text(encoding="utf-8"), "existing evaluation\n")

    def test_zero_counts_remain_valid(self):
        runner = CliRunner()
        with runner.isolated_filesystem():
            result = runner.invoke(main, ["data", "--num-train", "0", "--num-eval", "0"])
            self.assertEqual(result.exit_code, 0, result.output)
            files = list(Path("data").glob("*.jsonl"))
            self.assertEqual(len(files), 2)
            self.assertTrue(all(path.stat().st_size == 0 for path in files))


def test_data_rejects_blocked_eval_destination_before_overwriting_train(tmp_path):
    train_path = tmp_path / "train_controlled.jsonl"
    train_path.write_text("prior train corpus\n", encoding="utf-8")
    (tmp_path / "eval_controlled.jsonl").mkdir()
    result = CliRunner().invoke(
        main, ["data", "--output", str(tmp_path), "--num-train", "1", "--num-eval", "1"]
    )
    assert train_path.read_text(encoding="utf-8") == "prior train corpus\n"
    assert result.exit_code != 0
    assert "eval_controlled.jsonl" in result.output
    assert "regular file" in result.output
