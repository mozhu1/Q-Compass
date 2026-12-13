import json
import math
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import infer_iqa


class DatasetSetupTests(unittest.TestCase):
    def test_cli_defaults_to_koniq_test_and_accepts_another_split(self):
        args = infer_iqa.parse_args(["base-model", "adapter"])
        self.assertEqual(Path(args.input_jsonl), infer_iqa.PROJECT_ROOT / "KONIQ/test.jsonl")
        args = infer_iqa.parse_args(["base-model", "adapter", "--input-jsonl", "other.jsonl"])
        self.assertEqual(args.input_jsonl, "other.jsonl")
        args = infer_iqa.parse_args(["base-model", "adapter", "val.jsonl"])
        self.assertEqual(args.input_jsonl, "val.jsonl")

    def test_cli_rejects_two_conflicting_dataset_arguments(self):
        with self.assertRaises(SystemExit):
            infer_iqa.parse_args(["base-model", "adapter", "val.jsonl", "--input-jsonl", "test.jsonl"])

    def test_relative_images_require_a_configured_parent(self):
        with TemporaryDirectory() as directory:
            dataset = Path(directory) / "test.jsonl"
            dataset.write_text(json.dumps({"problem": "<image>Assess quality.", "answer": "3.00", "images": ["image.jpg"]}), encoding="utf-8")
            with patch.dict(infer_iqa.os.environ, {"KONIQ_PARENT": str(Path(directory) / "missing")}):
                with self.assertRaisesRegex(FileNotFoundError, "Set KONIQ_PARENT"):
                    infer_iqa.load_jsonl(str(dataset))


class ExtractScoreTests(unittest.TestCase):
    def test_prefers_last_valid_number_in_last_answer_block(self):
        text = "score: 1.2 <answer>estimate 3.40 / 5</answer>"
        self.assertEqual(infer_iqa.extract_score(text), (5.0, "answer_tag"))

    def test_falls_back_to_last_keyword_score(self):
        text = "score: 2.1; revised rating = 3.7"
        self.assertEqual(infer_iqa.extract_score(text), (3.7, "keyword_fallback"))

    def test_falls_back_to_last_valid_number(self):
        text = "Two observations: 99 is invalid; final estimate 4.25."
        self.assertEqual(infer_iqa.extract_score(text), (4.25, "last_number_fallback"))

    def test_rejects_text_without_score_in_range(self):
        self.assertEqual(
            infer_iqa.extract_score("resolution 1024 by 768"),
            (None, "invalid_or_missing_score"),
        )

    def test_rejects_zero_parsed_from_garbled_fallback(self):
        text = "least least least 0000 random 0"
        self.assertEqual(
            infer_iqa.extract_usable_score(text),
            (None, "suspicious_zero_output"),
        )

    def test_rejects_nonzero_parsed_from_garbled_fallback(self):
        text = "least least least 0000 random 3"
        self.assertEqual(
            infer_iqa.extract_usable_score(text),
            (None, "suspicious_zero_output"),
        )

    def test_accepts_reasoned_zero_in_answer_tag(self):
        text = (
            "The image is entirely black and contains no perceptible visual detail, "
            "so its quality is the lowest possible. <answer>0.00</answer>"
        )
        self.assertEqual(infer_iqa.extract_usable_score(text), (0.0, "answer_tag"))

    def test_rejects_unreasoned_zero_in_answer_tag(self):
        self.assertEqual(
            infer_iqa.extract_usable_score("also-end <answer>0</answer>"),
            (None, "suspicious_zero_output"),
        )


class RetryPolicyTests(unittest.TestCase):
    def test_legacy_fallback_avoids_retry(self):
        infos = [
            infer_iqa.extract_usable_score(
                "The image quality reasoning is complete; final score 3.6"
            )
        ]
        failed = [index for index, info in enumerate(infos) if infer_iqa.mean_valid([info[0]]) is None]
        self.assertEqual(failed, [])

    def test_retry_uses_same_legacy_parser(self):
        responses = ["The image quality reasoning is complete; final score 3.6"]
        with (
            patch.object(infer_iqa, "scaled_lora", return_value=nullcontext()),
            patch.object(infer_iqa, "generate_responses", return_value=responses) as generate,
        ):
            scores, final_responses, histories, attempts = infer_iqa.retry_failed_examples(
                [{}], object(), object(), None, 64
            )

        self.assertEqual(scores, [3.6])
        self.assertEqual(final_responses, responses)
        self.assertEqual(histories, [responses])
        self.assertEqual(attempts, [1])
        generate.assert_called_once()


class CsvPersistenceTests(unittest.TestCase):
    def test_special_model_text_round_trips_across_write_and_append(self):
        special_text = (
            'quote " comma, newline\n backslash \\ nul \0 '
            "csv escape \x1f control prefix \x1e"
        )
        rows = []
        for index in range(2):
            row = {column: "" for column in infer_iqa.RESULT_COLUMNS}
            row.update(
                image_name=f"image-{index}.jpg",
                image_path=f"/tmp/image-{index}.jpg",
                initial_response=special_text,
                pred_score="1.23",
                mean_pred_score="1.23",
                label_score="1.00",
            )
            rows.append(row)

        with TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            infer_iqa.write_rows(
                str(path), rows[:1], infer_iqa.RESULT_COLUMNS
            )
            infer_iqa.append_result_rows(
                str(path), rows[1:], infer_iqa.RESULT_COLUMNS
            )
            loaded = infer_iqa.iter_output_rows(str(path))
            raw_bytes = path.read_bytes()

        self.assertEqual([row["initial_response"] for row in loaded], [special_text] * 2)
        self.assertNotIn(b"\x00", raw_bytes)


class GpuMemoryWaitTests(unittest.TestCase):
    def test_impossible_memory_threshold_fails_without_sleeping(self):
        gib = 1024**3
        with (
            patch.object(infer_iqa.torch.cuda, "is_available", return_value=True),
            patch.object(infer_iqa.torch.cuda, "device_count", return_value=1),
            patch.object(infer_iqa.torch.cuda, "mem_get_info", return_value=(7 * gib, 8 * gib)),
            patch.object(infer_iqa.time, "sleep") as sleep,
        ):
            with self.assertRaisesRegex(ValueError, "INFER_MIN_FREE_GB"):
                infer_iqa.wait_for_gpu_free_memory(20)
        sleep.assert_not_called()

    def test_waits_until_the_gpu_has_enough_free_memory(self):
        gib = 1024**3
        with (
            patch.object(infer_iqa.torch.cuda, "is_available", return_value=True),
            patch.object(infer_iqa.torch.cuda, "device_count", return_value=1),
            patch.object(
                infer_iqa.torch.cuda,
                "mem_get_info",
                side_effect=[(10 * gib, 24 * gib), (22 * gib, 24 * gib)],
            ),
            patch.object(infer_iqa.time, "sleep") as sleep,
        ):
            infer_iqa.wait_for_gpu_free_memory(20)
        sleep.assert_called_once_with(8.0)


class IqaMetricTests(unittest.TestCase):
    def test_error_metrics_and_correlations(self):
        metrics = infer_iqa.compute_iqa_metrics([1.0, 2.0, 4.0], [1.0, 3.0, 5.0])
        self.assertAlmostEqual(metrics["PLCC"], 0.9819805060619657)
        self.assertAlmostEqual(metrics["SRCC"], 1.0)
        self.assertAlmostEqual(metrics["MAE"], 2 / 3)
        self.assertAlmostEqual(metrics["RMSE"], math.sqrt(2 / 3))

    def test_negative_correlations_keep_their_sign_and_original_errors(self):
        metrics = infer_iqa.compute_iqa_metrics([3.0, 2.0, 1.0], [1.0, 2.0, 3.0])
        self.assertAlmostEqual(metrics["PLCC"], -1.0)
        self.assertAlmostEqual(metrics["SRCC"], -1.0)
        self.assertAlmostEqual(metrics["MAE"], 4 / 3)
        self.assertAlmostEqual(metrics["RMSE"], math.sqrt(8 / 3))

    def test_undefined_correlations_still_report_valid_error_metrics(self):
        for predictions, labels, error in [([2.0], [3.0], 1.0), ([2.0, 2.0], [1.0, 3.0], 1.0)]:
            with self.subTest(predictions=predictions):
                metrics = infer_iqa.compute_iqa_metrics(predictions, labels)
                self.assertIsNone(metrics["PLCC"])
                self.assertIsNone(metrics["SRCC"])
                self.assertEqual(metrics["MAE"], error)
                self.assertEqual(metrics["RMSE"], error)
        self.assertTrue(all(value is None for value in infer_iqa.compute_iqa_metrics([], []).values()))

    def test_rejects_unpaired_or_nonfinite_values(self):
        for predictions, labels in [([1.0], []), ([float("nan")], [1.0]), ([1.0], [float("inf")])]:
            with self.subTest(predictions=predictions, labels=labels), self.assertRaises(ValueError):
                infer_iqa.compute_iqa_metrics(predictions, labels)

    def test_summary_deduplicates_rows_and_excludes_missing_or_invalid_scores(self):
        rows = [
            {"image_path": "a.jpg", "pred_score": "5.0", "label_score": "1.0"},
            {"image_path": "a.jpg", "pred_score": "1.0", "label_score": "1.0"},
            {"image_path": "b.jpg", "pred_score": "2.0", "label_score": "3.0"},
            {"image_path": "c.jpg", "pred_score": "4.0", "label_score": "5.0"},
            {"image_path": "d.jpg", "pred_score": "99", "label_score": "1.0"},
            {"image_path": "e.jpg", "pred_score": "", "label_score": "1.0"},
            {"image_path": "f.jpg", "pred_score": "2.0", "label_score": ""},
        ]
        with TemporaryDirectory() as directory:
            output = str(Path(directory) / "results.csv")
            infer_iqa.write_rows(output, rows, infer_iqa.RESULT_COLUMNS)
            args = types.SimpleNamespace(input_jsonl="val.jsonl", model_name="test-model", lora_ckpt_path="adapter", output_csv=output)
            summary = json.loads(Path(infer_iqa.save_metric_summary(args, 7)).read_text(encoding="utf-8"))
        self.assertEqual(summary["total_samples"], 7)
        self.assertEqual(summary["output_rows"], 6)
        self.assertEqual(summary["valid_pairs"], 3)
        self.assertEqual(summary["excluded_rows"], 3)
        self.assertEqual(summary["missing_samples"], 1)
        self.assertAlmostEqual(summary["MAE"], 2 / 3)
        self.assertAlmostEqual(summary["RMSE"], math.sqrt(2 / 3))


class InferenceWorkflowTests(unittest.TestCase):
    def test_infer_retries_failed_samples_and_resumes_the_saved_csv(self):
        transformers = types.ModuleType("transformers")
        model = MagicMock()
        model.eval.return_value = model
        transformers.AutoModelForImageTextToText = MagicMock()
        transformers.AutoModelForImageTextToText.from_pretrained.return_value = model
        transformers.AutoProcessor = MagicMock()

        with TemporaryDirectory() as directory:
            directory = Path(directory)
            adapter = directory / "adapter"
            adapter.mkdir()
            examples = []
            for index, label in enumerate([3.0, 4.0]):
                image = directory / f"image-{index}.png"
                infer_iqa.Image.new("RGB", (8, 8)).save(image)
                examples.append(
                    {
                        "problem": "<image>Assess image quality.",
                        "answer": f"<answer>{label:.2f}</answer>",
                        "images": [image.name],
                    }
                )
            dataset = directory / "test.jsonl"
            dataset.write_text("\n".join(json.dumps(row) for row in examples), encoding="utf8")
            retry = "The image has clear visual details. <answer>4.10</answer>"
            with (
                patch.dict("sys.modules", {"transformers": transformers}),
                patch.dict(infer_iqa.os.environ, {"INFER_OUTPUT_DIR": str(directory), "INFER_BATCH_SIZE": "2", "KONIQ_PARENT": str(directory)}),
                patch.object(infer_iqa.torch.cuda, "is_available", return_value=False),
                patch.object(infer_iqa, "load_lora_adapter", return_value=model),
                patch.object(infer_iqa, "scaled_lora", return_value=nullcontext()),
                patch.object(
                    infer_iqa,
                    "generate_responses",
                    side_effect=[
                        ["The image quality is moderate. <answer>3.20</answer>", "invalid response"],
                        [retry],
                    ],
                ) as generate,
            ):
                output = infer_iqa.infer(str(dataset), "test-model", str(adapter))
                rows = infer_iqa.iter_output_rows(output)
                infer_iqa.infer(str(dataset), "test-model", str(adapter))
                resumed = infer_iqa.iter_output_rows(output)
                metrics = json.loads(Path(output).with_suffix(".metrics.json").read_text(encoding="utf-8"))

            self.assertEqual([row["parse_status"] for row in rows], ["initial_ok", "retry_ok"])
            self.assertEqual([float(row["pred_score"]) for row in rows], [3.2, 4.1])
            self.assertEqual(rows[1]["final_response"], retry)
            self.assertEqual(generate.call_count, 2)
            self.assertEqual(len(resumed), 2)
            self.assertEqual(metrics["input_jsonl"], str(dataset.resolve()))
            self.assertEqual(metrics["valid_pairs"], 2)
            self.assertAlmostEqual(metrics["PLCC"], 1.0)
            self.assertAlmostEqual(metrics["SRCC"], 1.0)
            self.assertAlmostEqual(metrics["MAE"], 0.15)
            self.assertAlmostEqual(metrics["RMSE"], math.sqrt(0.025))


if __name__ == "__main__":
    unittest.main()
