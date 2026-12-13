import importlib.util
import unittest
from pathlib import Path
from unittest.mock import mock_open, patch


spec = importlib.util.spec_from_file_location(
    "koniq_reward", Path(__file__).resolve().parents[1] / "examples/koniq_reward.py"
)
reward = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reward)


class KonIQRewardTests(unittest.TestCase):
    def test_correct_predictions_receive_accuracy_reward_across_the_full_score_range(self):
        inputs = [
            {
                "response": f"The image has visible noise, blur, and loss of visual detail. <answer>{score:.2f}</answer>",
                "ground_truth": f"<answer>{score:.2f}</answer>",
                "response_length": 30,
            }
            for score in (0.0, 0.03, 0.99, 1.0, 3.0, 5.0)
        ]
        with patch("builtins.open", mock_open()):
            results = reward.compute_score(inputs)
        for result in results:
            self.assertAlmostEqual(result["accuracy"], 1.7)

    def test_out_of_range_predictions_receive_no_accuracy_reward(self):
        inputs = [
            {
                "response": f"The image has visible noise, blur, and loss of visual detail. <answer>{score}</answer>",
                "ground_truth": "<answer>0.00</answer>",
            }
            for score in (-0.01, 5.01)
        ]
        with patch("builtins.open", mock_open()):
            results = reward.compute_score(inputs)
        self.assertEqual([result["accuracy"] for result in results], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
