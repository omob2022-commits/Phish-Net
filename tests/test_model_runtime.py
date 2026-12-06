import unittest
from pathlib import Path

from src.model_runtime import load_results, load_model, predict_url


ROOT = Path(__file__).resolve().parents[1]


class ModelRuntimeTests(unittest.TestCase):
    def test_results_match_shared_schema(self):
        results = load_results(ROOT)
        self.assertEqual(results["selected_model"], "XGBoost")
        self.assertEqual(len(results["models"]), 5)

    def test_trusted_model_allowlist(self):
        pipeline = load_model(ROOT, "XGBoost")
        self.assertEqual(pipeline.__class__.__name__, "Pipeline")
        with self.assertRaises(ValueError):
            load_model(ROOT, "untrusted.pkl")

    def test_url_prediction(self):
        predicted, probabilities = predict_url(
            ROOT,
            "XGBoost",
            "https://example.test/login?id=42",
        )
        self.assertIn(predicted, {
            "benign",
            "defacement",
            "phishing",
            "malware",
        })
        self.assertEqual(set(probabilities), {
            "benign",
            "defacement",
            "phishing",
            "malware",
        })
        self.assertAlmostEqual(sum(probabilities.values()), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
