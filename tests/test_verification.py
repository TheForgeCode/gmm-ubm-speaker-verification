import math
import unittest

import numpy as np
import torch

from evaluation import add_noise, metrics, paired_intervals, rates
from model import PhaseFeatureExtractor, PyTorchGMM


class EvaluationTests(unittest.TestCase):
    def test_separation_and_ties(self):
        for scores, expected_eer, expected_auc in [
            ([2, 1], 0, 1), ([1, 2], 1, 0), ([1, 1], .5, .5),
            ([2, 2, 1, 1], .5, .5),
        ]:
            with self.subTest(scores=scores):
                result = metrics(scores, [1, 0] * (len(scores) // 2))
                self.assertAlmostEqual(result["eer"], expected_eer)
                self.assertAlmostEqual(result["auc"], expected_auc)

    def test_operating_rates(self):
        self.assertEqual(rates([1, 0, 0, -1], [1, 1, 0, 0], 0), (.5, 0))

    def test_invalid_metrics(self):
        for scores, labels in [([np.nan, 0], [1, 0]), ([np.inf, 0], [1, 0]),
                               ([1], [1]), ([1], [0]), ([1, 0], [3, 0])]:
            with self.assertRaises(ValueError):
                metrics(scores, labels)

    def test_paired_identical_scores(self):
        scores = [2, -1, 3, 0]
        kwargs = dict(labels=[1, 0, 1, 0], claims=["a", "b", "b", "a"],
                      files=["x", "x", "y", "y"], draws=100, seed=42)
        result = paired_intervals({"clean": scores, "same": scores}, **kwargs)
        self.assertEqual(result["same"]["delta_vs_clean_ci"], [0, 0])
        self.assertLessEqual(result["same"]["valid_draws"], 100)
        self.assertEqual(result, paired_intervals({"clean": scores, "same": scores}, **kwargs))

    def test_noise(self):
        signal = np.sin(np.arange(2000) / 7).astype("float32")
        noisy, snr = add_noise(signal, 10, 42)
        self.assertAlmostEqual(snr, 10, places=5)
        np.testing.assert_array_equal(noisy, add_noise(signal, 10, 42)[0])
        with self.assertRaises(ValueError):
            add_noise(np.zeros(10), 10, 42)


class ModelTests(unittest.TestCase):
    def test_features_short_and_silent(self):
        extractor = PhaseFeatureExtractor(device=torch.device("cpu"))
        for signal in (torch.zeros(12), torch.sin(torch.arange(1600) / 10)):
            features = extractor(signal)
            self.assertEqual(features.shape[1], 144)
            self.assertGreater(features.shape[0], 0)
            self.assertTrue(torch.isfinite(features).all())
            torch.testing.assert_close(features, extractor(signal))

    def test_gaussian_and_map(self):
        model = PyTorchGMM(1, "diag", device=torch.device("cpu"))
        model.weights, model.means, model.covs = torch.ones(1), torch.zeros(1, 1), torch.ones(1, 1)
        model._refresh_cache()
        self.assertAlmostEqual(model.score_samples(torch.zeros(1, 1)).item(), -.5 * math.log(2 * math.pi))
        adapted = model.map_adapt(torch.tensor([[2.], [2.]]), r=2)
        torch.testing.assert_close(adapted.means, torch.ones(1, 1))
        torch.testing.assert_close(model.means, torch.zeros(1, 1))
        torch.testing.assert_close(adapted.weights, model.weights)
        torch.testing.assert_close(adapted.covs, model.covs)

    def test_em_covariances(self):
        x = torch.randn(48, 3, generator=torch.Generator().manual_seed(42))
        for cov in ("spherical", "diag", "tied", "full"):
            model = PyTorchGMM(2, cov, device=torch.device("cpu")).fit(x, n_iter=3)
            torch.testing.assert_close(model.weights.sum(), torch.tensor(1.))
            self.assertTrue((model.weights > 0).all())
            self.assertTrue(torch.isfinite(model.score_samples(x)).all())
            responsibilities = model._log_joint(x).softmax(dim=1)
            torch.testing.assert_close(responsibilities.sum(dim=1), torch.ones(len(x)))


if __name__ == "__main__":
    unittest.main()
