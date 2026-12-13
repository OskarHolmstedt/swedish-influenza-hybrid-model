import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from flu_hybrid.model import Ensemble, HybridForecaster, ModelConfig, TrainingConfig

N_CAL = 14


def state(x0, r, capacity):
    return {
        "x0": torch.tensor([x0], dtype=torch.float32),
        "r": torch.tensor([r], dtype=torch.float32),
        "capacity": torch.tensor([capacity], dtype=torch.float32),
    }


class RenewalTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.cal = torch.zeros(1, 29, N_CAL)

    def test_growth_rate_is_a_steady_state_without_depletion_or_calendar(self):
        model = HybridForecaster(ModelConfig(components=1, calendar="none"))
        x0, r = 10.0, 0.05
        weekly, _ = model.renewal(state([x0], [r], [1e12]), self.cal)
        expected = [sum(x0 * math.exp(r * d) for d in range(7 * w + 1, 7 * w + 8)) for w in range(4)]
        np.testing.assert_allclose(weekly[0].detach().numpy(), expected, rtol=1e-4)

    def test_depletion_lowers_the_forecast(self):
        model = HybridForecaster(ModelConfig(components=1, calendar="none"))
        free, _ = model.renewal(state([50.0], [0.1], [1e12]), self.cal)
        limited, _ = model.renewal(state([50.0], [0.1], [2000.0]), self.cal)
        self.assertTrue(torch.all(limited < free))

    def test_empty_second_component_adds_nothing(self):
        model = HybridForecaster(ModelConfig(components=2, calendar="none"))
        one, _ = model.renewal(state([20.0], [0.03], [5000.0]), self.cal)
        two, _ = model.renewal(state([20.0, 0.0], [0.03, 0.1], [5000.0, 100.0]), self.cal)
        torch.testing.assert_close(one, two)

    def test_forecasts_are_finite_and_non_negative(self):
        for components in (1, 2):
            model = HybridForecaster(ModelConfig(components=components))
            batch = {
                "seq": torch.randn(8, 12, 6),
                "static": torch.randn(8, 10),
                "cal": torch.rand(8, 29, N_CAL),
                "last": torch.rand(8) * 3000,
                "loc": torch.zeros(8, dtype=torch.long),
            }
            mu, recon = model(batch)
            self.assertTrue(torch.isfinite(mu).all() and (mu >= 0).all())
            self.assertEqual(tuple(recon.shape), (8, 2))


class EnsembleTest(unittest.TestCase):
    def test_save_and_load_give_the_same_predictions(self):
        torch.manual_seed(1)
        config = ModelConfig(components=2)
        ensemble = Ensemble(config, models=[HybridForecaster(config).eval() for _ in range(2)],
                            training=TrainingConfig(seeds=2))
        batch = {
            "seq": torch.randn(3, 12, 6), "static": torch.randn(3, 10),
            "cal": torch.rand(3, 29, N_CAL), "last": torch.rand(3) * 100,
            "loc": torch.arange(3),
        }
        with tempfile.TemporaryDirectory() as tmp:
            ensemble.save(Path(tmp))
            loaded = Ensemble.load(Path(tmp))
        self.assertEqual(loaded.model_config, config)
        np.testing.assert_array_equal(ensemble.predict(batch), loaded.predict(batch))


if __name__ == "__main__":
    unittest.main()
