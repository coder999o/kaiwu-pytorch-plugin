"""Digit training diagnostics must leave the negative-phase stream untouched."""

import importlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch


class CountingSampler:  # pylint: disable=too-few-public-methods
    """Make each solve identifiable in both the plot and the next SGD update."""

    def __init__(self):
        self.matrices = []

    def solve(self, matrix):
        """Encode the call number as a visible column with a positive gauge."""
        column = len(self.matrices)
        self.matrices.append(matrix.copy())
        # A solver may return fewer than 20 states on a later batch.
        count = 3 if column == 20 else 24
        spins = -np.ones((count, len(matrix)), dtype=int)
        spins[:, column] = 1
        spins[:, 64:] = 1
        return spins


def _train(module, plot, monkeypatch):
    sampler = CountingSampler()
    monkeypatch.setattr(module, "SimulatedAnnealingOptimizer", lambda **kw: sampler)
    inputs = np.zeros((44, 64), dtype=np.float32)
    options = {"batch_size": 2, "verbose": True, "plot_img": plot}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1)
        if module.__name__ == "rbm_digits":
            runner = module.RBMRunner(n_components=2, n_iter=1, **options)
            runner.fit(inputs)
            model = runner.rbm
            features = runner.transform(inputs)
        else:
            trainer = module.DBNTrainer(n_epochs_rbm=1, shuffle=False, **options)
            model = module.UnsupervisedDBN([2]).create_rbm_layer(64)
            features = trainer.train(model, inputs).transform(inputs)
    return sampler.matrices, model.state_dict(), features


@pytest.mark.parametrize(
    "folder, name", [("rbm_digits", "rbm_digits"), ("dbn_digits", "dbn_trainer")]
)
def test_plotting_preserves_training_stream(folder, name, monkeypatch):
    """Compare both sides of the second plot boundary with a no-plot run."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "example" / folder))
    module = importlib.import_module(name)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    images = []
    monkeypatch.setattr(plt, "imshow", lambda image, **kw: images.append(image.copy()))
    monkeypatch.setattr(plt, "show", lambda: plt.close(plt.gcf()))

    with plt.rc_context():
        baseline, expected_state, expected_features = _train(module, False, monkeypatch)
        assert not images
        matrices, state, features = _train(module, True, monkeypatch)

    assert len(matrices) == len(baseline) == 22
    np.testing.assert_array_equal(matrices, baseline)
    torch.testing.assert_close(state, expected_state, rtol=0, atol=0)
    np.testing.assert_array_equal(features, expected_features)
    assert len(images) == 2
    for image, (column, count) in zip(images, ((0, 20), (20, 3))):
        digit = np.zeros(64)
        digit[column] = 1
        np.testing.assert_array_equal(image, np.tile(digit.reshape(8, 8), (1, count)))
