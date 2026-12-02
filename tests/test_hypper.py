import numpy as np

from hypper.data import locate
from hypper.metrics import batch_mean, score


def test_locate():
    dates = [10, 20, 30, 40]
    assert [locate(d, dates) for d in (10, 15, 20, 39)] == [0, 0, 1, 2]
    assert [locate(d, dates) for d in (5, 40, 50)] == [-1, -1, -1]


def test_batch_mean_weights_batches_equally():
    assert batch_mean(np.array([1.0, 1.0, 1.0, 4.0]), 3) == 2.5


def test_score():
    res = score(np.zeros((5, 1, 2), np.float32), np.ones((5, 1, 2), np.float32), 3)
    assert res == {"mse_batch_mean": 1.0, "mae_batch_mean": 1.0, "mse_example_mean": 1.0, "mae_example_mean": 1.0, "n": 5, "n_batches": 2}
