from validation.walk_forward import WalkForwardSplitter
import numpy as np


def test_no_leakage():
    timestamps = np.arange(100)

    splitter = WalkForwardSplitter(
        train_window=50,
        test_window=10,
        purge_gap=5
    )

    splits = splitter.split(timestamps)

    for train_idx, test_idx in splits:
        assert train_idx.max() < test_idx.min()

