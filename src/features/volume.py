import pandas as pd
import numpy as np


class VolumeZScore:
    def __init__(self, window):
        self.window = window
        self.mean_ = None
        self.std_ = None

    def fit(self, volume_series):
        """
        Fit rolling statistics on TRAIN data only.
        We take the LAST valid rolling mean/std as the scaling state.
        """
        rolling = volume_series.rolling(self.window)
        mean_series = rolling.mean()
        std_series = rolling.std()

        self.mean_ = mean_series.iloc[-1]
        self.std_ = std_series.iloc[-1]

        # Safety
        if np.isnan(self.mean_) or np.isnan(self.std_):
            raise ValueError("VolumeZScore fit failed: insufficient history")

    def transform(self, volume_series):
        """
        Apply TRAIN-fitted normalization to any data (train or test).
        """
        z = (volume_series - self.mean_) / self.std_
        return z

    def fit_transform(self, volume_series):
        self.fit(volume_series)
        return self.transform(volume_series)

