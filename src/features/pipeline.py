import pandas as pd

from features.returns import compute_returns
from features.volatility import compute_volatility
from features.volume import VolumeZScore


class FeaturePipeline:
    def __init__(self, config):
        """
        config example:
        {
            "returns": [1, 5, 20],
            "volatility_window": 20,
            "volume_zscore": 20
        }
        """
        self.config = config
        self.volume_scaler = None

    def fit(self, df):
        """
        Fit components that require training-only statistics.
        """
        self.volume_scaler = VolumeZScore(
            window=self.config["volume_zscore"]
        )
        self.volume_scaler.fit(df["volume"])

    def transform(self, df):
        """
        Apply fitted components to data.
        """
        features = []

        features.append(
            compute_returns(df, self.config["returns"])
        )

        features.append(
            compute_volatility(df, self.config["volatility_window"])
        )

        vol_z = self.volume_scaler.transform(df["volume"])
        features.append(
            vol_z.to_frame(name="volume_z")
        )

        X = pd.concat(features, axis=1)
        return X

    def fit_transform(self, df):
        self.fit(df)
        return self.transform(df)
