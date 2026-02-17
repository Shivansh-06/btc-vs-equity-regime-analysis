import pandas as pd


def volatility_regime(
    price_series: pd.Series,
    window: int = 20
) -> pd.Series:
    """
    Volatility-based regime:
    0 = low volatility
    1 = high volatility
    """

    returns = price_series.pct_change()
    rolling_vol = returns.rolling(window).std()

    threshold = rolling_vol.median()

    regime = (rolling_vol > threshold).astype(int)
    return regime
