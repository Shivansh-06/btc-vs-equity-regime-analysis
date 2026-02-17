import pandas as pd


def next_direction_label(df, horizon=1):
    """
    Binary direction label:
    1 if future return over horizon > 0, else 0.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'close'
    horizon : int

    Returns
    -------
    pd.Series
    """
    future_close = df["close"].shift(-horizon)
    y = (future_close > df["close"]).astype(int)

    return y
