import pandas as pd


def compute_volatility(df, window):
    """
    Rolling volatility of 1-period returns.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'close'
    window : int

    Returns
    -------
    pd.DataFrame
    """
    returns = df["close"].pct_change()
    vol = returns.rolling(window=window).std()

    return vol.to_frame(name=f"vol_{window}")
