import pandas as pd

def compute_returns(df, windows):
    """
    Compute simple percentage returns.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'close'
    windows : list[int]

    Returns
    -------
    pd.DataFrame
    """
    features = pd.DataFrame(index=df.index)

    for w in windows:
        features[f"ret_{w}"] = df["close"].pct_change(w)

    return features
