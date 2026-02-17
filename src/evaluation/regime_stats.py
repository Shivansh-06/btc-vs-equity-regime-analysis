import pandas as pd
from regimes.volatility import volatility_regime

MARKET = "spy"   # change to "spy" when needed

def main():
    # ---- Load coefficient log ----
    coef_df = pd.read_csv(
        f"outputs/{MARKET}_logistic_coefficients.csv",
        index_col="timestamp",
        parse_dates=True
    )

    price_df = pd.read_csv(
        f"data/processed/{MARKET}_base.csv",
        index_col="timestamp",
        parse_dates=True
    )


    # ---- Compute volatility regime ----
    regime = volatility_regime(price_df["close"], window=20)

    # ---- Align regimes ----
    coef_df["regime"] = regime.reindex(coef_df.index)

    # Drop rows where regime is undefined
    coef_df = coef_df.dropna(subset=["regime"])

    print("\nTotal observations:", len(coef_df))

    # ---- Split by regime ----
    low_vol = coef_df[coef_df["regime"] == 0]
    high_vol = coef_df[coef_df["regime"] == 1]

    # ---- Stats to compute ----
    features = ["vol_20", "volume_z"]

    print("\n=== Coefficient statistics by regime ===")

    for feature in features:
        print(f"\nFeature: {feature}")

        for name, df in [("Low Vol", low_vol), ("High Vol", high_vol)]:
            mean = df[feature].mean()
            std = df[feature].std()
            sign_flips = (df[feature].diff().abs() > 0).sum()

            print(
                f"{name:>8} | "
                f"mean: {mean:+.5f} | "
                f"std: {std:.5f} | "
                f"sign changes: {sign_flips}"
            )


if __name__ == "__main__":
    main()
