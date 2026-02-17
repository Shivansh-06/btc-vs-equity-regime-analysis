import os
import pandas as pd
import matplotlib.pyplot as plt
from regimes.volatility import volatility_regime

MARKET = "spy"   # change to "btc" when needed


def main():
    # ---- Load coefficient log ----
    coef_df = pd.read_csv(
        f"outputs/{MARKET}_logistic_coefficients.csv",
        index_col="timestamp",
        parse_dates=True
    )


    print("Loaded coefficient log:", coef_df.shape)

    # ---- Create output directory for plots ----
    os.makedirs("outputs/plots", exist_ok=True)

    # ---- Plot return coefficients ----
    coef_df[["ret_1", "ret_5", "ret_20"]].plot(
        figsize=(12, 4),
        alpha=0.8
    )

    
    plt.title(f"{MARKET}: Logistic Coefficient Drift (Returns)")

    plt.ylabel("Coefficient value")
    plt.xlabel("Time")
    plt.tight_layout()
    plt.savefig("outputs/plots/btc_return_coef_drift.png")
    plt.show()

    # ---- Plot volatility & volume ----
    coef_df[["vol_20", "volume_z"]].plot(
        figsize=(12, 4),
        alpha=0.8
    )

    plt.title("BTC: Logistic Coefficient Drift (Volatility & Volume)")
    plt.ylabel("Coefficient value")
    plt.xlabel("Time")
    plt.tight_layout()
    plt.savefig("outputs/plots/btc_vol_volume_coef_drift.png")
    plt.show()


if __name__ == "__main__":
    main()
