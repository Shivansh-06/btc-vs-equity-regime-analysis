import pandas as pd
from pathlib import Path

from experiments.load_config import load_config
from validation.walk_forward import WalkForwardSplitter
from features.pipeline import FeaturePipeline
from labels.direction import next_direction_label
from models.supervised.single_feature import SingleFeatureLogistic


def main():
    config = load_config()

    # ---- Load SPY dataset ----
    spy = pd.read_csv(
        config["data"]["spy"]["path"],
        index_col="timestamp",
        parse_dates=True
    )

    # ---- Validation setup ----
    val_cfg = config["validation"]
    splitter = WalkForwardSplitter(
        train_window=val_cfg["train_window"],
        test_window=val_cfg["test_window"],
        purge_gap=val_cfg["purge_gap"]
    )

    splits = splitter.split(spy.index)
    print(f"Total splits: {len(splits)}")

    coef_log = []

    # ---- Walk-forward loop ----
    for split_id, (train_idx, test_idx) in enumerate(splits[:500]):
        train_df = spy.iloc[train_idx]
        test_df = spy.iloc[test_idx]

        pipe = FeaturePipeline(config["features"])
        X_train = pipe.fit_transform(train_df)
        X_test = pipe.transform(test_df)

        y_train = next_direction_label(train_df, horizon=1)
        y_test = next_direction_label(test_df, horizon=1)

        mask_train = X_train.notna().all(axis=1) & y_train.notna()
        mask_test = X_test.notna().all(axis=1) & y_test.notna()

        X_train, y_train = X_train[mask_train], y_train[mask_train]
        X_test, y_test = X_test[mask_test], y_test[mask_test]

        # ---- Model (THIS is where your snippet fits) ----
        model = SingleFeatureLogistic("volume_z")
        model.fit(X_train, y_train)

        # ---- Log coefficients ----
        coef_log.append({
            "timestamp": X_test.index[0],
            "split": split_id,
            "volume_z": model.coef_()
        })


        print(f"✓ Split {split_id} done")

    # ---- Save outputs ----
    coef_df = pd.DataFrame(coef_log).set_index("timestamp")

    Path("outputs").mkdir(exist_ok=True)
    coef_df.to_csv("outputs/spy_volume_coefficients.csv")

    print("✅ Saved outputs/spy_volume_coefficients.csv")


if __name__ == "__main__":
    main()
