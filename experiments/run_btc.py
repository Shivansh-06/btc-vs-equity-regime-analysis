import pandas as pd
from sklearn.metrics import accuracy_score

from experiments.load_config import load_config
from validation.walk_forward import WalkForwardSplitter
from features.pipeline import FeaturePipeline
from labels.direction import next_direction_label
from models.supervised.logistic import LogisticModel
import os
from models.supervised.single_feature import SingleFeatureLogistic
from models.model_factory import build_model



coef_log = []


def main():
    config = load_config()

    # ---- Load BTC base dataset ----
    btc = pd.read_csv(
        config["data"]["btc"]["path"],
        index_col="timestamp",
        parse_dates=True
    )

    # ---- Initialize splitter ----
    val_cfg = config["validation"]
    splitter = WalkForwardSplitter(
        train_window=val_cfg["train_window"],
        test_window=val_cfg["test_window"],
        purge_gap=val_cfg["purge_gap"]
    )

    splits = splitter.split(btc.index)
    print(f"Total splits: {len(splits)}")

    # ---- Run a small number of splits for now ----
    for split_id, (train_idx, test_idx) in enumerate(splits[:500]):
        print(f"\nSplit {split_id}")

        # ---- Slice data ----
        train_df = btc.iloc[train_idx]
        test_df = btc.iloc[test_idx]

        # ---- Feature pipeline (fit on train only) ----
        pipe = FeaturePipeline(config["features"])
        X_train = pipe.fit_transform(train_df)
        X_test = pipe.transform(test_df)

        # ---- Safety checks ----
        assert len(X_test) == len(test_df)
        assert X_train.index.max() < X_test.index.min()
        assert X_train.columns.equals(X_test.columns)

        # ---- Labels (per split) ----
        y_train = next_direction_label(train_df, horizon=1)
        y_test = next_direction_label(test_df, horizon=1)

        # ---- Drop NaNs INSIDE split ----
        train_mask = X_train.notna().all(axis=1) & y_train.notna()
        test_mask = X_test.notna().all(axis=1) & y_test.notna()

        X_train, y_train = X_train[train_mask], y_train[train_mask]
        X_test, y_test = X_test[test_mask], y_test[test_mask]

        print("Train shapes:", X_train.shape, y_train.shape)
        print("Test shapes :", X_test.shape, y_test.shape)

        # ---- Model ----
        model = build_model(config)

        model.fit(X_train, y_train)

        coefs = model.coefficients()

        coef_log.append({
            "split": split_id,
            "timestamp": test_df.index.min(),
            **dict(zip(X_train.columns, coefs))
        })


        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        print(f"Accuracy: {acc:.3f}")
        print("✓ split OK")

    coef_df = pd.DataFrame(coef_log)
    coef_df = coef_df.set_index("timestamp")

    print("\nCoefficient log head:")
    print(coef_df.head())
    
    os.makedirs("outputs", exist_ok=True)
    coef_df.to_csv("outputs/btc_logistic_coefficients.csv")


    print("\nBTC dry run completed successfully.")


if __name__ == "__main__":
    main()
