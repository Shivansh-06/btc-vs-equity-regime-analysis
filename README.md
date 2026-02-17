📊 Assessing the Stability and Regime Dependence of ML-Based Market Signals
Across Crypto and Equity Markets
Overview

This project investigates how stable machine-learning market signals are over time, and whether their behavior depends on market regimes, rather than attempting to predict prices or generate profit.

Using a controlled walk-forward evaluation framework, we compare crypto (BTC) and equities (SPY) under identical modeling assumptions, focusing on coefficient stability, regime dependence, and cross-market differences.

Key idea:
If a model’s learned relationships change frequently, the signal itself may be unstable — even if short-term accuracy appears high.


Core Research Questions

Are ML-based market signals stable over time?

Does regime (e.g., volatility) explain signal instability?

Is instability intrinsic to the signal or induced by model complexity?

Do crypto and equity markets exhibit fundamentally different stability behavior?


Datasets
Bitcoin (BTC)

Minute-level OHLCV data

Cleaned once and frozen

Used to study high-frequency, microstructure-driven markets

S&P 500 ETF (SPY)

Daily OHLCV data

Long historical coverage

Used as a proxy for a mature, liquid equity market

Both datasets share a strict schema to ensure fair comparison.



Feature Set (Frozen)

All experiments use the same features:

Feature	Description
ret_1	1-period return
ret_5	5-period return
ret_20	20-period return
vol_20	Rolling 20-period volatility
volume_z	Rolling z-score of volume

No feature engineering is performed after freezing.


Models

Each experiment uses one frozen model.

Main Model

Multivariate Logistic Regression

Chosen for interpretability, not performance

Baseline

Single-feature Logistic Regression (volume only)

Used to test whether instability is intrinsic to the signal or caused by feature interactions

Baselines are not treated as competitors — they are controls.


Validation Strategy

Walk-forward validation

Fixed training window

Fixed test window

Purge gap to prevent leakage

No online retraining

One model per experiment

Each split represents an independent historical experiment.

Experiments

Each experiment is run independently for clarity and reproducibility.

experiments/
├── run_btc_logistic.py
├── run_btc_volume_only.py
├── run_spy_logistic.py
└── run_spy_volume_only.py


Each script produces a time-indexed coefficient log:

outputs/
├── btc_logistic_coefficients.csv
├── btc_volume_only_coefficients.csv
├── spy_logistic_coefficients.csv
└── spy_volume_only_coefficients.csv

Key Findings
1. Signal instability is significantly higher in crypto

BTC coefficients exhibit frequent sign reversals

High-frequency drift persists even within the same regime

2. Volume-based signals are intrinsically unstable in BTC

Instability remains in single-feature (volume-only) models

Indicates signal-level instability, not model interaction artifacts

3. Equity signals drift more slowly and align with macro regimes

SPY coefficients change gradually

Instability clusters around known macroeconomic events

4. Regimes explain behavior differently across markets

Regime dependence is present in both markets

BTC shows noisier, higher-frequency regime transitions

SPY exhibits cleaner regime alignment


Reproducibility

All datasets are frozen

All experiments are deterministic

Evaluation scripts are parameterized

No hidden state or adaptive logic

Next Directions

Additional regime definitions (trend vs range)

Cross-market instability metrics

Formal statistical tests of coefficient drift

Extension to other asset classes




## Quick Start

1. Create a virtual environment
   python -m venv .venv

2. Activate environment
   source .venv/bin/activate  (Mac/Linux)
   .venv\Scripts\activate     (Windows)

3. Install dependencies
   pip install -r requirements.txt

4. Place required CSV files inside /data

5. Run experiments
   python experiments/run_btc_logistic.py
