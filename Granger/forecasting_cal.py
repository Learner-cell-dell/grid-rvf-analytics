from pathlib import Path
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from xgboost import XGBRegressor

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR / "src"))
from metrics import (
    evaluate_forecast,
    make_fourier_terms,
    residual_diagnostics,
    seasonal_naive_drift_forecast,
)

warnings.filterwarnings("ignore")

DATA_DIR = ROOT_DIR / "Data" / "processed"
FIG_DIR = ROOT_DIR / "figures"
RES_DIR = ROOT_DIR / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

FOURIER_SPEC = [(24, 3), (168, 2), (8760, 3)]


def build_xgb_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create strictly causal lag, rolling, and calendar features for XGBoost."""
    feat = pd.DataFrame(index=df.index)
    y = df["Demand_MW"]

    for lag in [1, 2, 3, 24, 25, 48, 72, 168, 336]:
        feat[f"lag_{lag}"] = y.shift(lag)

    feat["roll24_mean"] = y.shift(1).rolling(24).mean()
    feat["roll24_std"] = y.shift(1).rolling(24).std()
    feat["roll168_mean"] = y.shift(1).rolling(168).mean()

    feat["hour_sin"] = np.sin(2 * np.pi * df["Local_Hour"] / 24.0)
    feat["hour_cos"] = np.cos(2 * np.pi * df["Local_Hour"] / 24.0)
    feat["dow_sin"] = np.sin(2 * np.pi * df["DayOfWeek"] / 7.0)
    feat["dow_cos"] = np.cos(2 * np.pi * df["DayOfWeek"] / 7.0)
    feat["month_sin"] = np.sin(2 * np.pi * df["Month"] / 12.0)
    feat["month_cos"] = np.cos(2 * np.pi * df["Month"] / 12.0)
    return feat


def recursive_xgb_forecast(
    model: XGBRegressor,
    history_df: pd.DataFrame,
    future_calendar: pd.DataFrame,
    horizon: int,
) -> np.ndarray:
    """Generate h-step ahead forecasts recursively without future leakage."""
    buf = history_df[["Local_Hour", "DayOfWeek", "Month", "Demand_MW"]].iloc[-400:].copy()
    preds = []
    for step in range(horizon):
        next_row = future_calendar.iloc[[step]][["Local_Hour", "DayOfWeek", "Month"]].copy()
        next_row["Demand_MW"] = np.nan
        buf = pd.concat([buf, next_row], ignore_index=True)
        X_step = build_xgb_features(buf).iloc[[-1]]
        y_hat = float(model.predict(X_step)[0])
        buf.iloc[-1, buf.columns.get_loc("Demand_MW")] = y_hat
        preds.append(y_hat)
    return np.asarray(preds, dtype=float)


def run_california_benchmark(cal: pd.DataFrame) -> None:
    cal = cal.reset_index(drop=True)
    X_fourier_all = make_fourier_terms(len(cal), FOURIER_SPEC, start_idx=0)

    # Train XGBoost strictly on 2021-2025 (before 2026 out-of-sample test year)
    train_mask = cal["Year"] <= 2025
    X_all = build_xgb_features(cal)
    valid_train = train_mask & X_all.notnull().all(axis=1)

    xgb_model = XGBRegressor(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )
    xgb_model.fit(X_all.loc[valid_train], cal.loc[valid_train, "Demand_MW"])

    test_start = int(cal.index[cal["Year"] == 2026].min())
    max_origin = len(cal) - 168 - 1
    origins = np.linspace(test_start, max_origin, 20, dtype=int)

    model_names = [
        "Seasonal_Naive_24h",
        "Seasonal_Naive_Drift_24h",
        "Seasonal_Naive_168h",
        "Holt_Winters_24h",
        "Fourier_ARIMA",
        "XGBoost_Causal",
        "EIA_Operator_Forecast",
    ]

    summary_rows = []
    sample_plot_data = None
    last_arima_resid = None

    for horizon in [24, 168]:
        print(f"Evaluating horizon = {horizon}h across {len(origins)} rolling origins...")
        preds_store = {m: [] for m in model_names}
        actuals_store = []

        for idx_num, origin in enumerate(origins):
            y_hist = cal["Demand_MW"].iloc[:origin].to_numpy(dtype=float)
            y_true = cal["Demand_MW"].iloc[origin : origin + horizon].to_numpy(dtype=float)
            eia_pred = cal["Forecast_EIA_MW"].iloc[origin : origin + horizon].to_numpy(dtype=float)
            actuals_store.append(y_true)
            preds_store["EIA_Operator_Forecast"].append(eia_pred)

            # 1. Seasonal Naive (s=24)
            s24_pred = np.tile(y_hist[-24:], int(np.ceil(horizon / 24)))[:horizon]
            preds_store["Seasonal_Naive_24h"].append(s24_pred)

            # 1b. Seasonal Naive with Drift (s=24, trailing 168h drift window)
            s24_drift_pred = seasonal_naive_drift_forecast(
                y_hist, horizon=horizon, season_length=24, drift_window=168
            )
            preds_store["Seasonal_Naive_Drift_24h"].append(s24_drift_pred)

            # 2. Seasonal Naive (s=168)
            s168_pred = np.tile(y_hist[-168:], int(np.ceil(horizon / 168)))[:horizon]
            preds_store["Seasonal_Naive_168h"].append(s168_pred)

            # 3. Holt-Winters (s=24, trailing 60 days = 1,440 hours)
            hw_fit = ExponentialSmoothing(
                y_hist[-1440:], trend="add", seasonal="add", seasonal_periods=24
            ).fit(optimized=True)
            hw_pred = np.asarray(hw_fit.forecast(horizon), dtype=float)
            preds_store["Holt_Winters_24h"].append(hw_pred)

            # 4. Fourier-ARIMA (trailing 90 days = 2,160 hours + multi-seasonal harmonics)
            win = 2160
            y_win = y_hist[-win:]
            X_win = X_fourier_all.iloc[origin - win : origin].to_numpy(dtype=float)
            X_fut = X_fourier_all.iloc[origin : origin + horizon].to_numpy(dtype=float)
            arima_fit = ARIMA(
                y_win, exog=X_win, order=(2, 1, 1),
                enforce_stationarity=False, enforce_invertibility=False
            ).fit()
            arima_pred = np.asarray(arima_fit.forecast(steps=horizon, exog=X_fut), dtype=float)
            preds_store["Fourier_ARIMA"].append(arima_pred)
            if horizon == 24 and idx_num == len(origins) - 1:
                last_arima_resid = np.asarray(arima_fit.resid, dtype=float)

            # 5. Causal XGBoost
            xgb_pred = recursive_xgb_forecast(
                xgb_model,
                cal.iloc[:origin],
                cal.iloc[origin : origin + horizon],
                horizon=horizon,
            )
            preds_store["XGBoost_Causal"].append(xgb_pred)

            if horizon == 168 and idx_num == 10:
                sample_plot_data = {
                    "time": cal["Local_time"].iloc[origin : origin + horizon],
                    "Actual": y_true,
                    "Holt_Winters_24h": hw_pred,
                    "Fourier_ARIMA": arima_pred,
                    "XGBoost_Causal": xgb_pred,
                    "EIA_Operator": eia_pred,
                }

        y_all_true = np.concatenate(actuals_store)
        for m_name in model_names:
            y_all_pred = np.concatenate(preds_store[m_name])
            metrics = evaluate_forecast(y_all_true, y_all_pred, model_name=m_name)
            metrics["Horizon"] = f"{horizon}h"
            summary_rows.append(metrics)

    res_df = pd.DataFrame(summary_rows)[
        ["Horizon", "Model", "MAE_MW", "RMSE_MW", "MAPE_pct", "sMAPE_pct", "NRMSE_pct"]
    ]
    res_df.to_csv(RES_DIR / "cal_forecast_benchmark.csv", index=False)

    print("\n=== CALIFORNIA (CAL 2026 TEST) ROLLING-ORIGIN FORECAST BENCHMARK ===")
    print(res_df.to_string(index=False))

    if last_arima_resid is not None:
        lb_df = residual_diagnostics(last_arima_resid[24:], lags=[24, 48, 168])
        lb_df.to_csv(RES_DIR / "cal_ljung_box.csv")
        print("\n=== LJUNG-BOX RESIDUAL DIAGNOSTICS (FOURIER-ARIMA) ===")
        print(lb_df.to_string())

    if sample_plot_data is not None:
        fig, ax = plt.subplots(figsize=(14, 5.5))
        t = sample_plot_data["time"]
        ax.plot(t, sample_plot_data["Actual"], label="Actual Demand (MW)", color="#111827", lw=2.5)
        ax.plot(t, sample_plot_data["EIA_Operator"], label="EIA Operator Forecast", color="#6b7280", ls=":", lw=2.0)
        ax.plot(t, sample_plot_data["Fourier_ARIMA"], label="Fourier-ARIMA (2,1,1)", color="#2563eb", lw=2.0)
        ax.plot(t, sample_plot_data["XGBoost_Causal"], label="XGBoost (Causal Lags)", color="#059669", lw=2.0)
        ax.plot(t, sample_plot_data["Holt_Winters_24h"], label="Holt-Winters (s=24)", color="#d97706", ls="--", lw=1.6)
        ax.set_title("California (CAL 2026): 168-Hour Week-Ahead Out-of-Sample Forecast Comparison", fontweight="bold")
        ax.set_ylabel("Grid Demand (MW)")
        ax.set_xlabel("Local Timestamp")
        ax.legend(loc="upper right")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "fig6_cal_forecast_comparison.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    cal_df = pd.read_parquet(DATA_DIR / "cal_hourly_2021_2026.parquet")
    print("Running California 2026 rolling-origin benchmark across 20 test origins...")
    run_california_benchmark(cal_df)
    print("\nSaved results/cal_forecast_benchmark.csv and figures/fig6_cal_forecast_comparison.png")
