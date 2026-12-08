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

# 1-year dataset: capture daily (s=24) and weekly (s=168) cycles; omit annual (s=8760)
FOURIER_SPEC_PAK = [(24, 3), (168, 2)]


def build_xgb_features_pak(df: pd.DataFrame) -> pd.DataFrame:
    """Identical causal lag, rolling, and cyclical feature pipeline applied to Pakistan ISMO."""
    feat = pd.DataFrame(index=df.index)
    y = df["Demand_MW"]

    for lag in [1, 2, 3, 24, 25, 48, 72, 168, 336]:
        feat[f"lag_{lag}"] = y.shift(lag)

    feat["roll24_mean"] = y.shift(1).rolling(24).mean()
    feat["roll24_std"] = y.shift(1).rolling(24).std()
    feat["roll168_mean"] = y.shift(1).rolling(168).mean()

    feat["hour_sin"] = np.sin(2 * np.pi * df["Hour"] / 24.0)
    feat["hour_cos"] = np.cos(2 * np.pi * df["Hour"] / 24.0)
    feat["dow_sin"] = np.sin(2 * np.pi * df["DayOfWeek"] / 7.0)
    feat["dow_cos"] = np.cos(2 * np.pi * df["DayOfWeek"] / 7.0)
    feat["month_sin"] = np.sin(2 * np.pi * df["Month"] / 12.0)
    feat["month_cos"] = np.cos(2 * np.pi * df["Month"] / 12.0)
    return feat


def recursive_xgb_forecast_pak(
    model: XGBRegressor,
    history_df: pd.DataFrame,
    future_calendar: pd.DataFrame,
    horizon: int,
) -> np.ndarray:
    buf = history_df[["Hour", "DayOfWeek", "Month", "Demand_MW"]].iloc[-400:].copy()
    preds = []
    for step in range(horizon):
        next_row = future_calendar.iloc[[step]][["Hour", "DayOfWeek", "Month"]].copy()
        next_row["Demand_MW"] = np.nan
        buf = pd.concat([buf, next_row], ignore_index=True)
        X_step = build_xgb_features_pak(buf).iloc[[-1]]
        y_hat = float(model.predict(X_step)[0])
        buf.iloc[-1, buf.columns.get_loc("Demand_MW")] = y_hat
        preds.append(y_hat)
    return np.asarray(preds, dtype=float)


def run_pakistan_validation(pak: pd.DataFrame) -> None:
    pak = pak.reset_index(drop=True)
    X_fourier_all = make_fourier_terms(len(pak), FOURIER_SPEC_PAK, start_idx=0)

    # Train on first 9 months (Jul 2024 - Mar 2025); test on final 3 months (Apr - Jun 2025)
    test_start = int(pak.index[pak["Timestamp"] >= "2025-04-01 00:00:00"].min())
    train_mask = pak.index < test_start

    X_all = build_xgb_features_pak(pak)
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
    xgb_model.fit(X_all.loc[valid_train], pak.loc[valid_train, "Demand_MW"])

    max_origin = len(pak) - 168 - 1
    origins = np.linspace(test_start, max_origin, 15, dtype=int)

    model_names = [
        "Seasonal_Naive_24h",
        "Seasonal_Naive_Drift_24h",
        "Seasonal_Naive_168h",
        "Holt_Winters_24h",
        "Fourier_ARIMA",
        "XGBoost_Causal",
    ]

    summary_rows = []
    sample_plot_data = None
    last_arima_resid = None

    for horizon in [24, 168]:
        print(f"Evaluating Pakistan ISMO horizon = {horizon}h across {len(origins)} rolling origins...")
        preds_store = {m: [] for m in model_names}
        actuals_store = []

        for idx_num, origin in enumerate(origins):
            y_hist = pak["Demand_MW"].iloc[:origin].to_numpy(dtype=float)
            y_true = pak["Demand_MW"].iloc[origin : origin + horizon].to_numpy(dtype=float)
            actuals_store.append(y_true)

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

            # 3. Holt-Winters (s=24, trailing 45 days = 1,080 hours)
            hw_fit = ExponentialSmoothing(
                y_hist[-1080:], trend="add", seasonal="add", seasonal_periods=24
            ).fit(optimized=True)
            hw_pred = np.asarray(hw_fit.forecast(horizon), dtype=float)
            preds_store["Holt_Winters_24h"].append(hw_pred)

            # 4. Fourier-ARIMA (trailing 60 days = 1,440 hours)
            win = 1440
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
            xgb_pred = recursive_xgb_forecast_pak(
                xgb_model,
                pak.iloc[:origin],
                pak.iloc[origin : origin + horizon],
                horizon=horizon,
            )
            preds_store["XGBoost_Causal"].append(xgb_pred)

            if horizon == 168 and idx_num == 7:
                sample_plot_data = {
                    "time": pak["Timestamp"].iloc[origin : origin + horizon],
                    "Actual": y_true,
                    "Seasonal_Naive_24h": s24_pred,
                    "Seasonal_Naive_Drift_24h": s24_drift_pred,
                    "Fourier_ARIMA": arima_pred,
                    "XGBoost_Causal": xgb_pred,
                }

        y_all_true = np.concatenate(actuals_store)
        for m_name in model_names:
            y_all_pred = np.concatenate(preds_store[m_name])
            metrics = evaluate_forecast(y_all_true, y_all_pred, model_name=m_name)
            metrics["Horizon"] = f"{horizon}h"
            summary_rows.append(metrics)

    pak_res = pd.DataFrame(summary_rows)[
        ["Horizon", "Model", "MAE_MW", "RMSE_MW", "MAPE_pct", "sMAPE_pct", "NRMSE_pct"]
    ]
    pak_res.to_csv(RES_DIR / "pak_forecast_validation.csv", index=False)

    print("\n=== PAKISTAN (ISMO FY2025 TEST) CROSS-GRID FORECAST VALIDATION ===")
    print(pak_res.to_string(index=False))

    # Ljung-Box Residual Diagnostics
    if last_arima_resid is not None:
        lb_df = residual_diagnostics(last_arima_resid[24:], lags=[24, 48, 168])
        lb_df.to_csv(RES_DIR / "pak_ljung_box.csv")
        print("\n=== LJUNG-BOX RESIDUAL DIAGNOSTICS (PAKISTAN FOURIER-ARIMA) ===")
        print(lb_df.to_string())

    # Merge California vs Pakistan scale-free comparison table
    cal_file = RES_DIR / "cal_forecast_benchmark.csv"
    if cal_file.exists():
        cal_res = pd.read_csv(cal_file)
        comp = pd.merge(
            cal_res[["Horizon", "Model", "MAPE_pct", "NRMSE_pct"]],
            pak_res[["Horizon", "Model", "MAPE_pct", "NRMSE_pct"]],
            on=["Horizon", "Model"],
            suffixes=("_CAL", "_PAK"),
        )
        comp.to_csv(RES_DIR / "cross_grid_comparison.csv", index=False)
        print("\n=== CROSS-GRID TRANSFERABILITY COMPARISON (SCALE-FREE MAPE & NRMSE %) ===")
        print(comp.to_string(index=False))

    # Plot 168-hour Pakistan Forecast Comparison
    if sample_plot_data is not None:
        fig, ax = plt.subplots(figsize=(14, 5.5))
        t = sample_plot_data["time"]
        ax.plot(t, sample_plot_data["Actual"], label="Actual Pakistan Demand (MW)", color="#111827", lw=2.5)
        ax.plot(t, sample_plot_data["Seasonal_Naive_24h"], label="Seasonal Naive (s=24)", color="#6b7280", ls=":", lw=1.8)
        ax.plot(t, sample_plot_data["Seasonal_Naive_Drift_24h"], label="Seasonal Naive + Drift (s=24)", color="#0d9488", ls="--", lw=1.8)
        ax.plot(t, sample_plot_data["Fourier_ARIMA"], label="Fourier-ARIMA (2,1,1)", color="#2563eb", lw=2.0)
        ax.plot(t, sample_plot_data["XGBoost_Causal"], label="XGBoost (Causal Lags)", color="#059669", lw=2.0)
        ax.set_title("Pakistan (ISMO FY2025): 168-Hour Week-Ahead Out-of-Sample Forecast Comparison", fontweight="bold")
        ax.set_ylabel("Grid Demand (MW)")
        ax.set_xlabel("Timestamp")
        ax.legend(loc="upper right")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "fig7_pak_forecast_comparison.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    pak_df = pd.read_parquet(DATA_DIR / "pak_hourly_fy2025.parquet")
    print("Running Pakistan ISMO FY2025 cross-grid validation...")
    run_pakistan_validation(pak_df)
    print("\nSaved results/pak_forecast_validation.csv, results/cross_grid_comparison.csv, and figures/fig7_pak_forecast_comparison.png")
