from pathlib import Path
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, kpss, grangercausalitytests
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import statsmodels.api as sm

# Ensure src/ is on Python's import path regardless of script location
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR / "src"))
from metrics import make_fourier_terms

warnings.filterwarnings("ignore")

DATA_DIR = Path("data/processed")
FIG_DIR = Path("figures")
RES_DIR = Path("results")
FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)


def run_adf_kpss(series: pd.Series, name: str, grid: str) -> dict:
    """Run Augmented Dickey-Fuller (H0: unit root) and KPSS (H0: stationary) tests."""
    s = series.dropna().values
    adf_stat, adf_p, _, _, _, _ = adfuller(s, maxlag=48, autolag="AIC")
    kpss_stat, kpss_p, _, _ = kpss(s, regression="c", nlags="auto")

    conclusion = (
        "Stationary" if (adf_p < 0.05 and kpss_p >= 0.05)
        else "Difference-Stationary / Trend" if (adf_p < 0.05 and kpss_p < 0.05)
        else "Non-Stationary"
    )
    return {
        "Grid": grid,
        "Series": name,
        "ADF_Stat": round(adf_stat, 4),
        "ADF_pvalue": round(adf_p, 4),
        "KPSS_Stat": round(kpss_stat, 4),
        "KPSS_pvalue": round(kpss_p, 4),
        "Assessment": conclusion,
    }


def prewhiten_series(s: pd.Series, periods_orders: list[tuple[float, int]]) -> np.ndarray:
    """Remove deterministic Fourier cycles + first-difference to prevent spurious hourly causality."""
    ds = s.diff().dropna().reset_index(drop=True)
    X_fourier = make_fourier_terms(len(ds), periods_orders)
    X = sm.add_constant(X_fourier)
    resid = sm.OLS(ds.values, X.values).fit().resid
    return resid


def run_prewhitened_granger(
    df: pd.DataFrame,
    cause_col: str,
    effect_col: str,
    grid_name: str,
    periods_orders: list[tuple[float, int]],
    max_lag: int = 6,
) -> pd.DataFrame:
    """Test whether pre-whitened renewable fluctuations Granger-cause thermal peaking ramps."""
    x_pw = prewhiten_series(df[cause_col], periods_orders)
    y_pw = prewhiten_series(df[effect_col], periods_orders)

    # Statsmodels expects [effect, cause]
    data_matrix = np.column_stack([y_pw, x_pw])
    gc_res = grangercausalitytests(data_matrix, maxlag=max_lag, verbose=False)

    rows = []
    for lag in range(1, max_lag + 1):
        f_stat, p_val, _, _ = gc_res[lag][0]["ssr_ftest"]
        rows.append({
            "Grid": grid_name,
            "Relationship": f"{cause_col} -> {effect_col} (Pre-whitened)",
            "Lag_Hours": lag,
            "F_Stat": round(f_stat, 3),
            "p_value": round(p_val, 5),
            "Significant_5pct": "Yes" if p_val < 0.05 else "No",
        })
    return pd.DataFrame(rows)


def plot_acf_pacf_grid(cal: pd.DataFrame, pak: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    # Row 1: California Raw vs Seasonally Differenced (lag 24)
    plot_acf(cal["Demand_MW"].iloc[:10000], lags=168, ax=axes[0, 0], zero=False)
    axes[0, 0].set_title("California Raw Demand ACF (Lags 1–168)", fontweight="bold")

    cal_d24 = cal["Demand_MW"].diff(24).dropna().iloc[:10000]
    plot_pacf(cal_d24, lags=72, ax=axes[0, 1], zero=False, method="ywm")
    axes[0, 1].set_title("California Δ24 Demand PACF (Lags 1–72)", fontweight="bold")

    # Row 2: Pakistan Raw vs Seasonally Differenced (lag 24)
    plot_acf(pak["Demand_MW"], lags=168, ax=axes[1, 0], zero=False)
    axes[1, 0].set_title("Pakistan Raw Demand ACF (Lags 1–168)", fontweight="bold")

    pak_d24 = pak["Demand_MW"].diff(24).dropna()
    plot_pacf(pak_d24, lags=72, ax=axes[1, 1], zero=False, method="ywm")
    axes[1, 1].set_title("Pakistan Δ24 Demand PACF (Lags 1–72)", fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_acf_pacf_diagnostics.png", dpi=300)
    plt.close(fig)


def plot_prewhitened_ccf(cal: pd.DataFrame, pak: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

    for ax, df, cause, effect, title, periods in [
        (axes[0], cal, "Renewables_MW", "Gas_MW", "California: Pre-Whitened CCF (Renewables vs Gas)", [(24, 3), (168, 2), (8760, 2)]),
        (axes[1], pak, "Renewables_MW", "RLNG_MW", "Pakistan: Pre-Whitened CCF (Renewables vs RLNG)", [(24, 3), (168, 2)]),
    ]:
        x_pw = prewhiten_series(df[cause], periods)
        y_pw = prewhiten_series(df[effect], periods)
        # Compute CCF for negative and positive lags (-12 to +12)
        lags = np.arange(-12, 13)
        corrs = [
            np.corrcoef(x_pw[:-lag], y_pw[lag:])[0, 1] if lag > 0
            else np.corrcoef(x_pw[-lag:], y_pw[:lag])[0, 1] if lag < 0
            else np.corrcoef(x_pw, y_pw)[0, 1]
            for lag in lags
        ]
        conf = 1.96 / np.sqrt(len(x_pw))
        ax.bar(lags, corrs, color="#2563eb", width=0.6)
        ax.axhline(conf, color="#dc2626", ls="--", lw=1.2, label="95% Confidence Bound")
        ax.axhline(-conf, color="#dc2626", ls="--", lw=1.2)
        ax.axhline(0, color="#111827", lw=0.8)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Lag k (Hours: Positive = Renewables Lead Thermal)")
        ax.set_ylabel("Cross-Correlation")
        ax.legend()

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_prewhitened_ccf.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    cal = pd.read_parquet(DATA_DIR / "cal_hourly_2021_2026.parquet")
    pak = pd.read_parquet(DATA_DIR / "pak_hourly_fy2025.parquet")

    # 1. Stationarity Tests (ADF & KPSS)
    stat_rows = [
        run_adf_kpss(cal["Demand_MW"], "Raw Demand (MW)", "California (CAL)"),
        run_adf_kpss(cal["Demand_MW"].diff(), "First Diff ΔDemand", "California (CAL)"),
        run_adf_kpss(cal["Demand_MW"].diff(24), "Seasonal Diff Δ24 Demand", "California (CAL)"),
        run_adf_kpss(pak["Demand_MW"], "Raw Demand (MW)", "Pakistan (ISMO)"),
        run_adf_kpss(pak["Demand_MW"].diff(), "First Diff ΔDemand", "Pakistan (ISMO)"),
        run_adf_kpss(pak["Demand_MW"].diff(24), "Seasonal Diff Δ24 Demand", "Pakistan (ISMO)"),
    ]
    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(RES_DIR / "stationarity_tests.csv", index=False)

    print("=== STATIONARITY TEST RESULTS (ADF & KPSS) ===")
    print(stat_df.to_string(index=False))

    # 2. Pre-Whitened Granger Causality Tests
    gc_cal = run_prewhitened_granger(
        cal, "Renewables_MW", "Gas_MW", "California (CAL)",
        periods_orders=[(24, 3), (168, 2), (8760, 2)], max_lag=6
    )
    gc_pak = run_prewhitened_granger(
        pak, "Renewables_MW", "RLNG_MW", "Pakistan (ISMO)",
        periods_orders=[(24, 3), (168, 2)], max_lag=6
    )
    gc_df = pd.concat([gc_cal, gc_pak], ignore_index=True)
    gc_df.to_csv(RES_DIR / "granger_causality_results.csv", index=False)

    print("\n=== PRE-WHITENED GRANGER CAUSALITY (RENEWABLES -> THERMAL PEAKING) ===")
    print(gc_df.to_string(index=False))

    # 3. Diagnostic Plots
    plot_acf_pacf_grid(cal, pak)
    plot_prewhitened_ccf(cal, pak)
    print("\nSaved fig4_acf_pacf_diagnostics.png, fig5_prewhitened_ccf.png, and CSV tables in results/")