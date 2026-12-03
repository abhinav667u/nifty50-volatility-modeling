"""Core volatility estimation and option-implied volatility functions for NIFTY 50."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model
from scipy.stats import norm


def compute_log_returns(close: pd.Series) -> pd.Series:
    """Compute daily log returns from a closing price series."""
    clean_close = pd.to_numeric(close, errors="coerce").dropna()
    return np.log(clean_close / clean_close.shift(1)).dropna()


def compute_realized_volatility(
    log_returns: pd.Series, window: int = 30, trading_days: int = 252
) -> pd.Series:
    """Compute rolling annualized realized volatility (RV)."""
    return log_returns.rolling(window).std() * np.sqrt(trading_days)


def fit_garch_volatility(
    log_returns: pd.Series, trading_days: int = 252
) -> tuple[pd.Series, object]:
    """Fit a GARCH(1,1) model via MLE and return annualized conditional volatility."""
    scaled_returns = 100.0 * log_returns.dropna()
    model = arch_model(scaled_returns, vol="GARCH", p=1, q=1)
    result = model.fit(disp="off")
    annualized_vol = (result.conditional_volatility / 100.0) * np.sqrt(trading_days)
    return annualized_vol, result


def bs_call_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Calculate European call option price under Black-Scholes."""
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return float(S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))


def bs_vega(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Calculate Black-Scholes option vega."""
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return float(S * norm.pdf(d1) * np.sqrt(T))


def implied_volatility(
    C: float,
    S: float,
    K: float,
    T: float,
    r: float = 0.06,
    tol: float = 1e-6,
    max_iter: int = 100,
) -> float:
    """Solve for Black-Scholes implied volatility using Newton-Raphson."""
    if C <= 0 or S <= 0 or K <= 0 or T <= 0:
        return np.nan

    sigma = 0.2
    for _ in range(max_iter):
        price = bs_call_price(S, K, T, r, sigma)
        vega = bs_vega(S, K, T, r, sigma)
        if vega < 1e-6:
            return np.nan

        diff = price - C
        if abs(diff) < tol:
            return float(sigma)

        sigma -= diff / vega
        if sigma <= 0 or sigma > 5.0:
            return np.nan

    return np.nan


def run_encompassing_regression(df: pd.DataFrame, regressors: list[str]):
    """Run OLS forecast efficiency regression of RV_{t+1} on selected volatility predictors."""
    reg_df = df.copy()
    reg_df["RV_forward"] = reg_df["RV"].shift(-1)
    reg_df = reg_df.dropna(subset=[*regressors, "RV_forward"])

    X = sm.add_constant(reg_df[regressors])
    y = reg_df["RV_forward"]
    return sm.OLS(y, X).fit()
