import numpy as np
import pandas as pd
from src.volatility import (
    bs_call_price,
    compute_log_returns,
    compute_realized_volatility,
    fit_garch_volatility,
    implied_volatility,
    run_encompassing_regression,
)


def test_realized_volatility_window_and_scaling():
    prices = pd.Series(np.linspace(10000, 11000, 60))
    returns = compute_log_returns(prices)
    rv = compute_realized_volatility(returns, window=30)

    assert len(returns) == 59
    assert rv.iloc[:29].isna().all()
    assert (rv.iloc[29:] > 0).all()


def test_implied_volatility_recovers_true_sigma():
    S, K, T, r, true_sigma = 22000.0, 22000.0, 30 / 365, 0.06, 0.18
    call_price = bs_call_price(S, K, T, r, true_sigma)
    recovered_sigma = implied_volatility(call_price, S, K, T, r=r)

    assert np.isclose(recovered_sigma, true_sigma, atol=1e-5)


def test_implied_volatility_handles_invalid_inputs():
    assert np.isnan(implied_volatility(C=0.0, S=22000.0, K=22000.0, T=0.08))
    assert np.isnan(implied_volatility(C=150.0, S=22000.0, K=22000.0, T=0.0))
    assert np.isnan(implied_volatility(C=0.01, S=15000.0, K=25000.0, T=0.01))


def test_fit_garch_volatility_returns_positive_series():
    rng = np.random.default_rng(42)
    synthetic_returns = pd.Series(rng.normal(0.0005, 0.012, size=300))
    garch_vol, _ = fit_garch_volatility(synthetic_returns)

    assert len(garch_vol) == 300
    assert (garch_vol > 0).all()


def test_encompassing_regression_runs_cleanly():
    rng = np.random.default_rng(7)
    n = 100
    garch = rng.uniform(0.10, 0.30, size=n)
    iv = garch + rng.normal(0.02, 0.01, size=n)
    rv = 0.9 * garch + rng.normal(0.0, 0.01, size=n)

    df = pd.DataFrame({"IV": iv, "GARCH": garch, "RV": rv})
    model = run_encompassing_regression(df, ["IV", "GARCH"])
    assert 0.0 <= model.rsquared <= 1.0
