# NIFTY 50 Empirical Volatility Modeling (2015–2025)

An integrated empirical study of Indian equity index volatility comparing **GARCH(1,1)** conditional volatility, **30-day rolling Realized Volatility (RV)**, and **Black–Scholes Option-Implied Volatility (IV)** on the NIFTY 50 index over a 10-year horizon (2015–2025).

## Project Objectives
- Model time-varying volatility, clustering, and persistence in NIFTY 50 daily log returns using **GARCH(1,1)** estimated via Maximum Likelihood Estimation (MLE).
- Compute **Realized Volatility (RV)** as an ex-post benchmark for latent market volatility.
- Extract **At-The-Money (ATM) Call Implied Volatility (IV)** from NIFTY 50 near-month option contracts using a Newton–Raphson Black–Scholes solver.
- Evaluate the informational efficiency and predictive power of **IV** vs. **GARCH(1,1)** against next-period realized volatility using OLS encompassing regressions.

---

## Key Empirical Results

### 1. Volatility Summary Statistics (Annualized)
| Measure | Observations | Mean | Std. Dev. | Min | Max |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GARCH(1,1) Volatility** | 2,707 | 14.66% | 7.11% | 8.60% | 93.77% |
| **30-Day Realized Volatility (RV)** | 2,678 | 14.25% | 8.00% | 6.18% | 76.56% |
| **ATM Implied Volatility (IV)** | 750 | 20.74% | 8.98% | 5.29% | 68.15% |

*Note: IV was extracted using a 6% risk-free rate ($r = 0.06$) on nearest-expiry ($\le 40$ days) ATM call options and filtered to $(5\%, 80\%)$ to remove numerical outliers.*

### 2. GARCH(1,1) Parameter Estimates
$$\sigma_t^2 = \omega + \alpha \varepsilon_{t-1}^2 + \beta \sigma_{t-1}^2$$

| Parameter | Estimate | Std. Error | $t$-stat | $p$-value |
| :--- | :---: | :---: | :---: | :---: |
| $\mu$ (Mean) | `0.0675` | `0.0163` | `4.139` | `3.48e-05` |
| $\omega$ (Constant) | `0.0237` | `0.0087` | `2.737` | `0.0062` |
| $\alpha_1$ (ARCH) | `0.1041` | `0.0237` | `4.391` | `1.13e-05` |
| $\beta_1$ (GARCH) | `0.8724` | `0.0273` | `31.911` | `1.87e-223` |

- **Volatility Persistence ($\alpha_1 + \beta_1$):** `0.9765`, confirming strong volatility clustering and high persistence in NIFTY 50 returns.

### 3. Forecast Efficiency & Encompassing Regressions ($N = 749$)
Testing whether current IV and GARCH(1,1) estimates predict next-period realized volatility ($RV_{t+1}$):

| Model Specification | Intercept | $\beta_{IV}$ | $\beta_{GARCH}$ | $R^2$ | Adj. $R^2$ | $F$-statistic |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **IV Only:** $RV_{t+1} = \alpha + \beta IV_t + \varepsilon_t$ | `0.1128`*** | `0.1211`*** | — | **0.052** | 0.051 | 40.84 |
| **IV + GARCH:** $RV_{t+1} = \alpha + \beta_1 IV_t + \beta_2 GARCH_t + \varepsilon_t$ | `-0.0032` | `0.0294`** | `0.9350`*** | **0.740** | 0.739 | 1060.0 |

*(Significance levels: `***` $p < 0.001$, `**` $p < 0.01$)*

**Takeaway:** While ATM Implied Volatility is statistically significant on its own ($R^2 = 5.2\%$), adding GARCH(1,1) conditional volatility increases explanatory power to **$R^2 = 74.0\%$**, with GARCH capturing the dominant share of future realized volatility dynamics.

---

## Repository Structure
```text
├── data/          # Processed NIFTY 50 realized volatility dataset
├── docs/          # Project report (.docx) and conference/project slide decks (.pptx)
├── notebooks/     # Jupyter notebooks for RV, GARCH(1,1), BS-IV extraction, and OLS testing
├── requirements.txt
└── README.md
```

## Setup & Usage

1. **Clone the repository**
   ```bash
   git clone [https://github.com/abhinav667u/nifty50-volatility-modeling.git](https://github.com/abhinav667u/nifty50-volatility-modeling.git)
   cd nifty50-volatility-modeling
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the notebooks**
   Launch Jupyter and run the notebooks in order inside `notebooks/`:
   ```bash
   jupyter notebook
   ```
   *(Note: The notebooks were originally developed in Google Colab. Update local CSV paths if running outside Colab.)*