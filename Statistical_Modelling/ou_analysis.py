import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
from scipy.stats import norm
import yfinance as yf



# downloading data

raw = yf.download("^INDIAVIX", start="2023-01-01", end="2025-12-31", progress=False)
if isinstance(raw.columns, pd.MultiIndex):
    raw.columns = raw.columns.get_level_values(0)
prices = pd.DataFrame({"VIX": raw["Close"]}).dropna()
print(f"got {len(prices)} trading days: {prices.index[0].date()} to {prices.index[-1].date()}")


# ADF test
# H0: unit root (not mean-reverting)

adf = adfuller(prices["VIX"], maxlag=20, autolag="AIC")
print(f"\nADF results:")
print(f"ADF stat = {adf[0]:.4f}, p-value = {adf[1]:.6f}", end="")
print("  mean-reverting!" if adf[1] < 0.05 else "  not significant")
for lvl, val in adf[4].items():
    tag = " ← rejected" if adf[0] < val else ""
    print(f"  {lvl}: {val:.4f}{tag}")



#fitting the OU model
dt = 1/252
series = prices["VIX"].values
X_t = series[:-1]
delta_X = np.diff(series)

reg = sm.OLS(delta_X, sm.add_constant(X_t)).fit()
a, b = reg.params[0], reg.params[1]

kappa = -b / dt
mu = -a / b
sigma = np.std(reg.resid) / np.sqrt(dt)
half_life = np.log(2) / kappa * 252

print(f"\nOU parameters:")
print(f"kappa (reversion speed): {kappa:.4f} /year")
print(f"mu (long-term mean):     {mu:.4f}")
print(f"sigma (volatility):      {sigma:.4f}")
print(f"half-life:               {half_life:.1f} trading days ({half_life/252:.2f} years)")
print(f"OLS R-squared:           {reg.rsquared:.4f}")
print(f"b coeff p-value:         {reg.pvalues[1]:.6f}")

daily_correction = (1 - np.exp(-kappa / 252)) * 100
print(f"\nthe VIX corrects ~{daily_correction:.1f}% of its deviation from the mean each day")
print(f"after a volatility spike, it takes ~{half_life:.0f} trading days to close half the gap")


# z-score tading signals
spread_mean = prices["VIX"].mean()
spread_std = prices["VIX"].std()
prices["zscore"] = (prices["VIX"] - spread_mean) / spread_std

n_buy = (prices["zscore"] < -2).sum()
n_sell = (prices["zscore"] > 2).sum()

print(f"\ntrading signals:")
print(f"VIX cheap (z < -2): {n_buy} days  → volatility unusually low, buy protection")
print(f"VIX rich  (z > +2): {n_sell} days → volatility spike, sell/fade the spike")

# simulating OU

np.random.seed(42)
sim = np.zeros(len(series))
sim[0] = series[0]
for i in range(1, len(sim)):
    sim[i] = sim[i-1] + kappa * (mu - sim[i-1]) * dt + sigma * np.random.normal(0, np.sqrt(dt))

# rolling half-life

window = 120
roll_hl, roll_dates = [], []

for i in range(window, len(series)):
    x_w = series[i - window : i - 1]
    dx_w = np.diff(series[i - window : i])
    try:
        m = sm.OLS(dx_w, sm.add_constant(x_w)).fit()
        b_w = m.params[1]
        if b_w < 0:
            roll_hl.append(min(np.log(2) / (-b_w / dt) * 252, 200))
        else:
            roll_hl.append(np.nan)
    except Exception:
        roll_hl.append(np.nan)
    roll_dates.append(prices.index[i])

# plots

fig = plt.figure(figsize=(18, 22))
gs = gridspec.GridSpec(4, 2, hspace=0.35, wspace=0.3)

# 1: VIX time series
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(prices.index, prices["VIX"], color="#1f77b4", lw=1.2)
ax1.set_title("India VIX", fontsize=13, fontweight="bold")
ax1.set_ylabel("VIX level")
ax1.grid(alpha=0.3)

# 2: VIX with OU bands
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(prices.index, prices["VIX"], color="seagreen", lw=1.2)
ax2.axhline(mu, color="red", ls="--", lw=1.2, label=f"mean = {mu:.2f}")
ax2.axhline(mu + 2 * spread_std, color="orange", ls=":", lw=1)
ax2.axhline(mu - 2 * spread_std, color="orange", ls=":", lw=1)
ax2.fill_between(
    prices.index,
    mu - 2 * spread_std,
    mu + 2 * spread_std,
    color="orange", alpha=0.1
)
ax2.set_title("VIX with OU bands", fontsize=13, fontweight="bold")
ax2.set_ylabel("VIX level")
ax2.legend(fontsize=9)
ax2.grid(alpha=0.3)

# 3: z-score
ax3 = fig.add_subplot(gs[1, 0])
ax3.plot(prices.index, prices["zscore"], color="purple", lw=1)
ax3.axhline(2, color="red", ls="--", lw=1, label="z = 2 (spike)")
ax3.axhline(-2, color="green", ls="--", lw=1, label="z = -2 (calm)")
ax3.axhline(0, color="gray", lw=0.8)
ax3.fill_between(prices.index, -2, 2, color="green", alpha=0.05)

sell_pts = prices[prices["zscore"] > 2]
buy_pts = prices[prices["zscore"] < -2]
ax3.scatter(sell_pts.index, sell_pts["zscore"], color="red", s=8, alpha=0.5)
ax3.scatter(buy_pts.index, buy_pts["zscore"], color="green", s=8, alpha=0.5)
ax3.set_title("Z-score", fontsize=13, fontweight="bold")
ax3.set_ylabel("z-score")
ax3.legend(fontsize=9)
ax3.grid(alpha=0.3)

# 4: actual vs simulated
ax4 = fig.add_subplot(gs[1, 1])
ax4.plot(prices.index, prices["VIX"], color="seagreen", lw=1.2, label="actual")
ax4.plot(prices.index, sim, color="darkorange", lw=1, alpha=0.8, label="simulated OU")
ax4.axhline(mu, color="red", ls="--", lw=1)
ax4.set_title("Actual vs simulated", fontsize=13, fontweight="bold")
ax4.set_ylabel("VIX level")
ax4.legend(fontsize=9)
ax4.grid(alpha=0.3)

# 5: distribution
ax5 = fig.add_subplot(gs[2, 0])
ax5.hist(prices["VIX"], bins=50, density=True, color="seagreen", alpha=0.7, edgecolor="white")
ou_std = sigma / np.sqrt(2 * kappa)
xr = np.linspace(prices["VIX"].min(), prices["VIX"].max(), 200)
ax5.plot(xr, norm.pdf(xr, mu, ou_std), "r-", lw=2, label="OU stationary pdf")
ax5.axvline(mu, color="red", ls="--")
ax5.set_title("VIX distribution", fontsize=13, fontweight="bold")
ax5.set_xlabel("VIX")
ax5.set_ylabel("density")
ax5.legend(fontsize=9)
ax5.grid(alpha=0.3)

# 6: autocorrelation
ax6 = fig.add_subplot(gs[2, 1])
nlags = 60
emp_acf = [prices["VIX"].autocorr(lag=i) for i in range(nlags + 1)]
theo_acf = [np.exp(-kappa * i * dt) for i in range(nlags + 1)]
ax6.bar(range(nlags + 1), emp_acf, color="#1f77b4", alpha=0.6, label="empirical")
ax6.plot(range(nlags + 1), theo_acf, "r-", lw=2, label="theoretical")
ax6.set_title("Autocorrelation", fontsize=13, fontweight="bold")
ax6.set_xlabel("lag (days)")
ax6.set_ylabel("ACF")
ax6.legend(fontsize=9)
ax6.grid(alpha=0.3)

# 7: regression scatter
ax7 = fig.add_subplot(gs[3, 0])
ax7.scatter(X_t, delta_X, s=10, alpha=0.3, color="slategray")
xl = np.linspace(X_t.min(), X_t.max(), 100)
ax7.plot(xl, a + b * xl, "r-", lw=2)
ax7.set_title("OLS fit: dX vs X", fontsize=13, fontweight="bold")
ax7.set_xlabel("X_t (VIX level)")
ax7.set_ylabel("dX_t (daily change)")
ax7.grid(alpha=0.3)

# 8: rolling half-life
ax8 = fig.add_subplot(gs[3, 1])
ax8.plot(roll_dates, roll_hl, color="deeppink", lw=1.2)
ax8.axhline(half_life, color="blue", ls="--", label=f"full sample = {half_life:.1f}d")
ax8.set_title(f"Rolling half-life ({window}-day window)", fontsize=13, fontweight="bold")
ax8.set_xlabel("date")
ax8.set_ylabel("half-life (days)")
ax8.legend(fontsize=9)
ax8.grid(alpha=0.3)
ax8.set_ylim(0, max(100, half_life * 3))

for ax in [ax1, ax2, ax3, ax4, ax8]:
    ax.tick_params(axis="x", labelrotation=30, labelsize=9)
    ax.tick_params(axis="y", labelsize=9)

for ax in [ax5, ax6, ax7]:
    ax.tick_params(labelsize=9)

fig.subplots_adjust(left=0.06, right=0.94, top=0.96, bottom=0.06)
plt.savefig("ou_analysis_plots.png", dpi=150, bbox_inches="tight")
plt.show()