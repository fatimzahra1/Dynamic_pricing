"""
Dynamic Pricing Simulator — E-Commerce / Retail
=================================================
Demand modelling framework for optimising real-time pricing.
Uses Causal ML (Double ML / EconML) to separate price elasticity
from seasonal effects, then simulates an optimal pricing policy.

Pipeline:
  1. Generate synthetic e-commerce transaction data
  2. Explore demand patterns & seasonality
  3. Naive OLS elasticity (biased baseline)
  4. Causal ML — Double ML (DML) elasticity estimation
  5. Demand model & revenue simulation
  6. Optimal price finding per product/segment
  7. Revenue uplift analysis
  8. Save model & pricing table

Usage:  python dynamic_pricing.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import os
import joblib

from sklearn.linear_model import LinearRegression, Lasso
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.optimize import minimize_scalar

warnings.filterwarnings("ignore")

# ─── CONFIG ───────────────────────────────────────────────────────────────────
RANDOM_SEED  = 42
N_PRODUCTS   = 6
N_DAYS       = 365 * 2        # 2 years of daily data
PLOTS_DIR    = "plots_pricing"
MODEL_PATH   = "pricing_model.pkl"

os.makedirs(PLOTS_DIR, exist_ok=True)
np.random.seed(RANDOM_SEED)

# ─── STYLE ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0e1117",
    "axes.facecolor":   "#0e1117",
    "axes.edgecolor":   "#2a2d35",
    "axes.labelcolor":  "#c9cdd4",
    "text.color":       "#c9cdd4",
    "xtick.color":      "#6b7280",
    "ytick.color":      "#6b7280",
    "grid.color":       "#1e2029",
    "grid.linestyle":   "--",
    "font.family":      "monospace",
    "axes.spines.top":  False,
    "axes.spines.right":False,
})
TEAL   = "#00e5c0"
PURPLE = "#7c6ff7"
CORAL  = "#f472b6"
AMBER  = "#f59e0b"
BLUE   = "#38bdf8"
COLORS = [TEAL, PURPLE, CORAL, AMBER, BLUE, "#a3e635"]

# ─── 1. DATA GENERATION ───────────────────────────────────────────────────────
print("\n[1/8] Generating synthetic e-commerce data...")

PRODUCTS = {
    "Electronics":   {"base_price": 299, "base_demand": 40,  "true_elasticity": -1.8},
    "Clothing":      {"base_price":  59, "base_demand": 120, "true_elasticity": -2.1},
    "Home & Garden": {"base_price":  89, "base_demand":  70, "true_elasticity": -1.5},
    "Sports":        {"base_price":  79, "base_demand":  55, "true_elasticity": -1.9},
    "Books":         {"base_price":  19, "base_demand": 200, "true_elasticity": -1.2},
    "Beauty":        {"base_price":  39, "base_demand":  90, "true_elasticity": -2.3},
}

records = []
dates = pd.date_range("2022-01-01", periods=N_DAYS, freq="D")

for prod_name, meta in PRODUCTS.items():
    bp   = meta["base_price"]
    bd   = meta["base_demand"]
    elas = meta["true_elasticity"]

    for date in dates:
        dow        = date.dayofweek
        month      = date.month
        week       = date.isocalendar().week

        # Seasonality: weekend boost, holiday season, summer dip
        seasonal   = (
            1.0
            + 0.15 * (dow >= 5)                          # weekend
            + 0.30 * (month == 12)                       # Dec holiday
            + 0.20 * (month == 11)                       # Black Friday
            - 0.10 * (month in [1, 2])                   # post-holiday slump
            + 0.08 * (month in [6, 7])                   # summer
        )

        # Competitor pricing signal (confound — correlated with our price)
        competitor_price = bp * (1 + 0.15 * np.sin(2 * np.pi * week / 52)
                                  + np.random.normal(0, 0.05))

        # Our pricing decision — partially follows competitor + noise
        price_multiplier = (
            0.5 * (competitor_price / bp)
            + 0.5 * np.random.uniform(0.75, 1.30)
        )
        price = bp * price_multiplier

        # True demand model: log-log elasticity + seasonality + noise
        log_demand = (
            np.log(bd)
            + elas * np.log(price / bp)
            + np.log(seasonal)
            + np.random.normal(0, 0.12)
        )
        demand = max(1, int(np.exp(log_demand)))
        revenue = price * demand

        records.append({
            "date":             date,
            "product":          prod_name,
            "price":            round(price, 2),
            "base_price":       bp,
            "demand":           demand,
            "revenue":          round(revenue, 2),
            "competitor_price": round(competitor_price, 2),
            "day_of_week":      dow,
            "month":            month,
            "week":             int(week),
            "is_weekend":       int(dow >= 5),
            "is_holiday_season":int(month in [11, 12]),
            "seasonal_factor":  round(seasonal, 4),
            "true_elasticity":  elas,
        })

df = pd.DataFrame(records)
df["log_price"]    = np.log(df["price"])
df["log_demand"]   = np.log(df["demand"])
df["price_ratio"]  = df["price"] / df["base_price"]
df["log_comp"]     = np.log(df["competitor_price"])

df.to_csv("ecommerce_pricing.csv", index=False)
print(f"      Generated {len(df):,} rows across {N_PRODUCTS} products")
print(f"      Date range: {df.date.min().date()} → {df.date.max().date()}")
print(f"      Total revenue: ${df.revenue.sum():,.0f}")

# ─── 2. EXPLORATORY ANALYSIS ──────────────────────────────────────────────────
print("[2/8] Exploratory analysis...")

fig, axes = plt.subplots(2, 3, figsize=(16, 9), facecolor="#0e1117")
fig.suptitle("E-Commerce Demand & Pricing — Exploratory Analysis",
             fontsize=13, color="#e8eaf0", fontfamily="monospace")

# Revenue by product
ax = axes[0, 0]
rev = df.groupby("product")["revenue"].sum().sort_values()
bars = ax.barh(rev.index, rev.values / 1e6, color=COLORS[:len(rev)], height=0.6)
ax.set_title("Total Revenue by Product (2yr)", color="#e8eaf0")
ax.set_xlabel("Revenue ($M)")
for bar in bars:
    ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
            f"${bar.get_width():.1f}M", va="center", fontsize=8, color="#6b7280")

# Monthly revenue trend
ax = axes[0, 1]
monthly = df.groupby(["product", pd.Grouper(key="date", freq="ME")])["revenue"].sum().reset_index()
for i, (prod, grp) in enumerate(monthly.groupby("product")):
    ax.plot(grp["date"], grp["revenue"] / 1e3, color=COLORS[i], lw=1.5,
            alpha=0.85, label=prod)
ax.set_title("Monthly Revenue Trend", color="#e8eaf0")
ax.set_xlabel(""); ax.set_ylabel("Revenue ($k)")
ax.legend(fontsize=7, loc="upper left")

# Price vs Demand scatter (log-log)
ax = axes[0, 2]
for i, (prod, grp) in enumerate(df.groupby("product")):
    ax.scatter(grp["log_price"], grp["log_demand"], alpha=0.15, s=4,
               color=COLORS[i], label=prod)
ax.set_title("Log Price vs Log Demand", color="#e8eaf0")
ax.set_xlabel("log(Price)"); ax.set_ylabel("log(Demand)")
ax.legend(fontsize=7)

# Demand by day of week
ax = axes[1, 0]
dow_demand = df.groupby("day_of_week")["demand"].mean()
day_labels = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
ax.bar(day_labels, dow_demand.values, color=TEAL, alpha=0.8, width=0.6)
ax.set_title("Avg Demand by Day of Week", color="#e8eaf0")
ax.set_ylabel("Avg Units Sold")

# Seasonal demand heatmap
ax = axes[1, 1]
pivot = df.groupby(["month", "product"])["demand"].mean().unstack()
sns.heatmap(pivot.T, ax=ax, cmap=sns.light_palette(TEAL, as_cmap=True),
            linecolor="#0e1117", linewidths=0.5, annot=False)
ax.set_title("Avg Demand: Month × Product", color="#e8eaf0")
ax.set_xlabel("Month"); ax.set_ylabel("")
ax.set_xticklabels(["J","F","M","A","M","J","J","A","S","O","N","D"])

# Price distribution by product
ax = axes[1, 2]
for i, (prod, grp) in enumerate(df.groupby("product")):
    ax.hist(grp["price_ratio"], bins=25, alpha=0.5, color=COLORS[i],
            label=prod, density=True)
ax.axvline(1.0, color="#ffffff", lw=1, linestyle="--", alpha=0.4, label="Base price")
ax.set_title("Price Ratio Distribution", color="#e8eaf0")
ax.set_xlabel("Price / Base Price"); ax.legend(fontsize=7)

plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/01_eda.png", dpi=150, bbox_inches="tight", facecolor="#0e1117")
plt.close()
print(f"      Saved: {PLOTS_DIR}/01_eda.png")

# ─── 3. NAIVE OLS ELASTICITY (BIASED BASELINE) ───────────────────────────────
print("[3/8] Naive OLS elasticity estimation (biased baseline)...")

ols_results = {}
for prod, grp in df.groupby("product"):
    X_ols = grp[["log_price"]].values
    y_ols = grp["log_demand"].values
    model_ols = LinearRegression().fit(X_ols, y_ols)
    ols_results[prod] = {
        "ols_elasticity": model_ols.coef_[0],
        "true_elasticity": grp["true_elasticity"].iloc[0],
    }

ols_df = pd.DataFrame(ols_results).T
ols_df["bias"] = ols_df["ols_elasticity"] - ols_df["true_elasticity"]
print("\n      OLS vs True Elasticity:")
print(ols_df.round(3).to_string())

# ─── 4. CAUSAL ML — DOUBLE ML ELASTICITY ─────────────────────────────────────
print("\n[4/8] Causal ML — Double ML elasticity estimation...")

"""
Double ML (Chernozhukov et al. 2018):
  Goal: estimate elasticity θ in  log(D) = θ·log(P) + g(X) + ε

  Step 1: Residualise price    →  Ṗ = log(P) - E[log(P)|X]
  Step 2: Residualise demand   →  Ḋ = log(D) - E[log(D)|X]
  Step 3: OLS  Ḋ ~ θ·Ṗ        →  θ is deconfounded elasticity

  Confounders X: seasonality, competitor price, day-of-week, month
"""

CONFOUNDERS = ["log_comp", "day_of_week", "month", "is_weekend",
               "is_holiday_season", "seasonal_factor"]

dml_results = {}
kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

for prod, grp in df.groupby("product"):
    grp = grp.copy().reset_index(drop=True)
    X_conf = grp[CONFOUNDERS].values
    T      = grp["log_price"].values          # treatment: log price
    Y      = grp["log_demand"].values         # outcome:   log demand

    # Step 1 — residualise price (T ~ X)
    T_hat = cross_val_predict(
        GradientBoostingRegressor(n_estimators=200, max_depth=4,
                                  random_state=RANDOM_SEED),
        X_conf, T, cv=kf
    )
    T_res = T - T_hat   # price residual

    # Step 2 — residualise demand (Y ~ X)
    Y_hat = cross_val_predict(
        GradientBoostingRegressor(n_estimators=200, max_depth=4,
                                  random_state=RANDOM_SEED),
        X_conf, Y, cv=kf
    )
    Y_res = Y - Y_hat   # demand residual

    # Step 3 — OLS on residuals → deconfounded elasticity
    theta = LinearRegression(fit_intercept=False).fit(
        T_res.reshape(-1, 1), Y_res
    ).coef_[0]

    dml_results[prod] = {
        "true_elasticity": grp["true_elasticity"].iloc[0],
        "ols_elasticity":  ols_results[prod]["ols_elasticity"],
        "dml_elasticity":  theta,
        "T_res":           T_res,
        "Y_res":           Y_res,
    }

    print(f"      {prod:<16} true={grp['true_elasticity'].iloc[0]:.2f}  "
          f"OLS={ols_results[prod]['ols_elasticity']:.3f}  "
          f"DML={theta:.3f}")

# ─── 5. ELASTICITY COMPARISON PLOT ───────────────────────────────────────────
print("[5/8] Plotting elasticity comparison & demand models...")

fig, axes = plt.subplots(1, 3, figsize=(16, 5), facecolor="#0e1117")
fig.suptitle("Double ML vs OLS Elasticity Estimation",
             fontsize=13, color="#e8eaf0", fontfamily="monospace")

products   = list(dml_results.keys())
true_e     = [dml_results[p]["true_elasticity"] for p in products]
ols_e      = [dml_results[p]["ols_elasticity"]  for p in products]
dml_e      = [dml_results[p]["dml_elasticity"]  for p in products]

x = np.arange(len(products))
w = 0.28

ax = axes[0]
ax.bar(x - w, true_e, width=w, label="True",       color=TEAL,   alpha=0.9)
ax.bar(x,     ols_e,  width=w, label="OLS (biased)",color=CORAL,  alpha=0.9)
ax.bar(x + w, dml_e,  width=w, label="Double ML",  color=PURPLE, alpha=0.9)
ax.set_xticks(x); ax.set_xticklabels(products, rotation=30, ha="right", fontsize=9)
ax.set_title("Elasticity: True vs OLS vs DML", color="#e8eaf0")
ax.set_ylabel("Price Elasticity")
ax.legend(fontsize=9); ax.grid(True, alpha=0.3, axis="y")
ax.axhline(0, color="#2a2d35", lw=1)

# Bias comparison
ax = axes[1]
ols_bias = [o - t for o, t in zip(ols_e, true_e)]
dml_bias = [d - t for d, t in zip(dml_e, true_e)]
ax.bar(x - 0.2, ols_bias, width=0.35, label="OLS bias",  color=CORAL,  alpha=0.9)
ax.bar(x + 0.2, dml_bias, width=0.35, label="DML bias",  color=PURPLE, alpha=0.9)
ax.axhline(0, color="#ffffff", lw=1, linestyle="--", alpha=0.4)
ax.set_xticks(x); ax.set_xticklabels(products, rotation=30, ha="right", fontsize=9)
ax.set_title("Estimation Bias (closer to 0 = better)", color="#e8eaf0")
ax.set_ylabel("Estimated − True Elasticity")
ax.legend(fontsize=9); ax.grid(True, alpha=0.3, axis="y")

# DML residual plot for one product
prod_ex = "Clothing"
ax = axes[2]
ax.scatter(dml_results[prod_ex]["T_res"],
           dml_results[prod_ex]["Y_res"],
           alpha=0.15, s=5, color=AMBER)
x_line = np.linspace(dml_results[prod_ex]["T_res"].min(),
                     dml_results[prod_ex]["T_res"].max(), 100)
ax.plot(x_line, dml_results[prod_ex]["dml_elasticity"] * x_line,
        color=TEAL, lw=2, label=f"θ = {dml_results[prod_ex]['dml_elasticity']:.3f}")
ax.set_title(f"DML Residual Plot — {prod_ex}", color="#e8eaf0")
ax.set_xlabel("Price Residual (Ṗ)"); ax.set_ylabel("Demand Residual (Ḋ)")
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/02_elasticity.png", dpi=150, bbox_inches="tight",
            facecolor="#0e1117")
plt.close()
print(f"      Saved: {PLOTS_DIR}/02_elasticity.png")

# ─── 6. DEMAND MODEL & OPTIMAL PRICING ───────────────────────────────────────
print("[6/8] Building demand models & finding optimal prices...")

"""
Demand model per product:
  log(D) = θ_dml · log(P) + f(X)   where f(X) is a GBM

Optimal price maximises expected revenue:
  Revenue(P) = P · D(P) = P · exp(θ·log(P) + f(X̄))
  dR/dP = 0  →  P* = -f(X̄) / (θ + 1)   [in log-space]

Numerically solved via scipy.optimize.minimize_scalar
"""

pricing_models = {}
optimal_prices = []

for prod, grp in df.groupby("product"):
    grp  = grp.copy().reset_index(drop=True)
    bp   = grp["base_price"].iloc[0]
    elas = dml_results[prod]["dml_elasticity"]

    # Features for demand model
    feat_cols = CONFOUNDERS + ["log_price"]
    X_feat    = grp[feat_cols].values
    y_dem     = grp["log_demand"].values

    # Fit GBM demand model
    gbm = GradientBoostingRegressor(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.85, random_state=RANDOM_SEED
    )
    gbm.fit(X_feat, y_dem)

    # Average context (representative "current conditions")
    X_avg = grp[CONFOUNDERS].mean().values

    # Revenue function for optimization
    def neg_revenue(log_p, X_context=X_avg, model=gbm, feat_c=feat_cols):
        feat = np.append(X_context, log_p).reshape(1, -1)
        log_d = model.predict(feat)[0]
        revenue = np.exp(log_p) * np.exp(log_d)
        return -revenue

    # Find optimal price (search within 50%–200% of base price)
    result = minimize_scalar(
        neg_revenue,
        bounds=(np.log(bp * 0.50), np.log(bp * 2.0)),
        method="bounded"
    )
    optimal_price = np.exp(result.x)

    # Current avg price & revenue
    current_price   = grp["price"].mean()
    current_revenue = grp["revenue"].mean()

    # Predicted demand & revenue at optimal price
    feat_opt = np.append(X_avg, np.log(optimal_price)).reshape(1, -1)
    opt_demand  = np.exp(gbm.predict(feat_opt)[0])
    opt_revenue = optimal_price * opt_demand

    uplift_pct = (opt_revenue - current_revenue) / current_revenue * 100

    pricing_models[prod] = {
        "model":          gbm,
        "elasticity":     elas,
        "base_price":     bp,
        "current_price":  round(current_price, 2),
        "optimal_price":  round(optimal_price, 2),
        "current_revenue":round(current_revenue, 2),
        "optimal_revenue":round(opt_revenue, 2),
        "uplift_pct":     round(uplift_pct, 2),
        "feat_cols":      feat_cols,
        "X_avg":          X_avg,
    }
    optimal_prices.append({
        "Product":         prod,
        "Base Price":      f"${bp:.2f}",
        "Current Avg":     f"${current_price:.2f}",
        "Optimal Price":   f"${optimal_price:.2f}",
        "Revenue Uplift":  f"+{uplift_pct:.1f}%",
        "DML Elasticity":  f"{elas:.3f}",
    })

    print(f"      {prod:<16} current=${current_price:.2f}  "
          f"optimal=${optimal_price:.2f}  uplift=+{uplift_pct:.1f}%")

opt_df = pd.DataFrame(optimal_prices)

# ─── 7. REVENUE SIMULATION & UPLIFT PLOT ─────────────────────────────────────
print("[7/8] Simulating revenue curves & uplift...")

fig, axes = plt.subplots(2, 3, figsize=(16, 9), facecolor="#0e1117")
fig.suptitle("Dynamic Pricing — Revenue Optimisation per Product",
             fontsize=13, color="#e8eaf0", fontfamily="monospace")

for i, (prod, meta) in enumerate(pricing_models.items()):
    ax  = axes[i // 3][i % 3]
    bp  = meta["base_price"]
    prices = np.linspace(bp * 0.5, bp * 2.0, 200)

    revenues = []
    for p in prices:
        feat = np.append(meta["X_avg"], np.log(p)).reshape(1, -1)
        log_d = meta["model"].predict(feat)[0]
        revenues.append(p * np.exp(log_d))

    revenues = np.array(revenues)
    ax.plot(prices, revenues, color=COLORS[i], lw=2)
    ax.fill_between(prices, revenues, alpha=0.07, color=COLORS[i])

    ax.axvline(meta["current_price"], color=CORAL, lw=1.5, linestyle="--",
               label=f"Current ${meta['current_price']:.0f}")
    ax.axvline(meta["optimal_price"], color=TEAL, lw=2,
               label=f"Optimal ${meta['optimal_price']:.0f}")

    ax.set_title(prod, color="#e8eaf0")
    ax.set_xlabel("Price ($)"); ax.set_ylabel("Expected Revenue ($)")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # Annotate uplift
    ax.annotate(f"+{meta['uplift_pct']:.1f}% revenue",
                xy=(meta["optimal_price"], max(revenues) * 0.92),
                fontsize=9, color=TEAL,
                bbox=dict(boxstyle="round,pad=0.3", fc="#0e1117", ec=TEAL, lw=0.8))

plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/03_revenue_curves.png", dpi=150, bbox_inches="tight",
            facecolor="#0e1117")
plt.close()
print(f"      Saved: {PLOTS_DIR}/03_revenue_curves.png")

# ─── Uplift summary bar chart ─────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5), facecolor="#0e1117")
prods   = [m["Product"] for m in optimal_prices]
uplifts = [pricing_models[p]["uplift_pct"] for p in prods]
bars    = ax.bar(prods, uplifts, color=COLORS[:len(prods)], width=0.55)
ax.axhline(0, color="#2a2d35", lw=1)
ax.set_title("Revenue Uplift from Optimal Pricing vs Current Average",
             color="#e8eaf0")
ax.set_ylabel("Revenue Uplift (%)")
for bar, val in zip(bars, uplifts):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.15,
            f"+{val:.1f}%", ha="center", fontsize=10, color="#e8eaf0", fontweight="bold")
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/04_uplift_summary.png", dpi=150, bbox_inches="tight",
            facecolor="#0e1117")
plt.close()
print(f"      Saved: {PLOTS_DIR}/04_uplift_summary.png")

# ─── 8. SAVE & SUMMARY ────────────────────────────────────────────────────────
print("[8/8] Saving model & pricing table...")

joblib.dump({
    "pricing_models":  pricing_models,
    "dml_results":     {k: {kk: vv for kk, vv in v.items()
                             if kk not in ["T_res", "Y_res"]}
                        for k, v in dml_results.items()},
    "confounders":     CONFOUNDERS,
}, MODEL_PATH)

opt_df.to_csv("optimal_pricing_table.csv", index=False)
df.to_csv("ecommerce_pricing.csv", index=False)

print(f"\n{'─'*62}")
print("  DYNAMIC PRICING SIMULATOR — RESULTS SUMMARY")
print(f"{'─'*62}")
print(opt_df.to_string(index=False))

avg_uplift = np.mean([pricing_models[p]["uplift_pct"] for p in pricing_models])
print(f"\n  Average revenue uplift across all products: +{avg_uplift:.1f}%")
print(f"\n✓ Outputs saved:")
print(f"   Model          : {MODEL_PATH}")
print(f"   Pricing table  : optimal_pricing_table.csv")
print(f"   Dataset        : ecommerce_pricing.csv")
print(f"   Plots          : {PLOTS_DIR}/")

# ─── INFERENCE: REAL-TIME PRICE RECOMMENDATION ───────────────────────────────
print(f"\n{'─'*62}")
print("  REAL-TIME PRICE RECOMMENDATION EXAMPLE")
print(f"{'─'*62}")

example_context = {
    "log_comp":           np.log(65.0),   # competitor price $65
    "day_of_week":        4,               # Friday
    "month":              12,              # December
    "is_weekend":         0,
    "is_holiday_season":  1,
    "seasonal_factor":    1.30,
}

prod = "Clothing"
meta = pricing_models[prod]
X_ctx = np.array([example_context[c] for c in CONFOUNDERS])

def recommend_price(product, context_arr, low=0.5, high=2.0):
    m   = pricing_models[product]
    bp  = m["base_price"]
    def neg_rev(log_p):
        feat = np.append(context_arr, log_p).reshape(1, -1)
        return -np.exp(log_p) * np.exp(m["model"].predict(feat)[0])
    res = minimize_scalar(neg_rev, bounds=(np.log(bp*low), np.log(bp*high)),
                          method="bounded")
    return round(np.exp(res.x), 2)

rec_price = recommend_price(prod, X_ctx)
print(f"\n  Product        : {prod}")
print(f"  Context        : Friday, December, competitor=$65, holiday season")
print(f"  Base price     : ${pricing_models[prod]['base_price']}")
print(f"  Recommended    : ${rec_price}")
print(f"  DML Elasticity : {pricing_models[prod]['elasticity']:.3f}")
print(f"\n  Interpretation : At elasticity {pricing_models[prod]['elasticity']:.2f},")
print(f"  a 1% price increase → ~{pricing_models[prod]['elasticity']:.2f}% demand change.")
print(f"  During holiday season, demand is elevated — optimal price is higher.")
