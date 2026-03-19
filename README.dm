# 💰 Dynamic Pricing Simulator — E-Commerce

An end-to-end demand modelling framework for optimising real-time pricing using Causal ML (Double ML) to separate true price elasticity from seasonal and competitor confounding effects.

---

## 🎯 Objective

Most pricing models suffer from **confounding bias** — when prices are correlated with external factors (seasonality, competitor prices), naive regression overestimates price elasticity. This project uses **Double ML** to isolate the true causal effect of price on demand, then finds the revenue-maximising price per product.

---

## 📊 Dataset

Synthetic e-commerce transaction data generated to mirror real retail dynamics:

- **4,380 daily records** across 6 product categories
- **2 years** of data (2022–2023)
- **$29M+** in simulated revenue

| Feature | Description |
|---------|-------------|
| `price` | Daily product price |
| `demand` | Units sold |
| `competitor_price` | Competing retailer's price (confounder) |
| `seasonal_factor` | Day-of-week, month, holiday effects |
| `revenue` | `price × demand` |

**Product categories:** Electronics · Clothing · Home & Garden · Sports · Books · Beauty

---

## 🏗️ Project Structure

```
dynamic-pricing/
│
├── dynamic_pricing.py          # Full pipeline (run this)
├── ecommerce_pricing.csv       # Generated dataset
├── optimal_pricing_table.csv   # Final price recommendations
├── pricing_model.pkl           # Saved demand models
│
└── plots_pricing/
    ├── 01_eda.png              # Exploratory analysis dashboard
    ├── 02_elasticity.png       # OLS vs Double ML elasticity comparison
    ├── 03_revenue_curves.png   # Revenue curves per product
    └── 04_uplift_summary.png   # Revenue uplift bar chart
```

---

## ⚙️ Setup

**1. Clone the repo**
```bash
git clone https://github.com/YOUR_USERNAME/dynamic-pricing.git
cd dynamic-pricing
```

**2. Create a virtual environment**
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows
source .venv/bin/activate          # Mac/Linux
```

**3. Install dependencies**
```bash
pip install scikit-learn lightgbm pandas numpy matplotlib seaborn joblib scipy
```

**4. Run the pipeline**
```bash
python dynamic_pricing.py
```

---

## 🧠 Methodology

### The Problem with Naive OLS

A standard regression of `log(demand) ~ log(price)` produces **biased elasticity estimates** because price is correlated with confounders — when demand is high (holiday season), retailers raise prices. OLS cannot distinguish the price effect from the seasonal effect.

### Double ML (Chernozhukov et al., 2018)

Double ML removes confounding in 3 steps:

```
Step 1 — Residualise price:   P̃ = log(P) - E[log(P) | X]
Step 2 — Residualise demand:  D̃ = log(D) - E[log(D) | X]
Step 3 — OLS on residuals:    D̃ = θ · P̃   →  θ = true elasticity
```

Where **X** = competitor price, seasonality, day-of-week, month. Steps 1 & 2 use Gradient Boosting with 5-fold cross-fitting to avoid overfitting bias.

### Optimal Pricing

Revenue is maximised numerically per product using `scipy.optimize.minimize_scalar` on the learned demand curve:

```
R(P) = P · exp(θ · log(P) + f(X))
P*   = argmax R(P)
```

---

## 📈 Results

| Product | Current Price | Optimal Price | Revenue Uplift |
|---------|--------------|---------------|----------------|
| Beauty | $39.53 | $31.64 | **+46.9%** |
| Clothing | $59.44 | $50.39 | **+29.8%** |
| Sports | $80.15 | $67.08 | **+33.6%** |
| Electronics | $302.79 | $250.12 | **+22.9%** |
| Home & Garden | $89.74 | $75.64 | **+6.9%** |
| Books | $19.35 | $18.95 | **+4.0%** |

**Average revenue uplift: +24.0%**

### Elasticity Estimation Accuracy

Double ML consistently outperformed naive OLS — significantly reducing bias across all product categories by removing the influence of competitor pricing and seasonal confounders.

---

## 🔁 Real-Time Inference

```python
import joblib
import numpy as np

artifact = joblib.load("pricing_model.pkl")
pricing_models = artifact["pricing_models"]
CONFOUNDERS    = artifact["confounders"]

context = {
    "log_comp":           np.log(65.0),  # competitor price
    "day_of_week":        4,              # Friday
    "month":              12,             # December
    "is_weekend":         0,
    "is_holiday_season":  1,
    "seasonal_factor":    1.30,
}

from scipy.optimize import minimize_scalar

def recommend_price(product, context_dict):
    m   = pricing_models[product]
    bp  = m["base_price"]
    ctx = np.array([context_dict[c] for c in CONFOUNDERS])
    def neg_rev(log_p):
        feat = np.append(ctx, log_p).reshape(1, -1)
        return -np.exp(log_p) * np.exp(m["model"].predict(feat)[0])
    res = minimize_scalar(neg_rev, bounds=(np.log(bp*0.5), np.log(bp*2.0)),
                          method="bounded")
    return round(np.exp(res.x), 2)

print(recommend_price("Clothing", context))  # → $50.39
```

---

## 🛣️ Next Steps

- [ ] Add Bayesian uncertainty estimates around optimal prices
- [ ] Multi-product demand interaction effects (substitutes & complements)
- [ ] Deploy as FastAPI pricing microservice
- [ ] A/B testing framework to validate recommendations in production
- [ ] Real-time competitor price scraping pipeline

---

## 📚 References

- Chernozhukov, V. et al. (2018). *Double/Debiased Machine Learning for Treatment and Structural Parameters*. The Econometrics Journal.
- EconML library — Microsoft Research

---

## 👤 Author

**Fatima Ezzahraa El Madini** — Data Analyst & Scientist  

---

## 📄 License

MIT License — free to use, modify, and distribute.