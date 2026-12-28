# Retail Demand Forecasting & Price Optimization

Forecasts weekly product sales per store, estimates how sensitive demand is to
price, and recommends the price that maximizes profit within business rules.

**[Open the live dashboard](https://demand-pricing-owvat6fy6ro9w9rz93gqvz.streamlit.app/)**

[![Dashboard](reports/real/figures/15_dashboard.png)](https://demand-pricing-owvat6fy6ro9w9rz93gqvz.streamlit.app/)

To run it yourself, `streamlit run app.py` works straight after installing, with no data download (see [Dashboard](#dashboard)).

**Headline results (real data, held-out weeks):**
- Demand forecast: **27.7% WMAPE**, 35% lower error than the best naive baseline (37% lower in promotion weeks)
- Price elasticity for 54 products, validated on synthetic data with known answers (correlation 0.98)
- Recommended prices: **+16.3% projected profit** (95% range +13.3% to +19.5%), assuming cost = 65% of regular price

## The question it answers
For each product in each store: *how many units will sell next week, and what
price should we charge to make the most profit without breaking pricing rules?*

## Data
dunnhumby **"Breakfast at the Frat"**: 156 weeks of store-level sales for products
in four categories (bag snacks, cold cereal, frozen pizza, oral hygiene), with
shelf price, regular price and promotion flags (feature ad, in-store display,
price cut). See [data/raw/README.md](data/raw/README.md) to download it.

A **synthetic dataset** with the same columns (`--source synthetic`) is used to
test the pipeline. Its true price elasticities are known, so it also checks
whether the models recover the right answer. Synthetic results are never
reported as real results.

## Method
| Step | What | Why |
|---|---|---|
| Cleaning | Complete weekly grid per store × product; missing weeks kept as gaps, not zeros | A missing row may mean "not stocked"; zero-filling would fake demand drops |
| Features | Price, discount, promo flags, holiday/Super Bowl weeks, lags (1, 2, 4, 52), rolling means | Each sales-based feature uses past weeks only (tested) |
| Validation | Last 26 weeks held out; 4-fold walk-forward CV on the rest | Random K-fold would train on the future |
| Metric | WMAPE (+ MAE, RMSE, bias) | Retail standard; robust to low-volume weeks |
| Baselines | Last week, 4-week average, same week last year | ML has to beat these to be worth it |
| Models | Ridge (log target, smearing correction), Random Forest, LightGBM (Poisson) | Linear vs bagging vs boosting |
| Tuning | Optuna, 30 trials, TPE + median pruning, on the 2 latest CV folds | Hold-out never used for any choice |
| Explaining | SHAP values (LightGBM's built-in TreeSHAP) | Which features drive the forecast, and how price acts |
| Elasticity | Log-log OLS per product, store + year fixed effects, ad/display/season controls, clustered SEs, empirical-Bayes shrinkage | An interpretable price effect with a confidence interval |
| Optimization | Markup rule p\* = c·β/(1+β), margin floor, ±20% cap; scipy check | Profit-maximizing price within business rules |
| Backtest | Elasticity from pre-hold-out weeks, applied to hold-out normal weeks, with CI range and cost sensitivity | Honest projection without look-ahead |

## Run it
```bash
python -m venv .venv
.venv\Scripts\activate           # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python -m src.cli prepare   --source real      # or --source synthetic (no download needed)
python -m src.cli eda       --source real
python -m src.cli baselines --source real
python -m src.cli models    --source real      # CV of all models (~4 min)
python -m src.cli tune      --source real --trials 30   # Optuna (~35 min, resumable)
python -m src.cli holdout   --source real      # final score, SHAP, charts, saves model
python -m src.cli elasticity --source real     # price elasticity per product (~2 min)
python -m src.cli pricing    --source real     # recommendations, backtest, cost sensitivity
python -m src.cli elasticity --source synthetic   # validation against known elasticities
python -m pytest
```

## Dashboard
```bash
streamlit run app.py
```
- **Price simulator:** pick a product, move its price, and see projected units, revenue and profit with a 95% range.
- **All recommendations:** the best price for all 54 products, recalculated when you change the assumed cost or the largest allowed price change.
- **Demand forecast:** forecast against actual sales over the hold-out weeks.

It runs on the small result files in `reports/real/`, so it needs neither the dataset nor the trained
model. Weekly sales are shown as an index (100 = average week), not in units.
`python -m src.cli app-data --source real` rebuilds that index after a new `holdout` run.

## Assumptions
The dataset has no product cost, so **unit cost = 65% of the regular price**
(`COST_RATIO` in [src/config.py](src/config.py)). Pricing rules: at least a 10% margin
over cost, and within ±20% of the regular price.

## Project layout
```
app.py           Streamlit dashboard
src/
  config.py      paths, evaluation windows, business assumptions
  data.py        load + clean -> weekly grid
  synthetic.py   synthetic data with known elasticities
  features.py    leakage-safe feature engineering
  evaluate.py    metrics, hold-out split, walk-forward CV
  baselines.py   naive forecasts
  models.py      Ridge, Random Forest, LightGBM (one shared interface)
  tuning.py      Optuna search for LightGBM
  train.py       hold-out evaluation, SHAP, model charts, saves final model
  elasticity.py  log-log regressions, shrinkage, LightGBM-implied elasticity
  pricing.py     optimal price under rules, backtest
  optimize.py    runs elasticity + pricing, writes results and charts
  dashboard.py   calculations behind the dashboard
  eda.py         charts and summary
  plots.py       shared chart style
  cli.py         command line entry point
tests/           leakage, splits, cleaning, metrics, models, pricing math, dashboard
reports/<source>/  charts, CV + hold-out results, tuning trials, elasticities, recommendations
reports/validation/  synthetic-data check of the elasticity model
models/<source>/   final LightGBM model (refit on all weeks)
```

## Data at a glance (real data)
- 524,950 raw rows → 3,706 store × product series (77 stores, 55 products, 156 weeks, Jan 2009 to Jan 2012)
- 203 series with under a year of sales dropped; 7% of weeks are gaps; 24 rows with no price removed
- The data only records weeks with at least one sale, so a gap can mean "sold 0" or "not stocked". Gaps are not used as training targets.
- Median 11 units per store-week, heavily right-skewed

## EDA findings
| Finding | Number | What it means for the model |
|---|---|---|
| Weeks with some promotion | 29% | Promotions are common: the model must know about them |
| Sales lift: price cut only | 1.19× | A price cut alone moves sales less than advertising does |
| Sales lift: feature ad | 2.13× | Ads are the strongest single lever |
| Sales lift: in-store display | 1.54× | |
| Sales lift: ad + display | 3.58× | Effects stack: interactions matter (tree models handle this) |
| Price slope, frozen pizza | −2.28 | Most price-sensitive category |
| Price slope, bag snacks | −0.86 | Least price-sensitive |
| Seasonality | Snacks and pizza peak in late December; cereal dips | Week-of-year and holiday features needed |

Price slopes are a first look only (pooled, no controls). Day 3 estimates elasticity properly.

![Promotion lift](reports/real/figures/03_promotion_lift.png)
![Price vs sales](reports/real/figures/04_price_vs_sales.png)

## Results: demand forecasting
**Tuned LightGBM: 27.7% WMAPE on the 26-week hold-out, 35% lower error than the best baseline (42.5%).**

### Hold-out (last 26 weeks, 85,278 store-weeks, scored once)
| Model | WMAPE | MAE (units) | RMSE | Bias |
|---|---|---|---|---|
| **LightGBM (tuned)** | **27.7%** | 5.08 | 11.6 | −1.3% |
| LightGBM (default) | 28.4% | 5.21 | 11.7 | +0.6% |
| Random forest | 28.8% | 5.29 | 12.2 | +1.2% |
| Same as last week | 42.5% | 7.80 | 21.5 | +0.5% |
| 4-week average | 43.5% | 7.99 | 21.3 | +0.6% |
| Ridge regression | 46.2% | 8.48 | 64.3 | +12.9% |
| Same week last year | 59.1% | 10.84 | 27.2 | +4.7% |

### Walk-forward CV (4 folds × 13 weeks, before the hold-out)
| Model | WMAPE (mean ± sd) |
|---|---|
| LightGBM (tuned) | 28.6% ± 2.0 |
| LightGBM (default) | 29.0% ± 2.3 |
| Random forest | 29.8% ± 1.8 |
| Ridge regression | 42.7% ± 4.5 |
| Same as last week | 46.2% ± 3.6 |

The hold-out score (27.7%) is in line with CV (28.6%), so tuning did not overfit the validation folds.

![Model comparison](reports/real/figures/06_model_comparison.png)

### Where the model wins
| Segment | Same as last week | LightGBM (tuned) | Error reduction |
|---|---|---|---|
| Promotion weeks | 48.6% | 30.6% | 37% |
| Normal weeks | 38.8% | 25.9% | 33% |
| Bag snacks | 29.0% | 22.6% | 22% |
| Cold cereal | 44.7% | 27.7% | 38% |
| Frozen pizza | 52.6% | 32.1% | 39% |
| Oral hygiene | 55.7% | 38.9% | 30% |

Oral hygiene is the hardest category: low weekly volumes make every unit of error count more.

![Promotion vs normal weeks](reports/real/figures/07_promo_vs_normal.png)
![Forecast example](reports/real/figures/08_forecast_example.png)

### What the model learned (SHAP)
Share of the model's total push on predictions, by feature group (5,000 hold-out rows):
**sales history 66%, price 14%, promotion 9%, store/product 9%, calendar 3%.**

![SHAP importance](reports/real/figures/09_shap_importance.png)
![Learned price effect](reports/real/figures/10_shap_price_effect.png)

### Lessons
- **Features beat tuning.** Moving from the best baseline to a default LightGBM on the engineered features cut error from 42.5% to 28.4%; 30 Optuna trials added only another 0.7 points.
- **Ridge lost to the baselines.** A linear model on log(units) gives one price effect for every product, and `exp()` turns unusual inputs into huge forecasts (RMSE 64, bias +13%). Trees learn per-product effects and interactions without that blow-up.
- **Poisson objective.** Optuna chose it over squared error and Tweedie. It also fits the next step: pricing needs *expected* demand (the mean), which a Poisson model estimates, not the median.
- **Tuning details:** TPE sampler, median pruning (6 of 30 trials stopped early), tuned on the 2 most recent CV folds, study stored in SQLite so runs can resume.

## Results: price elasticity
**Median elasticity −1.69: a 10% price rise loses about 15% of units. 54 of 55 products estimated, all with a clearly negative price effect.**

| Category | Median elasticity | Reading |
|---|---|---|
| Frozen pizza | −2.75 | Most price-sensitive: shoppers switch or wait for a deal |
| Cold cereal | −1.64 | |
| Bag snacks | −1.49 | Private-label (PL) and Shurgd pretzels are the least sensitive products (−0.2 to −0.6) |
| Oral hygiene | −1.36 | Least sensitive category |

**Method.** One log-log regression per product: log(units) on log(price), controlling for
feature ads, displays, season and holidays, with store and year fixed effects and
store-clustered standard errors. Estimates are then shrunk toward the category mean
(empirical Bayes), more for noisy products.

**Why the controls matter.** The quick EDA slope for bag snacks was −0.86; with controls
it is −1.49. After separating them from price, ads lift sales 1.36× and displays 1.41×.

**Two checks:**
- **Known answers.** On synthetic data with built-in elasticities, the model's average error is
  0.09 and correlation 0.98, and it recovers the ad and display lifts (1.35× and 1.51×
  vs. true 1.35× and 1.50×). 10 of 12 intervals (83%) contain the truth, a bit under the 95% target, so
  the intervals are slightly too narrow.
- **A second method.** Nudging prices ±10% in the LightGBM forecasting model gives a median
  elasticity of −1.64 and a 0.83 correlation with the regression, from a completely
  different model.

![Elasticity by product](reports/real/figures/11_elasticity_by_product.png)
![Synthetic check](reports/validation/12_synthetic_elasticity_check.png)

## Results: price optimization
**Projected +16.3% profit (range +13.3% to +19.5%) on the hold-out weeks, from regular prices set using earlier data only, assuming cost = 65% of the regular price.**

With constant elasticity β, profit (p − cost) × q(p) peaks at **p\* = cost × β / (1 + β)**
(the markup rule), if β < −1. Rules: margin ≥ 10% over cost, and within ±20% of the current
price. A numeric optimizer (scipy) gives the same answer, which the tests check.

| Recommendation | Products |
|---|---|
| Markup rule (optimum inside the rules) | 16 |
| Raise, capped at +20% | 29 |
| Inelastic (β ≥ −1): raise to the cap | 9 |

Average change: bag snacks +19%, cold cereal +18%, oral hygiene +20%, **frozen pizza +1.6%**
(already priced close to optimal, because demand is so price-sensitive).

### Backtest (hold-out normal weeks, 63,588 store-weeks)
| Category | Units | Revenue | Profit (95% range) |
|---|---|---|---|
| Bag snacks | −16.6% | −2.6% | **+27.3%** (+22.9 to +32.0) |
| Cold cereal | −22.4% | −8.3% | **+17.9%** (+14.4 to +21.5) |
| Frozen pizza | −4.9% | −2.5% | **+0.3%** (+0.1 to +0.6) |
| Oral hygiene | −21.8% | −7.5% | **+21.1%** (+17.3 to +25.0) |
| **All** | **−18.7%** | **−6.0%** | **+16.3%** (+13.3 to +19.5) |

Fewer units and less revenue, but more profit: each unit sold earns more margin.

![Backtest](reports/real/figures/14_pricing_backtest.png)
![Profit curve](reports/real/figures/13_profit_curve_example.png)

The profit curve is flat near the top. In the example, a 17% price rise adds only 4.5%
profit, while a 20% cut would lose about 30%: underpricing costs far more than overpricing.

### Sensitivity to the cost assumption
The dataset has no costs, so the answer depends on the assumed cost ratio:

| Cost / regular price | Raised | Cut | Avg price change | Profit | Units |
|---|---|---|---|---|---|
| 50% | 31 | 23 | +3.7% | +9.7% | +1.6% |
| 60% | 39 | 15 | +11.5% | +12.4% | −14.2% |
| **65% (used)** | 50 | 4 | +14.6% | +16.3% | −18.7% |
| 70% | 54 | 0 | +17.2% | +22.5% | −21.7% |
| 80% | 54 | 0 | +20.0% | +46.4% | −24.3% |

The higher the cost, the more the optimizer raises prices, and the more it matters.

### Limitations (what I'd tell a pricing manager)
- **Projected, not observed.** The backtest applies the estimated elasticity to real weeks; nothing was actually sold at those prices. The real test is an A/B test: randomly assign stores to new vs. current prices for a few weeks.
- **Elasticity comes mostly from temporary price cuts.** Shoppers react differently to a one-week deal (stock up, switch brands) than to a permanent price change.
- **29 products hit the +20% cap.** The model would go further, beyond any regular price it has seen; the guardrail stops it extrapolating.
- **Own-price only.** No cannibalization between products, no competitor reaction, no lost store visits from shoppers who leave.
- **Volume falls 19%.** A retailer that cares about market share or traffic would add a volume constraint.
- **Costs are assumed.** With real unit costs, the same code gives real recommendations.
