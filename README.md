# Samosa Demand Forecasting

Forecasting next-day samosa sales for a food business in Mumbai from daily sales history, promotions, discounts, festival dates and temperature. The work compares simple baselines with Ridge, Random Forest and XGBoost under leak-free, walk-forward validation.

![Daily sales](reports/figures/01_daily_sales.png)

## Business problem

Samosas are made fresh each morning. If the kitchen makes too many, the extra is wasted at the end of the day. If it makes too few, it misses sales during peak hours. The goal is a reliable next-day quantity the kitchen can plan production around.

In production at my company, I run the same approach for our top products, with one model per product. Those forecasts help cut daily wastage and save roughly **₹3 lakh a month**. This repo is a cleaned-up, shareable version of that work for one product.

## Data

- About one year of daily data (Dec 2025 – Dec 2026), one row per day: `data/samosa_daily_sales_scaled.csv`
- **All numeric columns are min-max scaled to 0–1** to keep real sales volumes confidential. Tree models are unaffected by this. I report model quality as skill against baselines, which doesn't depend on scale.
- Inputs: promotions and discounts active that day, number of festivals, and recorded average temperature in Mumbai.

Column definitions are in [`data/README.md`](data/README.md).

## Approach

1. **EDA.** Trend, weekly cycle, autocorrelation, and the effect of promotions, festivals and temperature *after removing the weekday effect*, so weekend promos don't get credit for weekend demand.
2. **Leakage audit.** My first version used pre-computed rolling features. I tested how each was built and found that a feature built with a centered or "including today" window has already seen the value it predicts. I then rebuilt every history feature from raw sales under one rule: **a feature for day t only uses sales up to day t−1.** A unit test enforces this.
3. **Features.** Lags 1/2/3/7/14, 7- and 14-day rolling means, rolling std, EWM, calendar features, plus promotion and festival flags. I added *festival tomorrow* and *festival in the next 3 days* because demand builds before the festival itself. The festival calendar is known in advance, so these are legitimate.
4. **Validation.** The last 6 weeks are an untouched holdout. Model selection and tuning use expanding-window walk-forward CV (4 folds × 4 weeks) on the data before it. No shuffling.
5. **Models.** Baselines (yesterday, same day last week, 7-day average), Ridge, Random Forest and XGBoost, plus small tuning grids for the tree models.
6. **Evaluation.** MAE, RMSE, **bias** (over-forecasting = waste risk), and **skill** = 1 − MAE(model) / MAE(baseline). I don't use MAPE: on scaled data the slowest day is 0, so percentage errors explode.
7. **Diagnostics.** Error by weekday and by day type (festival, run-up, normal), the worst-missed days, and permutation importance on the holdout.

![Validation design](reports/figures/05_validation_design.png)

## Results

| Model | Holdout MAE | Skill vs. "yesterday" | Skill vs. "same day last week" |
|---|---|---|---|
| Naive (yesterday) | TBD | 0% | TBD |
| Seasonal naive (same day last week) | TBD | TBD | 0% |
| **Chosen model (selected on CV)** | TBD | TBD | TBD |

<!-- Fill this table from section 7 / section 11 of the notebook after running it on the real data. -->

![Holdout forecast](reports/figures/07_holdout_forecast.png)

**Key findings**

- Leak-free features give lower but honest scores. With the original leaky rolling features, CV error looked better than anything achievable in production (notebook section 3).
- Festivals lift sales on the day *and* in the days before it. The run-up features capture part of this.
- <!-- add 1–2 findings from the error analysis and feature importance after running on the real data -->


![Feature importance](reports/figures/09_feature_importance.png)

## Project structure

```
samosa-sales-forecasting/
│── samosa_daily_sales_scaled.csv   # scaled daily data
│── samosa_demand_forecasting.ipynb # full analysis
├── requirements.txt
└── README.md
```

## How to run

```bash
git clone https://github.com/BabluKumarJha/samosa-sales-forecasting.git
cd samosa-sales-forecasting
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

pytest                          # run the tests
jupyter notebook notebooks/samosa_demand_forecasting.ipynb
```

## Limitations

- Less than one year of history, so yearly events like Diwali are seen once at most.
- `avg_temp` is the recorded temperature. In live use, tomorrow's value would be a weather forecast, so real-world error will be slightly higher.
- One product at one location. Errors are in scaled units, not pieces.

## Next steps

- **Quantile forecasts**, so production targets reflect the real cost of waste vs. a stock-out instead of the average.
- Use the weather forecast as an input, and retrain weekly with monitoring of rolling MAE and bias.
- Add a second year of data to learn yearly and festival seasonality properly.
- Run the same pipeline across products.

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · Matplotlib · pytest

## Author

**Bablu Kumar Jha**, Data Scientist · [GitHub](https://github.com/BabluKumarJha)
