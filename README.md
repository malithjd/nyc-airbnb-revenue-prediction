<!--# NYC Airbnb Revenue Prediction -->

**Predicting annual Airbnb revenue across NYC neighborhoods using machine learning — and uncovering where the real investment opportunities are.**

> 📝 Full write-up: [Everyone's Wrong About Airbnb Hotspots](https://malithj.substack.com/p/everyones-wrong-about-airbnb-hotspots)

---

## Overview

Most Airbnb analysis focuses on nightly price. That's the wrong metric. A $300/night listing that sits empty 200 nights a year makes less money than a $150/night listing booked solid. **Revenue** — the product of price, demand, occupancy, and availability — is what actually matters.

This project frames Airbnb investment analysis as a regression problem: predict `estimated_revenue_l365d` (annual revenue over the last 365 days) using structural, geographic, and market engagement features from 36,000+ real NYC listings. The model's prediction errors are then used to classify neighborhoods into **Hot Zones** (undervalued), **Hidden Zones** (overvalued), and **Neutral** — turning a predictive model into an investment signal.

## Dataset

[Inside Airbnb](http://insideairbnb.com/get-the-data/) — New York City, October 2025 release.

**Key features used:** price, room type, bedrooms, bathrooms, accommodates, neighbourhood, number of reviews, reviews per month, minimum nights, availability windows, and calculated host listing count.

## Model Selection

Four gradient-boosted / ensemble models were benchmarked across multiple configurations (full data vs. non-zero revenue, raw vs. log-transformed targets):

| Model | R² | MAE | RMSE |
|---|---|---|---|
| **CatBoost (winner)** | **0.789** | **$9,065** | **$13,751** |
| Random Forest | 0.783 | $9,023 | $13,968 |
| XGBoost | 0.761 | $9,584 | $14,639 |
| Histogram Gradient Boosting | 0.761 | $9,433 | $14,653 |

> All results on non-zero revenue listings with raw target. Final held-out test performance: **R² = 0.75, MAE ≈ $9,600**.

**Why CatBoost?** It handles categorical features natively (neighborhood names, room types) without one-hot encoding and uses ordered boosting to reduce target leakage — critical in a dataset where "East Village" and "Brownsville" carry fundamentally different demand signals.

## Key Findings

### 1. What Drives Revenue

SHAP analysis reveals a two-stage mechanism most investors miss:

![SHAP Feature Importance](https://substackcdn.com/image/fetch/w_1456,c_limit,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2F39208cf0-479d-4cb4-bd09-57cb9f4a751a_1634x1172.png)
*SHAP feature importance for the CatBoost revenue model.*

- **Stage 1 — Price sets the ceiling.** The price-revenue relationship is strong below ~$500/night but plateaus and scatters above it.
- **Stage 2 — Reviews validate the price.** At the same price point, listings with more reviews consistently show higher SHAP values. Reviews are a signal of *market validation*, not just quality.

![Price × Reviews Interaction](https://substackcdn.com/image/fetch/w_1456,c_limit,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2F41ffbb6e-da27-4d01-bd22-52b523b7e25e_1634x1056.png)
*Price × Reviews interaction. At the same price, higher review counts push SHAP values up.*

### 2. Spatial Error Analysis

Prediction errors aren't random — they're spatially structured and reveal hidden market dynamics.

![Prediction Errors Map](https://substackcdn.com/image/fetch/w_1456,c_limit,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2F2c23d61a-9487-4cbe-a8fd-6ab73b1fd375_1634x1388.png)
*Prediction errors (Predicted − Actual) for top 25% highest-magnitude errors. Blue = underestimation (Hot). Red = overestimation (Hidden).*

- **Central Manhattan clusters blue** — the model underestimates revenue due to micro-location advantages (landmarks, transit, nightlife) not captured by listing features.
- **Peripheral neighborhoods cluster red** — features look promising on paper, but lower occupancy and seasonal demand drag actual revenue below predictions.

### 3. Zone Classification

Neighborhoods are classified using two combined signals: **mean percentage error** (systematic over/under-prediction) and **SHAP strength** (model confidence). A neighborhood is labeled only when error exceeds 15% *and* SHAP strength is above the 60th percentile.

![SHAP Strength vs. Prediction Error](https://substackcdn.com/image/fetch/w_1456,c_limit,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2F3a89d2f1-54e2-411f-b904-f9fa50b3cda1_1410x912.png)

![Zone Distribution](https://substackcdn.com/image/fetch/w_1456,c_limit,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2F91857a51-cb47-44d4-87aa-1faa2ad4ab28_1200x540.png)

![Revenue Comparison by Zone](https://substackcdn.com/image/fetch/w_1456,c_limit,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2Fd96aee93-86a0-461f-bbf3-5cc69a3c6cbf_2550x754.png)
*Zone distribution and revenue comparison across Hot, Hidden, and Neutral neighborhoods.*

**~94%** of neighborhoods fall in the Neutral zone. The remaining ~6% split between Hot and Hidden — that's where the investment signal lives.

#### Hot Zones (revenue > predicted)

| Neighborhood | Error | Why |
|---|---|---|
| City Island | −26% | Niche maritime tourism, "Nantucket of the Bronx" |
| Morris Heights | −25% | Low rental costs create attractive cost-to-revenue spreads |
| St. George | −21% | $400M+ waterfront redevelopment, new NYC Ferry route |

#### Hidden Zones (revenue < predicted)

| Neighborhood | Error | Why |
|---|---|---|
| Port Richmond | +140% | Near-zero short-term rental demand despite decent features |
| New Brighton | +29% | Reasonable listings but insufficient tourist demand |
| Soundview | +16% | Emerging area that hasn't crossed the STR booking threshold |

## Repo Contents

```
├── Project_Notebook.ipynb                        # Full analysis notebook (EDA → modeling → SHAP → zone classification)
├── Project_Report_Malith_Jayasinghelage_Don.pdf  # Detailed project report
└── README.md
```

## Tech Stack

- **Python** — pandas, NumPy, scikit-learn
- **CatBoost** / XGBoost / Random Forest / HistGradientBoosting
- **SHAP** — model interpretability and feature interaction analysis
- **Folium / Matplotlib / Seaborn** — geographic and statistical visualization

## Future Work (Phase 2)

- Apply clustering techniques (DBSCAN, K-means) to validate and refine zone boundaries
- Incorporate seasonality and event-driven demand signals
- Distinguish persistent market inefficiencies from transient effects

## Author

**Malith Jayasinghe** — Data scientist focused on real-world applications of machine learning to urban markets and investment strategy.

## License

This project uses publicly available data from [Inside Airbnb](http://insideairbnb.com/). Please review their data policies before use.
