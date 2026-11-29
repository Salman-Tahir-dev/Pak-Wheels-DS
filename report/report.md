# PakWheels Used Car Price Prediction — Regression Report (CS4048 Data Science)

## 1. Project Title & Research Questions

**Title:** Predicting Used Car Asking Prices on PakWheels Using Leakage-Free Regression Pipelines

**Research Questions:**
1. How accurately can we predict PakWheels used car asking prices (in PKR) from vehicle specifications, equipment flags, and seller description text?
2. How much predictive power is gained by progressing from a naive median baseline and single-variable linear regression (`car_age`) to regularized linear models (`RidgeCV`, `LassoCV`) and non-linear tree ensembles (`RandomForestRegressor`, `GradientBoostingRegressor`)?
3. Which vehicle attributes are the strongest price drivers, and how does prediction error (MAPE) vary across body types, makes, and vehicle age buckets?

---

## 2. Data Cleaning & Feature Engineering Summary

- **Raw Dataset:** `data/pakwheels.csv` — **89,956 rows × 16 columns** (scraped PakWheels listings, `ad_last_updated` centered around Oct 2022).
- **Target Parsing (`price` → `price_num`, `log_price`):**
  - Parsed `"PKR X lacs"` (`× 1e5`) and `"PKR X crore"` (`× 1e7`) with `try/except` handling for non-numeric listings (e.g., `"Call for price"`).
  - Applied `log_price = np.log1p(price_num)` to stabilize right-skewed variance.
- **Numeric & Temporal Parsing:**
  - `mileage_num`: stripped `"km"` and commas.
  - `engine_num`: stripped `"cc"` (non-cc entries such as `"kWh"` EVs set to `NaN`); corrected `100 cc` typo → `1000 cc`.
  - `model_year`: recovered missing years from `title` via regex (`1950–2025`), then computed `car_age = 2022 - model_year_clean`.
- **Categorical Normalization & Text Extraction:**
  - `assembly_clean`: standardized `"Imported Cars"` → `"Imported"`.
  - `registered_in_clean`: title-cased registration cities/provinces.
  - `make`: regex-extracted against 15 target brands (`Honda`, `Toyota`, `Suzuki`, `Kia`, `Mitsubishi`, `Nissan`, `Ford`, `Lexus`, `Mercedes`, `Daihatsu`, `Changan`, `FAW`, `Haval`, `Adam`, `Alfa Romeo`), defaulting to `"Other"`.
  - `car_features`: extracted `num_features` (item count) and 10 binary `has_*` equipment flags.
  - `description`: extracted 7 binary `flag_*` condition/seller-intent indicators.
- **Outlier Handling & Row Counts:**
  - Initial rows: **89,956**
  - Fake-zero mileage (`car_age > 5` and `mileage_num < 100`): **2,596 rows** masked to `NaN` (median-imputed later).
  - Missing `price_num` (`"Call for price"` / NaN): **1,407 rows** removed.
  - `log_price` IQR filter (`[12.312, 16.763]`): **1,149 rows** removed.
  - **Final cleaned dataset:** **87,400 rows × 43 columns** (split 80/20 with `random_state=42` into 69,920 train / 17,480 test; `ColumnTransformer` fit on `X_train` only).

---

## 3. Model Comparison & 5-Fold Cross-Validation

### 3.1 Holdout Test Set Progression (20% Test Split)

| Model | Test $R^2$ (log) | Test MAE (PKR) | Test RMSE (PKR) | Test MAPE (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.9562** | **265,283** | **623,902** | **10.86%** |
| Gradient Boosting | 0.9485 | 329,471 | 721,170 | 12.54% |
| Decision Tree | 0.9224 | 405,831 | 846,663 | 15.72% |
| RidgeCV | 0.9012 | 499,244 | 1,286,534 | 18.54% |
| Multiple Linear | 0.9012 | 499,283 | 1,280,230 | 18.53% |
| LassoCV | 0.8963 | 507,739 | 1,511,748 | 19.26% |
| Simple Linear (`car_age`) | 0.4270 | 1,221,219 | 2,179,920 | 50.03% |
| Baseline (Median) | -0.0044 | 1,594,744 | 2,529,898 | 86.05% |

### 3.2 5-Fold Cross-Validation Summary (on `X_train_pre`)

| Model | CV $R^2$ (Mean ± Std) | CV MAPE (Mean ± Std) |
| :--- | :---: | :---: |
| **Random Forest** | **0.9581 ± 0.0019** | **10.68% ± 0.20%** |
| Gradient Boosting | 0.9503 ± 0.0010 | 12.32% ± 0.08% |
| Ridge | 0.9022 ± 0.0028 | 18.20% ± 0.40% |

---

## 4. Top 5 Feature Importances (Final Model: Random Forest)

| Rank | Feature | Relative Importance |
| :---: | :--- | :---: |
| 1 | `num_features` | 0.4479 |
| 2 | `car_age` | 0.2170 |
| 3 | `engine_num` | 0.1362 |
| 4 | `has_cruise_control` | 0.0854 |
| 5 | `has_power_steering` | 0.0234 |

---

## 5. Segment Error Analysis (Test Set MAPE)

### 5.1 By Car Age Bucket

| Car Age Bucket | Test Count | MAPE (%) |
| :--- | :---: | :---: |
| `0-3` years | 4,775 | 7.08% |
| `4-7` years | 3,571 | 9.03% |
| `8-12` years | 3,216 | 10.37% |
| `13-20` years | 3,977 | 12.31% |
| `20+` years | 1,941 | 21.40% |

### 5.2 By Top 10 Makes (by Test Count)

| Make | Test Count | MAPE (%) |
| :--- | :---: | :---: |
| Toyota | 5,618 | 10.54% |
| Suzuki | 5,268 | 10.35% |
| Honda | 3,397 | 9.15% |
| Other | 955 | 17.41% |
| Daihatsu | 621 | 12.63% |
| Kia | 517 | 7.67% |
| Nissan | 344 | 17.21% |
| Changan | 272 | 7.07% |
| Mitsubishi | 250 | 18.21% |
| Mercedes | 142 | 18.80% |

### 5.3 By Top 6 Body Types (by Test Count)

| Body Type | Test Count | MAPE (%) |
| :--- | :---: | :---: |
| Sedan | 6,823 | 10.05% |
| Hatchback | 5,938 | 8.79% |
| Unknown | 1,649 | 21.64% |
| SUV | 1,133 | 10.39% |
| Mini Van | 346 | 13.31% |
| Crossover | 334 | 10.23% |

---

## 6. Final Model Summary, Demo Predictions & Limitations

- **Selected Final Model:** `RandomForestRegressor(n_estimators=300, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1)`
- **Selection Rationale:** Random Forest achieved higher CV $R^2$ (`0.9581` vs. `0.9503`) and lower test MAPE (`10.86%` vs. `12.54%`) than Gradient Boosting.
- **Why not Linear Regression?** Linear/Ridge/Lasso models assume additive linear effects on `log_price` and cannot capture non-linear depreciation curves or feature interactions (e.g., `make × car_age × engine_num`), capping them around $R^2 \approx 0.901$ and MAPE $\approx 18.5\%$.
- **Why not XGBoost?** Native scikit-learn ensembles (`RandomForestRegressor`, `GradientBoostingRegressor`) achieve $R^2 = 0.9562$ without external C++/XGBoost dependencies, keeping the pipeline lightweight and reproducible.
- **Demo Predictions (`outputs/predictions/demo_predictions.csv`):**
  - **2019 Honda Civic Oriel 1.8 CVT (45,000 km, Automatic, Sedan):** **PKR 4,386,230** (43.86 lacs)
  - **2015 Suzuki Mehran VXR (85,000 km, Manual, Hatchback):** **PKR 801,756** (8.02 lacs)
  - **2013 Toyota Fortuner 2.7 VVTi (110,000 km, Automatic, SUV):** **PKR 5,420,637** (54.21 lacs)
- **Key Limitations:**
  1. **Asking vs. Transaction Price:** PakWheels listings reflect seller asking prices rather than final negotiated sale prices.
  2. **Category Sparsity:** Rare makes (`Mercedes`, `Mitsubishi`, `Other`), `Unknown` body types, and `20+` year-old vehicles have smaller sample sizes and higher variance, resulting in higher MAPE (17–22%).
  3. **Seller-Dependent Text Flags:** `description` flags rely on seller phrasing rather than verified mechanical inspection.
  4. **Static Time Window:** `ad_last_updated` dates cluster around October 2022, so macroeconomic inflation and PKR exchange-rate shifts are not captured.

