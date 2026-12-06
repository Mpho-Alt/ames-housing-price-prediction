# Ames Housing Price Prediction — End-to-End Machine Learning Project

## Introduction

This project is an end-to-end supervised machine learning pipeline built to predict residential property sale prices (`SalePrice`) in Ames, Iowa. Real estate valuation is driven by a complex mix of tangible and intangible factors, and the Ames Housing dataset captures this richness across **2,930 property sales and 81 variables**,panning physical dimensions (lot frontage, living area, basement and garage square footage), structural quality and condition ratings, dwelling types and architectural styles, neighborhood locations across Ames city limits, property amenities (fireplaces, pools, porches, central air), and transaction conditions.

The objective of this project is twofold:
1. Build a disciplined, leak-free predictive model capable of accurately estimating residential house prices on unseen data.
2. Reveal how regularized linear modeling handles high-dimensional real estate data by separating genuine value drivers from noisy or redundant features.

This is my **first complete machine learning project**, organized into three modular Jupyter notebooks covering data preparation, feature encoding, and model training/evaluation.

## Project Structure

| File | Description |
| :--- | :--- |
| `01_data_cleaning.ipynb` | Exploratory data analysis, outlier removal, and domain-driven missing-value imputation |
| `02_data_encoding.ipynb` | Data type corrections and one-hot encoding of nominal categorical features |
| `03_modeling_and_evaluation.ipynb` | Train/test split, feature scaling, cross-validation, hyperparameter tuning, residual analysis, and pipeline serialization |
| `Ames_Housing_Data.csv` | Raw dataset (2,930 rows, 81 columns) |
| `Ames_Housing_Feature_Description.txt` | Official feature dictionary detailing all housing attributes |
| `final_ames_lasso_pipeline.joblib` | Serialized production pipeline (`StandardScaler` + tuned `Lasso` model) |


## My Journey: From Econometrics to Machine Learning

Coming from an **econometrics background**, I was initially accustomed to tools like Excel and EViews, where the primary goal is **statistical inference**—estimating unbiased coefficients, running t-tests and F-tests, and evaluating in-sample . Transitioning to **predictive machine learning** in Python required a deliberate shift in mindset:

* **Inference vs. Generalization:** Learning to intentionally introduce a small amount of bias through regularization (`Ridge`, `Lasso`, `ElasticNet`),essentially a constrained optimization problem,to reduce variance and improve out-of-sample forecasting accuracy.
* **Hands-On Debugging & Persistence:** As my first full ML build, I worked through practical real-world hurdles along the way: handling pandas CSV parsing quirks (preventing `'None'` strings from silently reverting to `NaN` on reload), avoiding data leakage during feature scaling, interpreting scikit-learn's negative error scoring conventions, and optimizing `GridSearchCV` runtimes.
* **Iterative Problem-Solving:** Rather than settling for the first output, I noticed my initial `ElasticNet` grid search hit its upper boundary (`alpha=100`, `l1_ratio=1.0`), expanded the search into a targeted `Lasso` grid, and converged on a stronger optimum at `alpha=200`.

This repository reflects my current stage as an econometrics student actively building strong, disciplined machine learning and Python engineering habits.

## Methodology

### 1. Data Preparation & Feature Engineering (`01_data_cleaning.ipynb`)
* **Outlier Removal:** Identified and removed 3 extreme anomalies (`Gr Liv Area > 4000` sq ft with `SalePrice < $300,000`) via scatter plots against `SalePrice`.
* **Index Management:** Set `PID` (unique parcel identifier) as the DataFrame index so it is excluded from predictive modeling.
* **Domain-Driven Missing Data Handling:**
  * Dropped negligible missing rows (`< 1%` missing in `Electrical` and `Garage Cars`).
  * Filled structural `NaN` values with `'None'` (categorical) or `0` (numerical) where missingness indicated the absence of a feature (e.g., no garage, no basement, no fireplace, no pool).
  * Imputed missing `Lot Frontage` values using neighborhood-level averages to preserve local geographic context.

### 2. Data Encoding (`02_data_encoding.ipynb`)
* Loaded the cleaned dataset while preserving `'None'` categories as valid text strings.
* Converted `MS SubClass` from integer to string, as its numeric codes represent nominal dwelling types (e.g., 1-story, 2-story, duplex, split-level) rather than a continuous scale.
* Applied one-hot encoding with `drop_first=True` to avoid the dummy variable trap (perfect multicollinearity), producing a clean modeling matrix of **2,925 rows and 273 features**.

### 3. Modeling, Tuning & Evaluation (`03_modeling_and_evaluation.ipynb`)
Followed a strict **5-step machine learning workflow**:
1. **Train/Test Split:** Locked away 20% of the data (`585` homes) as an untouched final holdout test set.
2. **Feature Scaling:** Fitted `StandardScaler` strictly on the training set and applied the transformation to the test set to prevent data leakage.
3. **Baseline Model:** Evaluated an unregularized `LinearRegression` model using 5-fold cross-validation on the training set to establish a benchmark RMSE.
4. **Hyperparameter Tuning:** Ran 5-fold `GridSearchCV` with `ElasticNet` to determine the optimal L1/L2 penalty mix. The search selected `l1_ratio = 1.0` (100% Lasso) at the upper grid boundary (`alpha = 100`), prompting a focused `Lasso` grid search that converged cleanly at **`alpha = 200`**.
5. **Final Evaluation & Deployment:** Evaluated the winning model **once** on the held-out test set, inspected the residual scatter plot, and retrained a consolidated `Pipeline` (`StandardScaler` + `Lasso`) on 100% of the dataset before exporting via `joblib`.

## Results

| Model | Hyperparameters | 5-Fold CV RMSE | Final Test RMSE |
| :--- | :--- | :---: | :---: |
| **Linear Regression (Baseline)** | Default | `$23,491.32` | — |
| **Tuned Lasso Regression (Winner)** | `alpha=200`, `max_iter=10000` | **`$22,840.18`** | **`$22,191.98`** |

* **Improvement Over Baseline:** L1 regularization reduced 5-fold CV RMSE by **`$651.14` (~2.77%)** compared to plain OLS by shrinking noisy dummy variables to zero.
* **Strong Generalization:** The final unseen test RMSE (`$22,191.98`) closely tracks the CV RMSE (`$22,840.18`), confirming a leak-free pipeline with no overfitting.
* **Residual Diagnostics:** Residuals are well-centered around zero across typical residential homes (`$100k–$350k`), with mild underprediction on luxury properties (`$450k+`) driven by the right-skewed distribution of `SalePrice`.

---

## Tech Stack & Libraries

* **Language:** Python 3.11
* **Data Manipulation:** `pandas`, `numpy`
* **Data Visualization:** `matplotlib`, `seaborn`
* **Machine Learning:** `scikit-learn` (Train/Test Split, StandardScaler, LinearRegression, ElasticNet, Lasso, Cross-Validation, GridSearchCV, Pipeline, Evaluation Metrics)
* **Model Serialization:** `joblib`

---

## Future Improvements

* **Target Log-Transformation:** Training on log-transformed `SalePrice` to correct right-skewness, flatten luxury-home residuals, and further lower RMSE.
* **Non-Linear Benchmarking:** Comparing this linear baseline against tree-based ensembles such as Random Forest, Gradient Boosting, or XGBoost.
* **End-to-End Scikit-Learn Preprocessing:** Integrating missing-value imputation and one-hot encoding directly into a `ColumnTransformer` inside the final `Pipeline` for seamless inference on raw data.


## Conclusion

The final tuned `Lasso` model (`alpha=200`) demonstrates that a disciplined, leak-free linear modeling pipeline can predict Ames residential housing prices within an average error of **`$22,191.98`** on unseen data. Because `ElasticNet` converged on a 100% L1 penalty (`l1_ratio=1.0`), the data revealed that automatic feature selection is essential when working with 273 encoded real estate features—allowing the model to discard noisy categorical indicators while retaining core pricing drivers like overall build quality, living area, and neighborhood. While the model performs reliably across the core residential market (`$100k–$350k`), residual analysis clearly identifies luxury-home underprediction as the primary limitation, establishing a clear direction for future log-transformed and non-linear iterations.
