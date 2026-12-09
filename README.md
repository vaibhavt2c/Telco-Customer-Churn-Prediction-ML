Problem Statement
Telecommunications providers face high revenue loss from customer churn—the rate at which subscribers cancel their service. Because acquiring a new customer costs significantly more than retaining an existing one, reacting after a customer cancels is ineffective.
Dataset [Url](https://data.mendeley.com/datasets/phsxg9ssrf/1)
Using the IBM Telco Customer Churn dataset (7,043 subscribers across 21 demographic, account, financial, and service features), this project aims to build an explainable machine learning system that predicts the probability of a customer churning within the next month and identifies the primary drivers behind attrition, enabling retention teams to intervene proactively with targeted offers.
# Telco Customer Churn Prediction — Project Roadmap

This roadmap breaks down the entire **Telco Customer Churn Prediction** project from initial setup to advanced machine learning engineering and deployment. Each phase builds directly on the previous one, using checklists so we can track progress as we build.

## Phase 1: Project Setup

**Goal:** Establish a clean, reproducible workspace and organize the repository before writing any ML code.

* [ ] **Step 1.1 — Initialize Repository:** Create the GitHub repository (`Telco-Customer-Churn-Prediction-ML`) and clone it locally.
* [ ] **Step 1.2 — Folder Structure:** Set up standard directories (`data/raw/`, `notebooks/`, `src/`, `app/`, `models/`).
* [ ] **Step 1.3 — Virtual Environment:** Create and activate an isolated Python environment (`.venv`).
* [ ] **Step 1.4 — Dependencies:** Create `requirements.txt` and install core libraries (`pandas`, `numpy`, `scikit-learn`, `xgboost`, `shap`, `matplotlib`, `seaborn`, `joblib`, `streamlit`).
* [ ] **Step 1.5 — Dataset Placement:** Place `IBM_Telco_customer_churn_IBM_dataset.csv` inside `data/raw/` and add a `.gitignore` file.

## Phase 2: Exploratory Data Analysis

**Goal:** Understand the data distribution, uncover churn patterns, and spot data quality issues early.

* [ ] **Step 2.1 — Initial Inspection:** Load the dataset in `notebooks/01_eda.ipynb` and check shape (7,043 rows × 21 columns), data types, and summary statistics.
* [ ] **Step 2.2 — Target Analysis:** Measure the class distribution of `Churn` (~26.5% `Yes` vs. ~73.5% `No`) to confirm class imbalance.
* [ ] **Step 2.3 — Data Quality Audit:** Identify structural quirks:
  * `TotalCharges` stored as text with blank spaces (`" "`) for `tenure == 0`.
  * `customerID` acting as a non-predictive unique identifier.
  * `SeniorCitizen` encoded as `0/1` while other categoricals are `Yes/No`.
* [ ] **Step 2.4 — Bivariate Analysis:** Visualize churn rates across key features: `Contract`, `tenure`, `InternetService`, `PaymentMethod`, `MonthlyCharges`, and tech add-ons.
* [ ] **Step 2.5 — Hypothesis Logging:** Document top initial hypotheses (e.g., month-to-month contracts and short tenure drive the highest attrition).

## Phase 3: Data Cleaning & Feature Engineering

**Goal:** Transform raw data into clean, high-signal features using reusable Python code.

* [ ] **Step 3.1 — Modularize Cleaning:** Build `src/features.py` so training and live inference use the exact same transformations.
* [ ] **Step 3.2 — Fix Raw Columns:** Drop `customerID`, coerce `TotalCharges` to numeric (filling `NaN` with `0.0`), encode `Churn` (`Yes` $\rightarrow 1$, `No` $\rightarrow 0$), and normalize `SeniorCitizen`.
* [ ] **Step 3.3 — Engineer Domain Features:**
  * `service_count`: Total active `"Yes"` add-ons across the 6 tech/streaming services.
  * `has_support_bundle`: Binary flag for having `OnlineSecurity` or `TechSupport`.
  * `is_new_customer`: Binary flag for subscribers with `tenure <= 6`.
  * `avg_monthly_spend`: `TotalCharges / max(tenure, 1)`.
  * `charge_diff`: `MonthlyCharges - avg_monthly_spend` to capture recent bill increases.
* [ ] **Step 3.4 — Validate Transformations:** Run unit checks to verify zero remaining `NaN` values and expected feature ranges.

## Phase 4: Preprocessing & Baseline Model

**Goal:** Build a leak-free preprocessing pipeline and establish a simple, interpretable benchmark.

* [ ] **Step 4.1 — Stratified Split:** Split data 80/20 using `stratify=y` so the ~26.5% churn ratio is identical in train and test sets.
* [ ] **Step 4.2 — Preprocessing Pipeline:** Build a `scikit-learn` `ColumnTransformer`:
  * Numeric features: Median Imputer + `StandardScaler`.
  * Categorical features: Most-Frequent Imputer + `OneHotEncoder(handle_unknown="ignore")`.
* [ ] **Step 4.3 — Baseline Model:** Train a `LogisticRegression(class_weight="balanced")` inside a `Pipeline`.
* [ ] **Step 4.4 — Evaluation Framework:** Evaluate using **ROC-AUC**, **Recall (Churn)**, **Precision**, **F1-Score**, and a **Confusion Matrix** (avoiding raw accuracy as the primary metric).

## Phase 5: Model Benchmarking & Tuning

**Goal:** Benchmark stronger ensemble models and optimize predictions for real business cost.

* [ ] **Step 5.1 — Model Benchmarking (`src/train.py`):** Compare Logistic Regression, Random Forest, and XGBoost using **5-fold Stratified Cross-Validation**.
* [ ] **Step 5.2 — Class Imbalance Tuning:** Apply `class_weight="balanced"` (Logistic Regression / Random Forest) and `scale_pos_weight` (XGBoost).
* [ ] **Step 5.3 — Hyperparameter Tuning:** Refine the top-performing model's parameters (e.g., `max_depth`, `learning_rate`, `n_estimators`, `subsample`).
* [ ] **Step 5.4 — Probability Threshold Optimization:** Sweep decision thresholds (`0.25` to `0.75`) instead of using the default `0.50` to maximize F1-Score and Recall (minimizing missed churners).
* [ ] **Step 5.5 — Sanity Testing:** Test the winning pipeline on known high-risk and low-risk customer profiles to verify sensible probability outputs.

## Phase 6: Explainability & Retention Strategy

**Goal:** Move from a "black-box" classifier to transparent, actionable retention intelligence.

* [ ] **Step 6.1 — Global Explainability (`src/explain.py`):** Compute SHAP values and export a summary plot (`models/shap_summary.png`) showing which features push churn risk up or down.
* [ ] **Step 6.2 — Local Explainability:** Inspect individual customer predictions (SHAP waterfall/force plots) to explain *why* a specific subscriber is flagged.
* [ ] **Step 6.3 — Risk Tiering:** Convert continuous probabilities into CRM action tiers:
  * **High Risk ($\ge 65\%$):** Immediate retention outreach + contract/bundle offer.
  * **Medium Risk ($35\% - 64\%$):** Automated nurture + auto-pay incentive.
  * **Low Risk ($< 35\%$):** Standard lifecycle engagement.

## Phase 7: App Development & Deployment

**Goal:** Package the trained system into a live, interactive application anyone can use.

* [ ] **Step 7.1 — Export Artifacts:** Save the fitted `Pipeline` and tuned threshold together as `models/churn_pipeline.joblib`.
* [ ] **Step 7.2 — Build Interactive UI (`app/streamlit_app.py`):** Create a Streamlit form for subscriber inputs, compute engineered features via `src/features.py`, and display live churn probability and risk tier.
* [ ] **Step 7.3 — Local End-to-End Testing:** Run the full flow (`train.py` $\rightarrow$ `explain.py` $\rightarrow$ `streamlit run app/streamlit_app.py`) and verify edge cases (e.g., `tenure == 0`).
* [ ] **Step 7.4 — Cloud Deployment:** Push all code and artifacts to GitHub and deploy on **Streamlit Community Cloud**.
* [ ] **Step 7.5 — Finalize Documentation:** Update `README.md` with actual benchmark metrics, SHAP visual, and the live app link.

## Phase 8: Production Extensions

**Goal:** Take the project beyond a standard ML portfolio piece into production-grade engineering.

* [ ] **REST API:** Wrap the model in a **FastAPI** service with Pydantic input validation (`/predict` endpoint).
* [ ] **Containerization:** Add a `Dockerfile` so the app and API run identically on any machine.
* [ ] **Experiment Tracking:** Log runs, parameters, and metrics using **MLflow**.
* [ ] **Automated Testing:** Add `pytest` unit tests for `src/features.py` and inference outputs.
* [ ] **Research Extension:** Evaluate out-of-domain transportability or compare static models against temporal/sequence baselines (aligning with the dataset's research context).
