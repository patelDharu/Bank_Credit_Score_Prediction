# 🏦 Bank GoodCredit: Credit Score & Default Risk Prediction

---

## 📌 Project Overview
When a bank issues an unsecured credit card, it assumes financial risk. This project develops an end-to-end Machine Learning pipeline to predict the probability of a customer missing a payment by **30+ Days Past Due (30-DPD)**. 

Moving beyond standard academic accuracy, this project tackles real-world banking challenges—such as extreme class imbalance (3.1% default rate) and massive financial outliers—to build a highly optimized **XGBoost Risk Model**. Furthermore, the model's probabilistic outputs are converted into an actionable **300-900 Credit Score** system for immediate business integration.

---

## 🎯 Business Objective & Impact
* **The Goal:** Surpass the bank's legacy baseline model, which operated at a **Gini Coefficient of 37.90**.
* **The Result:** Engineered an XGBoost model that achieved a **Gini Coefficient of 53.46**, beating the benchmark by over +15.5 points.
* **Business Impact:** This substantial increase in discriminatory power allows the bank to proactively identify high-risk accounts, reducing exposure to non-performing assets (NPAs) while safely approving more low-risk customers.

---

## 📊 Dataset & Architecture
The data for this project was synthesized by joining three distinct banking databases:
1. **Demographics Data:** Customer baseline information (age, job, location).
2. **Account History:** Past loan performance, total balances, and maximum credit limits.
3. **Enquiry Data:** Recent credit-seeking behavior and requested loan amounts.

### Key Data Challenges Overcome:
* **The 3.1% Imbalance:** Only 3.1% of the 1,981 customers actually defaulted. Instead of relying on flawed synthetic oversampling (SMOTE generated impossible feature combinations and crashed the Gini score), the model utilizes mathematically computed class weighting (`scale_pos_weight`).
* **Robustness to Outliers:** Variables like `total_current_balance` contained massive outliers (e.g., maximums exceeding 1.6 million). Tree-based modeling (XGBoost) was selected to naturally partition these outliers without distorting the underlying distributions.

---

## 🛠️ Methodology & Feature Engineering
The success of this model was driven by domain-specific feature engineering rather than raw algorithmic power. Key engineered features include:

* **Credit Utilization Ratio:** `Total Current Balance / Max High Credit` (Capped at 100%)
* **Average Enquiry Amount:** `Total Enquiry Amount / Total Enquiries`
* **Past Due History Flag:** Binary flag (1 or 0) indicating if the customer has any historical past-due amounts.

### Machine Learning Pipeline:
1. **Data Aggregation:** Left Joins on Customer IDs.
2. **Imputation:** Medians for numericals, 'Unknown' for categorical modes.
3. **Encoding:** Label Encoding for categorical variables.
4. **Hyperparameter Tuning:** `RandomizedSearchCV` to optimize the XGBoost engine.
5. **Explainability:** Feature Importance extraction to satisfy regulatory requirements.

---

## 🏆 Model Evaluation & Performance

| Model Version | Technique / Configuration | ROC-AUC | Gini Coefficient | Status |
| :--- | :--- | :---: | :---: | :--- |
| **Bank Baseline** | Logistic Regression (Scaled) | 0.6895 | **37.90** | Baseline |
| **Model 1** | Base XGBoost (`scale_pos_weight`) | 0.7250 | **45.00** | Beat Baseline |
| **Model 2** | Tuned XGBoost (`RandomizedSearchCV`) | 0.7400 | **48.00** | Improvement |
| **Model 3** | **Feature Engineered XGBoost** | **0.7673** | **53.46** | **🏆 Final Winner** |

---

## 📈 Business Delivery: Credit Scoring Engine
To bridge the gap between Data Science and Banking Operations, the raw machine learning probabilities were reverse-scaled into a traditional Credit Scoring system.

* **Score Range:** 300 (Highest Risk) to 900 (Lowest Risk)
* **Mathematical Translation:** `300 + (Probability of Good * 600)`

### Risk Tiers Implemented:
| Credit Score | Risk Tier Classification | Business Action |
| :---: | :--- | :--- |
| **750 - 900** | 1 - Prime (Low Risk) | Auto-Approve & Offer Premium Limits |
| **650 - 749** | 2 - Near Prime (Medium Risk) | Standard Approval |
| **550 - 649** | 3 - Subprime (High Risk) | Manual Underwriting / Reduced Limits |
| **300 - 549** | 4 - Deep Subprime (Very High Risk) | Auto-Decline |

---

## 💻 Repository Structure
* `Bank_Credit_Score_Prediction_DataMites_Live_Project.ipynb`: The main Jupyter Notebook containing the full end-to-end data pipeline, EDA, model training, and business score generation.
* `bank_credit_scoring_model.pkl`: The exported, deployment-ready final XGBoost model.
* `categorical_label_encoder.pkl`: The saved Label Encoder for processing new customer string data.
* `model_features_list.pkl`: The exact list of features expected by the model in production.

---

## 🚀 How to Run
1. Clone the repository.
2. Ensure you have the required libraries installed:
   ```bash
   pip install pandas numpy scikit-learn xgboost matplotlib seaborn joblib
