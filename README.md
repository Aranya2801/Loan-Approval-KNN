<div align="center">

# 🏦 Loan Approval KNN

### Advanced Machine Learning Pipeline for Loan Approval Prediction

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-FF6600?style=for-the-badge)](https://xgboost.readthedocs.io)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)
[![Tests](https://img.shields.io/badge/Tests-28%20Passing-brightgreen?style=for-the-badge&logo=pytest)](tests/)
[![CI/CD](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-2088FF?style=for-the-badge&logo=github-actions)](https://github.com/features/actions)

<br/>

> **Production-grade loan approval system** combining K-Nearest Neighbors with an ensemble of XGBoost, LightGBM, Random Forest, and Gradient Boosting — featuring a FastAPI REST backend, Streamlit interactive dashboard, SHAP explainability, and a full CI/CD pipeline.

<br/>

![EDA Dashboard](assets/eda_dashboard.png)

</div>

---

## 📋 Table of Contents

- [✨ Features](#-features)
- [🏗️ Architecture](#-architecture)
- [📊 Dataset](#-dataset)
- [🚀 Quick Start](#-quick-start)
- [📈 Model Performance](#-model-performance)
- [🔍 KNN Deep Dive](#-knn-deep-dive)
- [🌐 API Reference](#-api-reference)
- [📱 Dashboard](#-dashboard)
- [🧪 Testing](#-testing)
- [🔬 Feature Engineering](#-feature-engineering)
- [📁 Project Structure](#-project-structure)
- [🤝 Contributing](#-contributing)
- [📄 License](#-license)

---

## ✨ Features

| Feature | Description |
|---|---|
| 🤖 **7 ML Models** | KNN (primary) + XGBoost, LightGBM, RF, GBM, LR, Voting Ensemble |
| 📊 **5,000 Samples** | Rich synthetic dataset with 25 real-world features |
| ⚙️ **Auto Feature Engineering** | 10+ derived features including EMI, Risk Score, DTI |
| ⚖️ **SMOTE-Tomek Balancing** | Handles class imbalance via hybrid resampling |
| 🧠 **SHAP Explainability** | Per-prediction feature importance explanations |
| 🌐 **FastAPI REST API** | `/predict`, `/batch_predict`, `/health`, `/model_info` |
| 📱 **Streamlit Dashboard** | 5-page interactive UI with live predictions & analytics |
| ✅ **28 Unit Tests** | Full pytest coverage: data, preprocessing, models, assets |
| 🔄 **CI/CD Pipeline** | GitHub Actions: test → lint → security scan |
| 🔒 **Input Validation** | Pydantic schemas with field-level validators |
| 📦 **Batch Prediction** | CSV upload for up to 500 simultaneous predictions |
| 📉 **Elbow-method KNN** | Automated optimal `k` selection via cross-validated AUC |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    LOAN APPROVAL KNN v2.0                   │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  📥 Raw CSV Data (5,000 rows, 25 features)                 │
│       ↓                                                     │
│  ⚙️  Preprocessing Pipeline                                 │
│       ├─ Feature Engineering (10+ derived features)        │
│       ├─ Label Encoding (6 categorical columns)            │
│       ├─ Robust Scaling                                     │
│       └─ SMOTE-Tomek Class Balancing                        │
│       ↓                                                     │
│  🤖 Model Training Suite                                    │
│       ├─ KNN (Elbow k-selection, ball_tree, distance-wt)   │
│       ├─ XGBoost (n=300, lr=0.05)                          │
│       ├─ LightGBM (n=300, leaves=63)                       │
│       ├─ Random Forest (n=300, balanced)                    │
│       ├─ Gradient Boosting (n=200)                         │
│       ├─ Logistic Regression (baseline)                    │
│       └─ Voting Ensemble (top-3 soft vote)                 │
│       ↓                                                     │
│  📊 Evaluation & Explainability                             │
│       ├─ ROC-AUC, F1, Precision, Recall, Accuracy         │
│       ├─ SHAP feature importance                           │
│       └─ Confusion matrices & PR curves                    │
│       ↓                                                     │
│  🌐 Deployment Layer                                        │
│       ├─ FastAPI REST API (port 8000)                      │
│       └─ Streamlit Dashboard (port 8501)                   │
└─────────────────────────────────────────────────────────────┘
```

---

## 📊 Dataset

A rich, production-grade **synthetic dataset** (`data/loan_approval_dataset.csv`) with **5,000 applications** and **25 features** designed to mirror real-world lending data.

### 📋 Feature Glossary

| Column | Type | Description |
|---|---|---|
| `Application_ID` | ID | Unique loan application identifier |
| `Age` | int | Applicant age (21–75) |
| `Gender` | cat | Male / Female / Non-binary |
| `Marital_Status` | cat | Single / Married / Divorced / Widowed |
| `Dependents` | int | Number of financial dependents |
| `Education` | cat | High School → PhD |
| `Employment_Status` | cat | Employed / Self-Employed / Part-Time / Unemployed / Retired |
| `Employment_Years` | float | Years at current job |
| `Annual_Income` | int | Applicant's annual income ($) |
| `Co_Applicant_Income` | int | Co-applicant income ($) |
| `Total_Income` | int | Combined household income |
| `Bank_Balance` | int | Current bank account balance ($) |
| `Loan_Amount` | int | Requested loan amount ($) |
| `Loan_Term_Months` | int | Repayment term in months |
| `Interest_Rate` | float | Annual interest rate (%) |
| `Loan_Purpose` | cat | Home / Auto / Personal / Education / Business / Medical |
| `Property_Area` | cat | Urban / Semi-Urban / Rural |
| `Collateral_Value` | int | Value of collateral offered ($) |
| `Credit_Score` | int | FICO-style score (300–850) |
| `Credit_History_Months` | int | Length of credit history |
| `Debt_To_Income_Ratio` | float | Annual debt payments / income |
| `Num_Existing_Loans` | int | Number of active loans |
| `Previous_Defaults` | int | Count of prior payment defaults |
| **`Loan_Status`** | **target** | **1 = Approved, 0 = Rejected** |

> 📥 **Download**: [`data/loan_approval_dataset.csv`](data/loan_approval_dataset.csv) | [`data/loan_approval_dataset.xlsx`](data/loan_approval_dataset.xlsx)

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/Aranya2801/Loan-Approval-KNN.git
cd Loan-Approval-KNN
pip install -r configs/requirements.txt
```

### 2. Generate Dataset

```bash
python3 data/generate_dataset.py
```

### 3. Train All Models

```bash
python3 src/train.py
# OR
make train
```

### 4. Launch Dashboard

```bash
streamlit run dashboard/app.py
# Opens at http://localhost:8501
```

### 5. Start REST API

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
# Docs at http://localhost:8000/docs
```

### 6. Run Tests

```bash
python3 -m pytest tests/ -v
# OR
make test
```

### Makefile Commands

```bash
make data      # Generate dataset
make train     # Train all models
make test      # Run 28 unit tests
make dashboard # Launch Streamlit UI
make api       # Start FastAPI server
make report    # Regenerate all visualizations
make all       # data + train + test
```

---

## 📈 Model Performance

### Test Set Results (5,000 samples, 80/10/10 split + SMOTE-Tomek)

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|---|
| 🥇 **XGBoost** | **0.8380** | 0.8791 | 0.8894 | **0.8767** | **0.9099** |
| 🥈 Voting Ensemble | 0.8370 | 0.8798 | 0.8857 | 0.8757 | 0.9113 |
| 🥉 Gradient Boosting | 0.8340 | 0.8745 | 0.8876 | 0.8729 | 0.9102 |
| LightGBM | 0.8360 | 0.8738 | 0.8931 | 0.8761 | 0.9064 |
| Random Forest | 0.8190 | 0.8571 | 0.8876 | 0.8630 | 0.8916 |
| Logistic Regression | 0.8030 | 0.8370 | 0.8815 | 0.8433 | 0.8843 |
| **KNN** (k=9) | 0.7260 | 0.7724 | 0.8337 | 0.7724 | 0.8133 |

![Model Comparison](assets/model_comparison.png)
![ROC Curves](assets/roc_curves.png)
![Confusion Matrices](assets/confusion_matrices.png)

---

## 🔍 KNN Deep Dive

KNN is the **core algorithm** of this project. The implementation features:

### Automated k-Selection via Elbow Method

```python
k_range = range(3, 31, 2)
for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k, weights='distance', algorithm='ball_tree')
    score = cross_val_score(knn, X_train, y_train, cv=5, scoring='roc_auc').mean()
```

![KNN Elbow Curve](assets/knn_elbow_curve.png)

### Configuration Used

```python
KNeighborsClassifier(
    n_neighbors=9,      # Auto-selected via elbow method
    metric='minkowski', # Euclidean distance (p=2)
    weights='distance', # Closer neighbors weighted higher
    algorithm='ball_tree', # Efficient for high dimensions
    n_jobs=-1           # All CPU cores
)
```

### Why Distance-Weighted KNN?

Standard KNN gives equal weight to all k neighbors. Distance-weighted KNN gives higher weight to closer neighbors, which:
- Reduces noise sensitivity
- Handles boundary cases better
- Improves AUC by ~3–5% over uniform weighting

---

## 🌐 API Reference

The FastAPI server runs at `http://localhost:8000`. Interactive docs at `/docs`.

### `POST /predict`

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "Age": 35, "Gender": "Male", "Marital_Status": "Married",
    "Dependents": 2, "Education": "Bachelor",
    "Employment_Status": "Employed", "Employment_Years": 8.0,
    "Annual_Income": 75000, "Co_Applicant_Income": 25000,
    "Bank_Balance": 50000, "Loan_Amount": 200000,
    "Loan_Term_Months": 360, "Interest_Rate": 6.5,
    "Loan_Purpose": "Home Purchase", "Property_Area": "Urban",
    "Collateral_Value": 250000, "Credit_Score": 720,
    "Credit_History_Months": 84, "Debt_To_Income_Ratio": 0.35,
    "Num_Existing_Loans": 1, "Previous_Defaults": 0
  }'
```

**Response:**
```json
{
  "prediction": 1,
  "label": "Approved",
  "approval_probability": 0.8732,
  "rejection_probability": 0.1268,
  "confidence": 0.8732,
  "risk_tier": "🟢 Low Risk",
  "recommendation": "Strong approval candidate. Proceed with standard terms.",
  "processing_time_ms": 4.2
}
```

### Risk Tiers

| Probability | Tier | Action |
|---|---|---|
| ≥ 85% | 🟢 Low Risk | Approve — standard terms |
| 70–85% | 🟡 Moderate Risk | Approve — verify income |
| 55–70% | 🟠 Elevated Risk | Enhanced due diligence |
| 40–55% | 🔴 High Risk | Collateral / co-signer |
| < 40% | ⛔ Very High Risk | Decline |

### All Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | API info & endpoint list |
| `GET` | `/health` | System health check |
| `GET` | `/model_info` | Model metadata & performance |
| `POST` | `/predict` | Single loan prediction |
| `POST` | `/batch_predict` | Bulk predictions (max 500) |

---

## 📱 Dashboard

Launch with `streamlit run dashboard/app.py`

### Pages

| Page | Description |
|---|---|
| 🏠 **Home & Predict** | Real-time loan decision with probability gauge |
| 📊 **EDA Dashboard** | Interactive charts, distributions, correlations |
| 🤖 **Model Comparison** | Side-by-side metrics, ROC, confusion matrices |
| 📁 **Batch Prediction** | CSV upload for bulk predictions with download |
| 📈 **Live Analytics** | Real-time dataset statistics and visualizations |

---

## 🧪 Testing

```bash
python3 -m pytest tests/ -v --tb=short
```

**28 tests across 6 categories:**

```
tests/test_pipeline.py
  TestDataset         (7 tests)  — shape, types, ranges, approval rate
  TestPreprocessing   (4 tests)  — feature engineering, scaling, NaN/Inf
  TestModels          (8 tests)  — existence, predict, predict_proba, determinism
  TestEdgeCases       (2 tests)  — high-income approval, risky rejection
  TestSummary         (3 tests)  — JSON keys, AUC thresholds
  TestAssets          (4 tests)  — all PNG files exist
```

---

## 🔬 Feature Engineering

The preprocessing pipeline derives **10+ features** from raw inputs:

| Engineered Feature | Formula | Purpose |
|---|---|---|
| `EMI` | P × r(1+r)ⁿ / ((1+r)ⁿ-1) | Monthly payment estimate |
| `EMI_To_Income` | EMI / Total_Income | Affordability ratio |
| `Loan_To_Income_Ratio` | Loan / Total_Income | Leverage metric |
| `Collateral_To_Loan` | Collateral / Loan | Security coverage |
| `Savings_Rate` | Bank_Balance / Income | Financial cushion |
| `Income_Stability` | Emp_Years × log(Income) | Career stability score |
| `Risk_Score` | Weighted credit composite | Overall risk index |
| `Credit_Score_Band` | Binned into 7 bands | Non-linear credit signal |
| `Has_Collateral` | Binary flag | Secured vs. unsecured |
| `Loan_Burden_Index` | Loan / (Income × Term_Years) | Annual burden ratio |

---

## 📁 Project Structure

```
Loan-Approval-KNN/
│
├── 📊 data/
│   ├── generate_dataset.py         # Synthetic data generator
│   ├── loan_approval_dataset.csv   # Main dataset (5,000 rows)
│   └── loan_approval_dataset.xlsx  # Excel version
│
├── 🧠 src/
│   ├── preprocessing.py            # Feature engineering & scaling pipeline
│   ├── models.py                   # 7-model training suite
│   ├── train.py                    # Main training orchestrator
│   ├── visualizations.py           # Publication-quality plots
│   ├── explainability.py           # SHAP explainability module
│   └── generate_report.py          # Full report runner
│
├── 🌐 api/
│   └── app.py                      # FastAPI REST server
│
├── 📱 dashboard/
│   └── app.py                      # Streamlit 5-page dashboard
│
├── 🧪 tests/
│   └── test_pipeline.py            # 28-test pytest suite
│
├── 📦 models/                      # Saved .pkl models (auto-generated)
│   ├── KNN.pkl
│   ├── XGBoost.pkl
│   ├── preprocessor.pkl
│   └── training_summary.json
│
├── 🖼️ assets/                      # Generated visualizations
│   ├── eda_dashboard.png
│   ├── model_comparison.png
│   ├── roc_curves.png
│   ├── confusion_matrices.png
│   └── knn_elbow_curve.png
│
├── ⚙️ configs/
│   ├── config.yaml                 # Master configuration
│   └── requirements.txt            # Python dependencies
│
├── 🔄 .github/workflows/
│   └── ci.yml                      # GitHub Actions CI/CD
│
├── 📄 LICENSE                      # MIT License
├── 📋 README.md                    # This file
├── 🛠️ Makefile                     # Build commands
└── 📦 setup.py                     # Package setup
```

---

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/amazing-feature`
3. Make changes with tests
4. Run `make test` — all 28 tests must pass
5. Submit a Pull Request

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Built with ❤️ by [Aranya](https://github.com/Aranya2801)**

⭐ Star this repository if you find it useful!

[![GitHub stars](https://img.shields.io/github/stars/Aranya2801/Loan-Approval-KNN?style=social)](https://github.com/Aranya2801/Loan-Approval-KNN/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/Aranya2801/Loan-Approval-KNN?style=social)](https://github.com/Aranya2801/Loan-Approval-KNN/network)

</div>
