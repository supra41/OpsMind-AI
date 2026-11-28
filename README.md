# OpsMind AI
### Explainable Delivery Risk Prediction & Operational Intelligence

I built **OpsMind AI** to explore how machine learning can help e-commerce businesses identify potentially delayed orders before they actually become a problem.

The idea is simple: instead of waiting for a customer to complain about a late delivery, what if we could estimate the risk of a delay as soon as an order gets approved?

That's what this project tries to achieve.

OpsMind AI predicts the probability of an order arriving later than its promised delivery date, explains why the model assigned that risk using SHAP, and uses an LLM-powered assistant to turn those explanations into operational insights.

I wanted to build something more than just a model that produces predictions. So I put together a complete pipeline covering data engineering, statistical analysis, model training, explainability, and an interactive dashboard.

**Tech Stack:** Python, SQL, SQLite, Pandas, NumPy, SciPy, Scikit-learn, XGBoost, PyTorch, SHAP, Streamlit, LLM APIs.

---

## 1. What I wanted to solve

In an e-commerce business, delayed deliveries affect customer satisfaction, operational costs, and overall business performance.

However, identifying which orders are likely to be delayed isn't straightforward. Delivery risk can depend on several factors, including:

- Seller's historical delivery and handling performance.
- Distance between the seller and customer.
- Order characteristics.
- Time remaining before the promised delivery date.
- Seasonal variations and operational patterns.

I approached this as a binary classification problem.

For every eligible order, the model estimates the probability of late delivery using information available when the payment is approved.

The important part is that I deliberately avoided using information that becomes available only after the order has been delivered or handed over to a carrier. This helps prevent data leakage and makes the prediction scenario more realistic.

## 2. Dataset

For this project, I used the **Olist Brazilian E-Commerce Public Dataset** available on Kaggle.

- 99,441 orders
- Historical data from 2016–2018
- Multiple CSV files covering orders, customers, sellers, products, payments, and delivery information.

This is a historical Brazilian marketplace dataset, not Amazon data or live operational data.

I also implemented a synthetic data generator (`scripts/generate_synthetic_olist.py`) that follows the dataset's schema. This allows me to test the pipeline without downloading the original dataset.

Dataset: [Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

## 3. How I approached the problem

I divided the project into several stages rather than trying to build everything inside a single Python script.

### Step 1: Data engineering using SQL

I started by loading the raw CSV files into SQLite.

I then created an order-level dataset using SQL, with one row representing one order.

Some of the operations I implemented include:

- Common Table Expressions (CTEs) to organize complex queries.
- JOINs to combine information from different tables.
- GROUP BY to aggregate order-level information.
- Window functions to calculate seller workloads.
- ROW_NUMBER() to identify dominant categories and primary sellers.
- Haversine distance calculations using ZIP-code prefix coordinates.

One important decision was to aggregate order items before joining them with other tables. This helped avoid duplicate rows and incorrect order-level calculations.

### Step 2: Historical feature engineering

I wanted the model to understand how sellers had performed before a particular order was placed.

For this, I created historical seller features such as:

- `seller_hist_late_rate`
- `seller_hist_handling_days`
- `seller_hist_n_outcomes`

I used Pandas `merge_asof()` to attach historical information to orders.

I also used `allow_exact_matches=False` to ensure that an outcome was counted only if it had already been observed before the current order's approval time.

This was particularly important because using future delivery information would make the model appear better during testing than it would be in a real business scenario.

### Step 3: Exploratory data analysis and statistics

Once the order-level dataset was ready, I explored the data to understand delivery patterns and identify potentially useful features.

I performed exploratory analysis and statistical tests using Pandas, NumPy, SciPy, Matplotlib, and Seaborn.

I restricted this analysis to the training and validation periods to avoid using test-period information during development.

### Step 4: Model development

I experimented with multiple models to understand which approach worked best for this problem.

The models included:

- Dummy Classifier as a baseline.
- Logistic Regression.
- Random Forest.
- Gradient Boosting.
- XGBoost (when available).
- A neural network benchmark using PyTorch.

I used chronological train, validation, and test splits instead of randomly shuffling the data.

I also used TimeSeriesSplit for model tuning.

Since the dataset is imbalanced, I focused particularly on PR-AUC rather than relying only on accuracy.

The final model was selected based on validation performance.

### Step 5: Model explainability with SHAP

I didn't want the system to simply say that an order has a 70% chance of being delayed without explaining why.

So I integrated SHAP (SHapley Additive exPlanations).

It helps me understand:

- Which features influence predictions globally.
- Which factors contribute to an individual order's risk score.
- Whether a particular feature increases or decreases the predicted risk.

This makes the model's output easier to interpret and discuss from an operational perspective.

### Step 6: OpsMind AI Assistant

This was one of the parts I particularly wanted to explore.

I integrated an LLM-powered assistant that converts model evidence into understandable operational summaries.

However, I made an important architectural decision: **the LLM does not generate or modify predictions.**

Instead:

1. Prediction-related questions are answered using the SQLite application store.
2. The LLM receives only the relevant, PII-free prediction evidence and SHAP factors.
3. Its response is validated against a JSON schema.
4. Unsupported numbers, causal claims, and recommendations are rejected.
5. If validation fails, the system retries once and then falls back to deterministic responses.

The prediction probability and risk category always come directly from the ML model.

I also added support for multiple LLM providers, including OpenAI, Gemini, Groq, and local Ollama models.

If no API key is configured, the assistant can still operate using rule-based responses.

### Step 7: Interactive dashboard

Finally, I built an interactive dashboard using Streamlit to make the results accessible without having to inspect notebooks or terminal outputs.

The dashboard has four main sections:

**1. Operations Overview**
- Dataset statistics.
- Observed late-delivery rate.
- Predicted risk distribution.
- Monthly comparisons.
- Regional analysis.
- Downloadable high-risk order queue.

**2. Order Analysis**
- Search for an individual order.
- View its predicted risk probability.
- Explore SHAP explanations.
- Get an AI-generated operational summary.
- Experiment with hypothetical what-if scenarios.

**3. Model Performance**
- Model comparison.
- PR-AUC and ROC-AUC.
- Calibration analysis.
- Confusion matrix.
- Capacity-based evaluation.
- SHAP feature importance.

**4. AI Assistant**
- Ask questions about model outputs.
- Explore high-risk orders and operational patterns.
- View whether the response came from the LLM or the fallback system.

---

## 4. Model Performance

I evaluated the models on a chronological test set from the Olist dataset.

The data was divided as follows:

| Dataset | Orders | Late delivery rate |
|---|---:|---:|
| Training | 57,149 | 6.5% |
| Validation | 17,587 | 10.7% |
| Test | 21,720 | 4.2% |

Here are the results:

| Model | Validation PR-AUC | Test PR-AUC | Test ROC-AUC |
|---|---:|---:|---:|
| Dummy Classifier | 0.107 | 0.042 | 0.500 |
| Logistic Regression | 0.210 | 0.080 | 0.693 |
| Random Forest | 0.218 | 0.073 | 0.688 |
| **Gradient Boosting** | **0.247** | **0.107** | **0.736** |
| Neural Network (MLP) | 0.245 | 0.073 | 0.640 |

Gradient Boosting performed best on the validation and test comparisons, so I selected it as the prediction engine.

### What do these results tell me?

A few observations stood out:

- The selected model achieved a test PR-AUC of 0.107 compared with a baseline of 0.042.
- ROC-AUC reached 0.736.
- Reviewing the top 10% of predicted-risk orders captured approximately 29% of all late deliveries.
- The selected model achieved a Brier score of 0.039, compared with 0.041 for the baseline.
- The neural network performed reasonably well during validation but did not generalize as well to the test period.

These results are not perfect, and I don't want to present them as production-ready performance. They show that the model can rank risky orders better than a simple baseline on this historical dataset.

**Implementation note:** The reported Gradient Boosting results were generated using `HistGradientBoostingClassifier` because XGBoost was not installed in the build environment. The pipeline supports an XGBoost implementation when that dependency is available. Similarly, the reported neural network results used the scikit-learn MLP fallback rather than the specified PyTorch network.

## 5. Architecture

The overall workflow looks like this:

```mermaid
flowchart TD
    A[Olist CSV Dataset] --> B[SQLite Database]
    B --> C[SQL Data Engineering]
    C --> D[Feature Engineering]
    D --> E[EDA and Statistical Analysis]
    E --> F[Chronological Data Split]
    F --> G[ML Model Training]
    F --> H[Deep Learning Benchmark]
    G --> I[Model Selection]
    I --> J[SHAP Explainability]
    I --> K[Prediction Store]
    J --> K
    K --> L[OpsMind AI Assistant]
    K --> M[Streamlit Dashboard]
    L --> M
```

My overall design principle was to keep the responsibilities separate:

- Machine learning handles prediction.
- Deep learning acts as a comparative experiment.
- SHAP explains the model's decisions.
- The LLM communicates the available evidence.
- Streamlit brings everything together in one interface.

## 6. Project Structure

```text
opsmind-ai/
│
├── app/
│   ├── pages/
│   ├── common.py
│   └── dashboard.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
├── notebooks/
├── reports/
├── scripts/
├── sql/
│   └── build_order_dataset.sql
│
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── feature_engineering.py
│   ├── stats_analysis.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   ├── dl_model.py
│   ├── explainability.py
│   ├── scoring.py
│   ├── reporting.py
│   └── llm_assistant.py
│
├── tests/
├── run_pipeline.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## 7. Getting Started

If you want to run the project locally, follow these steps.

### Prerequisites

- Python 3.11+
- Git
- pip

### Clone the repository

```bash
git clone https://github.com/supra41/OpsMind-AI.git

cd OpsMind-AI
```

### Create a virtual environment

**Windows:**

```powershell
python -m venv .venv

.venv\Scripts\Activate.ps1
```

**macOS/Linux:**

```bash
python3 -m venv .venv

source .venv/bin/activate
```

### Install dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### Prepare the dataset

Download the Olist dataset from Kaggle and place the nine required CSV files inside:

```text
data/raw/
```

Alternatively, you can generate synthetic data without downloading the original dataset:

```bash
python run_pipeline.py --synthetic
```

### Run the complete pipeline

```bash
python run_pipeline.py
```

You can also execute individual pipeline stages:

```bash
python run_pipeline.py --stages data eda train dl explain
```

### Run the tests

```bash
pytest -q
```

The project includes 41 automated tests covering data quality, leakage prevention, model behaviour, explainability, LLM safeguards, security, and dashboard functionality.

### Launch the dashboard

```bash
streamlit run app/dashboard.py
```

The dashboard should be available at:

`http://localhost:8501`

### Configure the AI assistant (optional)

Copy the example environment file:

```powershell
copy .env.example .env
```

Add the API key and provider configuration for the LLM you want to use.

The assistant can also work without an API key using its rule-based fallback.

---

## 8. What I learned while building this

This project helped me explore several practical aspects of building an end-to-end machine learning system.

Some of the most important things I worked on were:

- Building an order-level dataset from multiple relational tables using SQL.
- Understanding why data leakage can make an ML model unreliable.
- Creating historical features using point-in-time data.
- Working with chronological validation for time-dependent problems.
- Evaluating imbalanced classification models using PR-AUC.
- Comparing classical ML models with a neural network.
- Explaining individual predictions using SHAP.
- Integrating LLMs without allowing them to interfere with model predictions.
- Building a dashboard that connects predictions, explanations, and operational insights.

I also learned that getting a good validation score isn't necessarily enough. A model needs to be evaluated on genuinely unseen data, and its limitations need to be understood before making business decisions based on its predictions.

## 9. Limitations and Future Improvements

There are a few limitations I am aware of:

- The dataset contains historical Brazilian marketplace data from 2016–2018, not current e-commerce operations.
- Only orders with observed delivery outcomes are included in model training, which can introduce selection bias.
- Seasonal patterns, particularly the early-2018 delivery spike, influence model behaviour.
- ZIP-code centroid distance is a straight-line estimate, not actual road distance.
- SHAP identifies model associations, not causal relationships.
- The LLM is prompted and validated; it has not been trained or fine-tuned.
- The project has not undergone prospective evaluation in a live business environment.

Some improvements I would like to explore include:

- Better handling of changing delivery patterns and seasonal effects.
- More robust historical seller-performance features.
- Testing with newer and more diverse e-commerce datasets.
- Improving model generalization.
- Evaluating the system using real operational capacity constraints.
- Exploring deployment and real-time prediction workflows.

## 10. Reports and Documentation

I have also included additional analysis and documentation in the `reports/` directory:

- `model_report.md`
- `statistical_findings.md`
- `data_audit.md`
- `join_validation_and_leakage.md`

These contain more detailed information about the data, experiments, evaluation, and validation process.

---

## Acknowledgements

- Dataset: [Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
- Dataset licence: CC BY-NC-SA 4.0
- Project code: MIT License

**OpsMind AI is an independent learning and engineering project focused on exploring how predictive machine learning, explainability, and LLMs can work together to support operational decision-making.**
