# Telecom Customer Churn Prediction (AI Semester Project)

**Course:** Artificial Intelligence, The University of Lahore
**Category:** A. Machine Learning (churn classifier)
**Group No:** _<fill in>_

## Team Members

| Name | Roll No | GitHub username | Main part |
|------|---------|-----------------|-----------|
| _<name>_ | _<roll no>_ | _<username>_ | _<e.g. Part 4 Imbalance>_ |
| _<name>_ | _<roll no>_ | _<username>_ | _<e.g. Part 5 Error Analysis>_ |
| _<name>_ | _<roll no>_ | _<username>_ | _<e.g. Part 6 Demo>_ |
| _<name>_ | _<roll no>_ | _<username>_ | _<e.g. README / EDA>_ |

## Problem

_<Write in your own words: what is churn, why a telecom company cares, what the model predicts.>_

## Dataset

- **Name:** IBM Telco Customer Churn
- **Source:** Kaggle, https://www.kaggle.com/datasets/blastchar/telco-customer-churn (originally an IBM sample dataset)
- **File in this repo:** `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Size:** 7,043 customers, 19 input columns + `Churn` target (customerID dropped)
- **Target balance:** 5,174 stayed (73.5%), 1,869 churned (26.5%)
- **Missing values:** 11 blank `TotalCharges` values (customers with tenure 0), filled with the median inside the pipeline

## Method (pipeline)

1. Load CSV from GitHub, convert `TotalCharges` to a number, map `Churn` Yes/No to 1/0
2. Train/test split: 80/20, `random_state=42`, `stratify=y` (1,409 test customers, 374 of them churners)
3. Preprocessing (`ColumnTransformer`): numbers to median imputer + `StandardScaler`; categories to most-frequent imputer + `OneHotEncoder`
4. Baseline models: Logistic Regression, Decision Tree, Random Forest
5. Tuning with `GridSearchCV` (5-fold, ROC-AUC): best = Logistic Regression, `C=10`
6. Class imbalance: `class_weight="balanced"` and thresholds 0.5 / 0.4 / 0.3
7. Error analysis of missed churners and false alarms
8. Live demo: form that predicts churn for one customer

## Repository Structure

| File | What it does |
|------|--------------|
| `WA_Fn-UseC_-Telco-Customer-Churn.csv` | Dataset |
| `AI_Part1_Data_Exploration.ipynb` | Part 1: EDA graphs and preprocessing pipeline |
| `AI_Part2_Baseline_Models.ipynb` | Part 2: three baseline models |
| `AI_Part3_Hyperparameter_Tuning.ipynb` | Part 3: GridSearchCV tuning (LR + RF), feature importance, saves model |
| `AI_Part4_Imbalance.ipynb` | Part 4: class weights and threshold comparison |
| `AI_Part5_Error_Analysis.ipynb` | Part 5: who the model gets wrong and why |
| `AI_Part6_Demo.ipynb` | Part 6: interactive demo (one customer to churn yes/no + probability) |
| `churn_model_pipeline.joblib` | Saved Part 3 pipeline (scikit-learn 1.9.1) |
| `requirements.txt` | Python libraries needed |

## How to Run

**Option A: Google Colab (easiest)**
1. Open a notebook on GitHub and click the **Open in Colab** badge at the top.
2. Click **Runtime > Run all**. The data is downloaded from this repo automatically, nothing to upload.
3. For the demo, open `AI_Part6_Demo.ipynb`, Run all, then use the form at the bottom and press **Predict**.

**Option B: on your own computer**
```bash
git clone https://github.com/aamat-alt/AI-Churn-Project.git
cd AI-Churn-Project
pip install -r requirements.txt
jupyter notebook
```
Then open any notebook and run all cells.

Tested with Python 3.13, scikit-learn 1.9.1, pandas 3.0.5, ipywidgets 8.1.9. The demo retrains the model (about 1 second) instead of loading the `.joblib` file, because a `.joblib` file only loads reliably in the same scikit-learn version that saved it.

## Results

All numbers are on the same 1,409-customer test set.

**Baseline and tuned models (Parts 2 and 3, threshold 0.5)**

| Model | Accuracy | Churn F1 | ROC-AUC |
|-------|----------|----------|---------|
| Logistic Regression (baseline) | 0.8055 | 0.6040 | 0.8419 |
| Random Forest (baseline) | 0.7821 | 0.5370 | 0.8176 |
| Decision Tree (baseline) | 0.7253 | 0.4941 | 0.6549 |
| Tuned Logistic Regression (C=10) | 0.8055 | 0.6040 | 0.8411 |
| Tuned Random Forest (depth 5, 100 trees, balanced) | 0.7395 | 0.6173 | 0.8390 |

**Class imbalance (Part 4, Logistic Regression C=10)**

| Model | Threshold | Churn Recall | Churn Precision | Churn F1 | Accuracy | Churners caught (of 374) | False alarms |
|-------|-----------|--------------|-----------------|----------|----------|--------------------------|--------------|
| Normal | 0.5 | 0.5588 | 0.6572 | 0.6040 | 0.8055 | 209 | 109 |
| Normal | 0.4 | 0.6631 | 0.5636 | 0.6093 | 0.7743 | 248 | 192 |
| Normal | 0.3 | 0.7513 | 0.5185 | 0.6135 | 0.7488 | 281 | 261 |
| **Balanced** | **0.5** | **0.7834** | **0.5052** | **0.6143** | **0.7388** | **293** | **287** |
| Balanced | 0.4 | 0.8636 | 0.4621 | 0.6021 | 0.6969 | 323 | 376 |
| Balanced | 0.3 | 0.9278 | 0.4300 | 0.5876 | 0.6544 | 347 | 460 |

**Final model:** Logistic Regression, C=10, `class_weight="balanced"`, threshold 0.5 (highest churn F1).

**Error analysis (Part 5, final model)**

| Outcome | Count | Median tenure (months) | Median monthly charges | % Month-to-month |
|---------|-------|------------------------|------------------------|------------------|
| Caught churners (TP) | 293 | 6 | 79.15 | 97.3% |
| Missed churners (FN) | 81 | 28 | 56.70 | 54.3% |
| False alarms (FP) | 287 | 16 | 79.65 | 92.0% |
| Correct stays (TN) | 748 | 49 | 54.68 | 24.1% |

| Contract | % of churners missed | % of stayers given a false alarm |
|----------|----------------------|----------------------------------|
| Month-to-month | 13.4% | 59.5% |
| One year | 77.8% | 8.7% |
| Two year | 100.0% (9 churners) | 0.0% |

| Group | Churn recall | False alarm rate |
|-------|--------------|------------------|
| Female | 76.7% | 26.7% |
| Male | 80.1% | 28.7% |
| Not senior | 72.8% | 24.7% |
| Senior citizen | 93.9% | 50.0% |

## Demo

`AI_Part6_Demo.ipynb`: fill in one customer's details, press **Predict**, and it shows churn probability, YES/NO, and the top inputs pushing toward churn. It also fixes inputs that do not make sense together (for example no internet but streaming = Yes) and warns when values are outside the data range.

## Limitations and Responsible AI

_<Write in your own words. Facts you can use from the results above: who the model misses, the senior citizen false alarm rate, what the data does not contain, privacy of customer data, how a company could misuse churn scores.>_

## AI Usage Disclosure

As required by the course policy:

- **Tool used:** Claude (Anthropic), _<date>_
- **What it was used for:** help writing code for `AI_Part4_Imbalance.ipynb`, `AI_Part5_Error_Analysis.ipynb`, `AI_Part6_Demo.ipynb`, and the structure/tables of this README.
- **Not used for:** the project report or the slides. These were written by the group members.
- **Our check:** every member ran the notebooks and can explain the code. _<add anything you changed yourselves>_

## References

- IBM Telco Customer Churn dataset, Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- scikit-learn: Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR 12, 2011. https://scikit-learn.org
- pandas: https://pandas.pydata.org
- matplotlib: https://matplotlib.org
- ipywidgets: https://ipywidgets.readthedocs.io
