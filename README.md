# Telco Customer Churn Prediction

Final project for the **Artificial Intelligence** course, MSc Sustainable Product Creation, University of Luxembourg (December 2026).

**Goal:** predict which telecom customers are about to leave (churn), and explain why, so a retention budget reaches the right people.

## Dataset

[IBM Telco Customer Churn sample dataset](https://github.com/IBM/telco-customer-churn-on-icp4d): 7,043 customers, 19 features (contract, services, billing, tenure) and a churn label.
The notebook loads the data directly from this URL, so no download is needed.

- Churn rate: 26.5% (imbalanced classes)
- A model that always predicts "no churn" is already 73.5% accurate, so the project uses **recall, precision, F1 and ROC AUC** instead of accuracy

## Method

1. **Data cleaning and EDA:** fixed 11 blank `TotalCharges` values, removed `customerID`, explored churn by contract, tenure and charges
2. **Encoding:** one-hot encoding of 16 categorical features (30 features in total)
3. **Split:** 80% train / 20% test, stratified on churn
4. **Scaling:** `StandardScaler`, fitted on the training set only
5. **Six models:**
   - Logistic Regression
   - Logistic Regression with balanced class weights
   - Decision Tree (max depth 5)
   - Random Forest
   - Gradient Boosting
   - Neural Network (MLP)
6. **Model selection:** 5-fold stratified cross-validation and hyperparameter tuning on the training set
7. **Evaluation:** test set, ROC curves, confusion matrix, decision threshold analysis
8. **Interpretation and fairness:** model coefficients, random forest importances, results by gender and senior-citizen group

## Results

| Model | CV ROC AUC | CV Recall | CV F1 |
|---|---|---|---|
| Logistic Regression | 0.844 | 0.548 | 0.597 |
| **Logistic Regression (balanced), selected** | **0.843** | **0.803** | **0.626** |
| Decision Tree (depth 5) | 0.824 | 0.788 | 0.611 |
| Random Forest | 0.845 | 0.732 | 0.637 |
| Gradient Boosting | 0.849 | 0.801 | 0.632 |
| Neural Network (MLP) | 0.836 | 0.538 | 0.582 |

**Final model: balanced Logistic Regression.** On the test set it reaches ROC AUC 0.85 and catches 80% of churners (301 of 374).
All models perform within about 0.01 AUC of each other, so the simplest and most explainable model was chosen.

## Key findings

- New customers on **month-to-month contracts** churn the most (55% in the first 6 months)
- **Longer contracts, longer tenure, online security and tech support** reduce churn
- **Fiber optic internet and electronic check payments** increase churn
- The model treats men and women similarly; senior citizens are flagged more often, in line with their higher real churn rate

## How to run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
jupyter notebook Telco_Churn_Project_Usman_Ali_Final.ipynb
```

Then run all cells from top to bottom.

## Author

**Usman Ali**, MSc Sustainable Product Creation, University of Luxembourg
[LinkedIn](https://www.linkedin.com/in/usman-ali)
