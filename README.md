# IncomeInsight: Annual Income Classification

A machine learning project that predicts whether a person earns more than $50K a year, using census data.

**Team:** Neural Nexus (Team 18), Don Bosco Institute of Technology, Bengaluru

## Dataset
[UCI Adult (Census Income)](https://archive.ics.uci.edu/dataset/2/adult): 48,842 rows, 14 features and 1 target (`income`).

## Steps
1. Cleaned the income labels and removed duplicates (41,046 rows left)
2. Dropped `fnlwgt`, `education` and `relationship`
3. Checked outliers and log-transformed capital gain and loss
4. Visualised income by sex and race
5. Label encoding and 80/20 train-test split
6. Trained 3 models and tuned Random Forest with RandomizedSearchCV

## Results

| Model | CV Accuracy |
|---|---|
| Logistic Regression | 0.81 |
| Decision Tree | 0.79 |
| Random Forest | 0.83 |

**Tuned Random Forest on test data**

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| 0.86 | 0.79 | 0.63 | 0.70 |

Precision, recall and F1 are for the `>50K` class.

## Tech Stack
Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn

## How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn ucimlrepo jupyter
jupyter notebook hackothan_1.ipynb
```
Then run all cells from the top.

## Future Work
- Handle class imbalance and use a stratified split
- Audit model fairness across sex and race
