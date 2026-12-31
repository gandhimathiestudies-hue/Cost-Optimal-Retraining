# Cost-Optimal Retraining Policy for Distributed Random Forest

## Project Overview

This project aims to develop and evaluate a cost-optimal retraining policy for Random Forest models used in dynamic data environments.

Machine learning models may experience concept drift when incoming data patterns change over time. Frequent retraining increases computational expenses, whereas delayed retraining can reduce prediction performance.

This project compares different retraining strategies to identify an approach that balances prediction performance and retraining costs.

## Objectives

- Develop a Random Forest-based classification model.
- Handle class imbalance in transaction data.
- Evaluate different model retraining strategies.
- Minimize fraud detection costs and retraining expenses.
- Compare model performance using precision, recall and total cost.
- Identify an effective retraining strategy.

## Dataset

**Dataset name:** IBM Credit Card Transactions Dataset

**Source:** https://www.kaggle.com/datasets/ealtman2019/credit-card-transactions

The dataset contains credit card transaction records, including transaction amounts, dates, merchant information and fraud labels.

The target variable is `Is Fraud?`.

## Methodology

1. Load and preprocess the transaction dataset.
2. Handle class imbalance using fraud sampling and genuine transaction sampling.
3. Train a Random Forest classifier.
4. Use a rolling 24-month training window.
5. Optimize the classification threshold using the preceding month's data.
6. Evaluate different retraining policies.
7. Calculate prediction costs and retraining expenses.
8. Compare the total costs of all strategies.

## Retraining Strategies

The following strategies are evaluated:

- Monthly Retraining
- Quarterly Retraining
- Yearly Retraining
- Cost-Aware Retraining
- Recall-Drop-Based Retraining
- PSI-Based Retraining
- Never Retraining

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook

## Evaluation Metrics

- Precision
- Recall
- Prediction Cost
- Number of Model Fits
- Total Cost

The total cost includes prediction-related expenses and model retraining expenses.

## Experimental Results

| Retraining Policy | Prediction Cost | Model Fits | Mean Recall | Mean Precision | Total Cost |
|---|---:|---:|---:|---:|---:|
| Cost-Aware | 664681.1 | 33 | 0.6888 | 0.3834 | 691081.1 |
| Monthly | 664984.0 | 60 | 0.6929 | 0.3843 | 712984.0 |
| Quarterly | 704491.9 | 20 | 0.6809 | 0.3832 | 720491.9 |
| Recall Drop | 791867.0 | 5 | 0.5917 | 0.2995 | 795867.0 |
| Yearly | 955296.4 | 5 | 0.6054 | 0.3511 | 959296.4 |
| PSI | 1235989.0 | 20 | 0.3353 | 0.1195 | 1251989.0 |
| Never | 1580213.0 | 1 | 0.0265 | 0.3317 | 1581013.0 |

**Key Finding:** Cost-Aware Retraining achieved the lowest total cost among the evaluated strategies.

## Project Structure

```text
Cost-Optimal-Retraining/
│
├── dataset/
│   └── credit_card_transactions-ibm_v2.csv
│
├── notebooks/
│   └── (place experiment notebooks here)
│
├── results/
│   ├── graphs/
│   │   └── 01_total_cost.png ... 12_tradeoff.png
│   ├── monthly_results.csv
│   └── policy_summary.csv
│
├── src/
│   ├── make_graphs.py
│   └── retrain.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Execution

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Cost-Optimal-Retraining
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset from Kaggle and place it in the appropriate dataset folder.

Run the experiment:

```bash
python src/main.py
```

If using Jupyter Notebook:

```bash
jupyter notebook
```

Open the experiment notebook and execute its cells.

## Conclusion

The experimental results show that cost-aware retraining can reduce overall expenses while maintaining competitive fraud detection performance. The project demonstrates the importance of considering both prediction-related costs and model retraining expenses when designing adaptive machine learning systems.

## Team Members

- A. Gandhimathi
- Jayasree Sridhar Bhuvaneswari

## Course

Big Data Analytics (22AIE)