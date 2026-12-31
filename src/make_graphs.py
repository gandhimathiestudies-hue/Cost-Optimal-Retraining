"""Draw result graphs.  Usage: python make_graphs.py result_6"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIT_COST = 800
folder = sys.argv[1] if len(sys.argv) > 1 else "result_6"
out = os.path.join(folder, "graphs")
os.makedirs(out, exist_ok=True)
res = pd.read_csv(f"{folder}/monthly_results.csv")
s = pd.read_csv(f"{folder}/policy_summary.csv").set_index("policy").sort_values("total_cost")


def save(name, title, ylabel, legend=False):
    plt.title(title)
    plt.ylabel(ylabel)
    if legend:
        plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(f"{out}/{name}.png", dpi=200)
    plt.close()


def bar(data, name, title, ylabel, **kw):
    data.plot.bar(figsize=(10, 5), rot=30, **kw)
    plt.xlabel("")
    save(name, title, ylabel)


def lines(table, name, title, ylabel):
    table.plot(figsize=(13, 6), linewidth=1.3)
    plt.xlabel("Month")
    save(name, title, ylabel, True)


bar(s["total_cost"], "01_total_cost", "Total cost by policy", "Cost ($)")
parts = pd.DataFrame({"Prediction cost": s["prediction_cost"],
                      "Retraining cost": s["fits"] * FIT_COST})
bar(parts, "02_cost_breakdown", "Prediction and retraining cost", "Cost ($)", stacked=True)
bar(s["fits"], "03_model_fits", "Model fits (initial fit included)", "Fits")
bar(s[["mean_precision", "mean_recall"]], "04_precision_recall",
    "Mean monthly precision and recall", "Score")

monthly = res.pivot(index="month", columns="policy", values="cost")
lines(monthly, "05_monthly_cost", "Monthly prediction cost", "Cost ($)")
fits = res.pivot(index="month", columns="policy", values="fit")
lines(monthly.cumsum() + fits.cumsum() * FIT_COST, "06_cumulative_cost",
      "Cumulative total cost", "Cost ($)")
lines(res.pivot(index="month", columns="policy", values="recall").rolling(3, min_periods=1).mean(),
      "07_recall_trend", "Recall, 3-month average (months with fraud)", "Recall")
lines(res[res.policy == "PSI"].set_index("month")[["psi_amount", "psi_MCC", "psi_chip"]],
      "08_psi_values", "PSI per feature (threshold 0.20)", "PSI")

res[res.policy == "Monthly"].set_index("month")["frauds"].plot.bar(figsize=(13, 5))
plt.xticks(np.arange(0, res.month.nunique(), 6), sorted(res.month.unique())[::6], rotation=45)
save("09_fraud_per_month", "Sampled fraud cases per month", "Fraud cases")

plt.figure(figsize=(13, 5))
for i, p in enumerate(s.index):
    r = res[res.policy == p].reset_index(drop=True)
    x = r.index[r.fit == 1]
    plt.scatter(x, [i] * len(x), marker="|", s=250)
months = sorted(res.month.unique())
plt.xticks(range(0, len(months), 6), months[::6], rotation=45)
plt.yticks(range(len(s)), s.index)
save("10_retrain_timeline", "When each policy retrained", "")

prices = np.linspace(0, 10000, 101)
plt.figure(figsize=(10, 6))
for p, r in s.iterrows():
    if p in ("Monthly", "Quarterly", "Cost-Aware", "Recall Drop", "Yearly"):
        plt.plot(prices, r.prediction_cost + r.fits * prices, label=p)
plt.axvline(FIT_COST, color="grey", linestyle="--")
plt.xlabel("Assumed cost per model fit ($)")
save("11_price_sensitivity", "Total cost if a fit were priced differently", "Cost ($)", True)

plt.figure(figsize=(9, 6))
plt.scatter(s.fits, s.total_cost)
for p, r in s.iterrows():
    plt.annotate(p, (r.fits, r.total_cost), fontsize=9)
plt.xlabel("Model fits")
save("12_tradeoff", "Total cost against retraining effort", "Cost ($)")
print("Saved 12 graphs in", out)
