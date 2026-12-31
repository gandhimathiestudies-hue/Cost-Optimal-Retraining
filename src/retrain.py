"""Cost-sensitive Random Forest retraining experiment (corrected).

Tune on earlier years:  python retrain_fixed.py --csv data.csv --start-year 2012 --end-year 2014 --multiplier 1
Report on later years:  python retrain_fixed.py --csv data.csv --start-year 2015 --end-year 2019 --multiplier <chosen>
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import FeatureHasher

FIT_COST = 800.0              # 500 training + 300 overhead
SAMPLE_FRAC = 0.03
SEED = 42
WINDOW = 24                   # training months
THRESHOLDS = [.005, .01, .02, .04, .07, .1, .15, .2, .3, .4, .5, .7]
CATS = ["Use Chip", "MCC", "Zip", "Merchant State", "Merchant City",
        "Merchant Name", "Errors?", "User", "Card"]
POLICIES = ["Monthly", "Quarterly", "Yearly", "Cost-Aware",
            "Recall Drop", "PSI", "Never"]


def load(path, first_year, last_year):
    rng = np.random.default_rng(SEED)
    parts = []
    for c in pd.read_csv(path, chunksize=500000, low_memory=False):
        c = c[c["Year"].between(first_year, last_year)]
        fraud = c["Is Fraud?"].astype(str).str.lower().eq("yes")
        genuine = c[~fraud]
        n = int(len(genuine) * SAMPLE_FRAC)
        keep = genuine.iloc[rng.choice(len(genuine), n, replace=False)]
        parts += [c[fraud], keep]
    df = pd.concat(parts, ignore_index=True)
    df["period"] = df["Year"] * 12 + df["Month"] - 1
    return df.sort_values("period").reset_index(drop=True)


def features(df):
    amount = pd.to_numeric(df["Amount"].astype(str).str.replace(r"[$,]", "", regex=True),
                           errors="coerce").fillna(0).abs()
    hm = df["Time"].astype(str).str.extract(r"(\d+):(\d+)").astype(float).fillna(0)
    weekday = pd.to_datetime(df[["Year", "Month", "Day"]].rename(columns=str.lower)).dt.weekday
    num = np.column_stack([amount, hm[0], hm[1], df["Day"], weekday, df["Month"]])
    cat = df[CATS].fillna("UNKNOWN").astype(str)
    rows = ([f"{c}={v}" for c, v in zip(CATS, r)]
            for r in cat.itertuples(index=False, name=None))
    hashed = FeatureHasher(2 ** 16, input_type="string", alternate_sign=False).transform(rows)
    X = hstack([csr_matrix(num.astype(np.float32)), hashed], format="csr", dtype=np.float32)
    psi = {"amount": amount.to_numpy(), "MCC": cat["MCC"].to_numpy(),
           "chip": cat["Use Chip"].to_numpy()}
    return X, amount.to_numpy(), psi


def cost(y, pred, amt, w):
    missed = (y == 1) & (pred == 0)
    alarm = (y == 0) & (pred == 1)
    return float(np.sum((amt[missed] + 25) * w[missed]) + np.sum(5 * w[alarm]))


def psi_value(ref, cur, numeric):
    if numeric:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))
        edges[0], edges[-1] = -np.inf, np.inf
        a = np.histogram(ref, edges)[0] / len(ref)
        b = np.histogram(cur, edges)[0] / len(cur)
    else:
        a = pd.Series(ref).value_counts(normalize=True)
        b = pd.Series(cur).value_counts(normalize=True)
        a, b = a.align(b, fill_value=0)
        a, b = a.to_numpy(), b.to_numpy()
    a, b = np.maximum(a, 1e-4), np.maximum(b, 1e-4)
    return float(np.sum((b - a) * np.log(b / a)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--start-year", type=int, default=2015)
    ap.add_argument("--end-year", type=int, default=2019)
    ap.add_argument("--trees", type=int, default=60)
    ap.add_argument("--multiplier", type=float, default=1.0,
                    help="Cost-Aware retrains when losses since last fit >= multiplier x fit cost")
    ap.add_argument("--out", default="result_6")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # FIX 1: load earlier years so the first model has real history
    df = load(args.csv, args.start_year - 3, args.end_year)
    X, amt, psi = features(df)
    y = df["Is Fraud?"].astype(str).str.lower().eq("yes").astype(int).to_numpy()
    w = np.where(y == 1, 1.0, 1 / SAMPLE_FRAC)
    period = df["period"].to_numpy()
    cache = {}

    def fit(month):
        if month not in cache:
            tr = np.flatnonzero((period >= month - WINDOW - 1) & (period <= month - 2))
            va = np.flatnonzero(period == month - 1)
            if len(va) == 0 or len(np.unique(y[tr])) < 2:
                raise SystemExit(f"Not enough history before month {month}")
            model = RandomForestClassifier(n_estimators=args.trees, max_depth=16,
                                           min_samples_leaf=3, random_state=SEED, n_jobs=-1)
            model.fit(X[tr], y[tr], sample_weight=w[tr])
            p = model.predict_proba(X[va])[:, 1]
            costs = [cost(y[va], p >= t, amt[va], w[va]) for t in THRESHOLDS]
            best = int(np.argmin(costs))
            thr = THRESHOLDS[best]
            caught = ((p >= thr) & (y[va] == 1)).sum()
            cache[month] = dict(model=model, thr=thr, train=tr,
                                recall=caught / max(y[va].sum(), 1))
        return cache[month]

    months = [m for m in np.unique(period) if m >= args.start_year * 12]
    log = []
    for policy in POLICIES:
        cur, last, excess, recalls = None, None, 0.0, []
        for m in months:
            test = np.flatnonzero(period == m)
            psis = {k: 0.0 for k in psi}
            if cur is not None:
                psis = {k: psi_value(v[cur["train"]], v[test], k == "amount")
                        for k, v in psi.items()}
            recent = np.mean(recalls[-3:]) if len(recalls) >= 3 else None
            retrain = cur is None or {
                "Monthly": True,
                "Quarterly": m - last >= 3,
                "Yearly": m - last >= 12,
                "Never": False,
                # FIX 2: retrain once losses since the last fit justify a new one
                "Cost-Aware": excess >= args.multiplier * FIT_COST,
                # FIX 3: also fire when recall is simply too low, not only falling
                "Recall Drop": recent is not None
                and (recent < 0.30 or cur["recall"] - recent >= 0.05),
                # FIX 4: any single feature drifting is enough
                "PSI": max(psis.values()) >= 0.20,
            }[policy]
            if retrain:
                cur, last, excess, recalls = fit(m), m, 0.0, []

            p = cur["model"].predict_proba(X[test])[:, 1]
            pred = (p >= cur["thr"]).astype(int)
            c = cost(y[test], pred, amt[test], w[test])
            tp = int(((pred == 1) & (y[test] == 1)).sum())
            fp = float(w[test][(pred == 1) & (y[test] == 0)].sum())
            frauds = int(y[test].sum())
            recall = tp / frauds if frauds else np.nan
            if frauds:                     # FIX 5: skip months with no fraud
                recalls.append(recall)
            excess += c                    # losses since the last fit
            log.append(dict(policy=policy, month=f"{m // 12}-{m % 12 + 1:02d}",
                            frauds=frauds, recall=recall,
                            precision=tp / (tp + fp) if tp + fp else 0.0,
                            cost=c, fit=int(retrain), threshold=cur["thr"],
                            excess=excess, **{f"psi_{k}": v for k, v in psis.items()}))
        print("finished", policy, flush=True)

    res = pd.DataFrame(log)
    res.to_csv(f"{args.out}/monthly_results.csv", index=False)
    s = res.groupby("policy").agg(prediction_cost=("cost", "sum"), fits=("fit", "sum"),
                                  mean_recall=("recall", "mean"),
                                  mean_precision=("precision", "mean"))
    s["total_cost"] = s["prediction_cost"] + s["fits"] * FIT_COST
    s = s.sort_values("total_cost")
    s.to_csv(f"{args.out}/policy_summary.csv")
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()