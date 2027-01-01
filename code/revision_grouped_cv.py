# -*- coding: utf-8 -*-
"""
Cross-validation grouped by food description AND nutrient profile (Table 2), and the paired
comparison of the predicted class with the "always NOVA 4" rule (exact McNemar test, Section 4).

Records that share a description or an identical six-nutrient profile are linked, and each connected
component is kept in one fold. The stricter grouping is compared with grouping by description alone.

    python revision_grouped_cv.py <training_csv> <scores_csv> <out_dir>

training_csv : GroceryDB_training_dataset_SRFNDSS_2001_2018_NOVA123_multi_compositions_12Nutrients.csv
scores_csv   : results/revision/carb_turkey_scores.csv (columns NOVA_orig, OFF_nova_group)
"""
import os
import sys

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

P6 = ["Protein", "Total Fat", "Carbohydrate", "Sugars, total", "Sodium", "Fatty acids, total saturated"]
P7 = P6 + ["Fiber, total dietary"]
# column order matters: the forests draw candidate features by position
P12 = ["Protein", "Total Fat", "Carbohydrate", "Sugars, total", "Fiber, total dietary", "Calcium", "Iron",
       "Sodium", "Vitamin C", "Cholesterol", "Fatty acids, total saturated", "Total Vitamin A"]
PANELS = {"12P": P12, "7P": P7, "6P": P6}
SEEDS = (42, 1, 2)


def linked_groups(a, b):
    """Connected components of the bipartite graph description - nutrient profile."""
    n, m = a.max() + 1, b.max() + 1
    graph = coo_matrix((np.ones(len(a)), (a, b + n)), shape=(n + m, n + m))
    return connected_components(graph, directed=False)[1][a]


def grouped_cv(training_csv, out_dir):
    tr = pd.read_csv(training_csv)
    y = tr.novaclass.astype(int).values
    onehot = np.eye(4)[y - 1]
    description = pd.factorize(tr["Main food description"])[0]
    profile = {k: tr.groupby(c, dropna=False, sort=False).ngroup().values for k, c in PANELS.items()}
    groupings = {"description": description, "description_and_profile": linked_groups(description, profile["6P"])}
    for name, g in groupings.items():
        print(f"{name}: {len(np.unique(g))} groups, {len(y)} records")
    rows = []
    for seed in SEEDS:
        for name, g in groupings.items():
            folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(tr, y, g))
            for panel, cols in PANELS.items():
                X, prob, seen = tr[cols].values, np.zeros((len(y), 4)), np.zeros(len(y), bool)
                for a, b in folds:
                    Xs, ys = SMOTE(random_state=42).fit_resample(X[a], y[a])
                    rf = RandomForestClassifier(300, max_features="sqrt", max_depth=260, random_state=42, n_jobs=-1)
                    prob[b] = rf.fit(Xs, ys).predict_proba(X[b])
                    seen[b] = np.isin(profile[panel][b], profile[panel][a])
                pred = prob.argmax(1) + 1
                rows.append(dict(grouping=name, panel=panel, seed=seed, accuracy=accuracy_score(y, pred),
                                 balanced_accuracy=balanced_accuracy_score(y, pred),
                                 macro_F1=f1_score(y, pred, average="macro"),
                                 **{f"AUC_NOVA{k + 1}": roc_auc_score(onehot[:, k], prob[:, k]) for k in range(4)},
                                 share_test_records_with_profile_in_training=seen.mean()))
                print(rows[-1], flush=True)
    res = pd.DataFrame(rows)
    res.round(4).to_csv(os.path.join(out_dir, "grouped_cv_by_seed.csv"), index=False)
    mean = res.drop(columns="seed").groupby(["grouping", "panel"]).mean()
    mean.round(4).to_csv(os.path.join(out_dir, "grouped_cv_mean.csv"))
    print(mean.round(3).to_string())


def mcnemar_vs_majority(scores_csv, out_dir):
    s = pd.read_csv(scores_csv).dropna(subset=["OFF_nova_group"])
    model, rule = s.NOVA_orig == s.OFF_nova_group, s.OFF_nova_group == 4
    b, c, n = int((model & ~rule).sum()), int((~model & rule).sum()), len(s)
    diff = (b - c) / n
    se = np.sqrt(b + c - (b - c) ** 2 / n) / n
    out = pd.DataFrame([dict(n=n, model_accuracy=model.mean(), always_NOVA4_accuracy=rule.mean(),
                             only_model_correct=b, only_rule_correct=c, difference=diff,
                             ci95_low=diff - 1.96 * se, ci95_high=diff + 1.96 * se,
                             exact_p=binomtest(min(b, c), b + c, 0.5).pvalue)])
    out.round(4).to_csv(os.path.join(out_dir, "mcnemar_vs_always_NOVA4.csv"), index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    os.makedirs(sys.argv[3], exist_ok=True)
    mcnemar_vs_majority(sys.argv[2], sys.argv[3])
    grouped_cv(sys.argv[1], sys.argv[3])
