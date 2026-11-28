"""Aggregate fold-level results into summary tables with corrected significance tests."""
import numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests
from run_cv import nb_ttest, OUT

R = pd.read_csv(f"{OUT}/cv_folds.csv")
order = list(dict.fromkeys(R.model))
S = R.groupby("model", sort=False).agg(['mean', 'std'])
summ = pd.DataFrame({k: S[k]['mean'] for k in ["acc", "bal_acc", "macro_f1", "auc", "brier"]})
summ["auc_sd"] = S["auc"]["std"]; summ["bal_acc_sd"] = S["bal_acc"]["std"]
summ = summ.loc[order]
n_tr, n_te = 1000, 250

def compare(ref, metric="auc"):
    out = []
    a = R[R.model == ref].sort_values("fold")[metric].values
    for m in order:
        if m == ref: continue
        b = R[R.model == m].sort_values("fold")[metric].values
        d = a - b
        t, p = nb_ttest(d, n_tr, n_te)
        out.append(dict(reference=ref, other=m, metric=metric, mean_diff=d.mean(), t=t, p=p))
    o = pd.DataFrame(out)
    o["p_holm"] = multipletests(o.p, method="holm")[1]
    return o

C1 = compare("Self-attention fusion (proposed)")
C2 = compare("Early fusion: logistic regression")
summ.to_csv(f"{OUT}/cv_summary.csv"); pd.concat([C1, C2]).to_csv(f"{OUT}/cv_tests.csv", index=False)

A = pd.read_csv(f"{OUT}/ablation_folds.csv")
full = R[R.model.isin(A.model.unique())].assign(without="none")
AA = pd.concat([full, A]).groupby(["model", "without"])[["auc", "bal_acc", "macro_f1"]].mean()
AA.to_csv(f"{OUT}/ablation_summary.csv")
pd.set_option("display.width", 200)
print(summ.round(3).to_string()); print(C1.round(4).to_string()); print(C2.round(4).to_string()); print(AA.round(3).to_string())
