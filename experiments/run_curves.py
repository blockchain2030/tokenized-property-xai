"""Recompute deletion/insertion curves (mean over explained cases) for Fig. 5 and the
top-5 overlap for logistic regression. Same models, seeds and explained cases as run_xai.py."""
import json, itertools
import numpy as np, pandas as pd, shap
from common import FusionNet, standardize
from run_cv import lr_model, ATT, SL, X, y, year, OUT

rng = np.random.RandomState(0)
tr = np.where(year == 2024)[0]; te = np.where(year == 2025)[0]
Xtr, Xte = standardize(X[tr], X[te])
# identical construction order to run_xai.py so rng draws match
att = [FusionNet(SL, seed=s, **ATT).fit(Xtr, y[tr]) for s in range(5)]
lr = lr_model().fit(Xtr, y[tr])
bg = Xtr[rng.choice(len(Xtr), 50, replace=False)]
ex_idx = rng.choice(len(Xte), 150, replace=False); Xe = Xte[ex_idx]

def shap_vals(f, seed=0):
    e = shap.PermutationExplainer(f, shap.maskers.Independent(bg, max_samples=50), seed=seed)
    return e(Xe, max_evals=2 * X.shape[1] + 1 + 300, silent=True).values

f_att = lambda Z: att[0].predict_proba(Z)[:, 1]
f_lr = lambda Z: lr.predict_proba(Z)[:, 1]
M = X.shape[1]

def mean_curves(f, order_fn):
    D, I = [], []
    for i in range(len(Xe)):
        x = Xe[i]; base = np.zeros_like(x); cls = int(f(x[None])[0] >= 0.5)
        o = order_fn(i)
        Zd = np.repeat(x[None], M + 1, 0); Zi = np.repeat(base[None], M + 1, 0)
        for k in range(1, M + 1):
            Zd[k:, o[k-1]] = 0.0; Zi[k:, o[k-1]] = x[o[k-1]]
        pd_, pi_ = f(Zd), f(Zi)
        if cls == 0: pd_, pi_ = 1 - pd_, 1 - pi_
        D.append(pd_); I.append(pi_)
    return np.mean(D, 0), np.mean(I, 0)

out = {}
for name, f in [("proposed", f_att), ("lr", f_lr)]:
    S = shap_vals(f)
    d, i = mean_curves(f, lambda k: np.argsort(-np.abs(S[k])))
    rd, ri = zip(*[mean_curves(f, lambda k, r=r: np.random.RandomState(100 + r + k).permutation(M)) for r in range(5)])
    out[name] = dict(del_shap=d.tolist(), ins_shap=i.tolist(),
                     del_rand=np.mean(rd, 0).tolist(), ins_rand=np.mean(ri, 0).tolist(),
                     del_auc_shap=float(np.trapezoid(d, dx=1/M)), del_auc_rand=float(np.trapezoid(np.mean(rd, 0), dx=1/M)),
                     ins_auc_shap=float(np.trapezoid(i, dx=1/M)), ins_auc_rand=float(np.trapezoid(np.mean(ri, 0), dx=1/M)))
    if name == "lr":
        Ss = [S] + [shap_vals(f, seed=s) for s in (1, 2)]
        def jac(A, B, k=5):
            return np.mean([len(set(np.argsort(-np.abs(a))[:k]) & set(np.argsort(-np.abs(b))[:k])) /
                            len(set(np.argsort(-np.abs(a))[:k]) | set(np.argsort(-np.abs(b))[:k])) for a, b in zip(A, B)])
        out["lr_explainer_seed_top5_jaccard"] = float(np.mean([jac(Ss[a], Ss[b]) for a, b in itertools.combinations(range(3), 2)]))
json.dump(out, open(f"{OUT}/faithfulness_curves.json", "w"))
print({k: (round(v, 4) if isinstance(v, float) else {kk: round(vv, 4) for kk, vv in v.items() if 'auc' in kk}) for k, v in out.items()})
