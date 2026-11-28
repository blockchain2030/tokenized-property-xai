"""Temporal hold-out (train 2024 -> test 2025), missing-modality robustness, SHAP
attributions, deletion/insertion faithfulness, explanation stability, attention weights,
parameter count and CPU latency. Outputs to ../results/."""
import time, json, itertools
import numpy as np, pandas as pd
import shap
from scipy.stats import spearmanr
from common import load, standardize, FusionNet, MODS, MOD_NAMES
from run_cv import models, metrics, lr_model, ATT, CAT, SL, X, y, year, Xdf, OUT

rng = np.random.RandomState(0)
tr = np.where(year == 2024)[0]; te = np.where(year == 2025)[0]
Xtr, Xte = standardize(X[tr], X[te])
FEATS = list(Xdf.columns)
STOCH = {"Early fusion: gradient boosting", "Early fusion: MLP",
         "Intermediate fusion, no attention", "Self-attention fusion (proposed)"}

# ---------- 1. temporal hold-out ----------
rows = []
for name, mk in models().items():
    seeds = range(5) if name in STOCH else [0]
    for s in seeds:
        m = mk(s).fit(Xtr, y[tr])
        rows.append(dict(model=name, seed=s, **metrics(y[te], m.predict_proba(Xte)[:, 1])))
T = pd.DataFrame(rows); T.to_csv(f"{OUT}/temporal_holdout.csv", index=False)
print(T.groupby("model", sort=False).mean(numeric_only=True).round(3).to_string(), flush=True)

# ---------- 2. missing modality at inference (no retraining) ----------
att = [FusionNet(SL, seed=s, **ATT).fit(Xtr, y[tr]) for s in range(5)]
lr = lr_model().fit(Xtr, y[tr])
miss = []
for drop in [None] + MODS:
    mask = [0.0 if m == drop else 1.0 for m in MODS]
    aucs = [metrics(y[te], a.predict_proba(Xte, mask=mask)[:, 1]) for a in att]
    Xi = Xte.copy()
    if drop: Xi[:, SL[drop][0]:SL[drop][1]] = 0.0   # mean imputation (standardized space)
    ml = metrics(y[te], lr.predict_proba(Xi)[:, 1])
    miss.append(dict(missing=MOD_NAMES.get(drop, "None"),
                     att_auc=np.mean([a["auc"] for a in aucs]), att_bal=np.mean([a["bal_acc"] for a in aucs]),
                     lr_auc=ml["auc"], lr_bal=ml["bal_acc"]))
M = pd.DataFrame(miss); M.to_csv(f"{OUT}/missing_modality.csv", index=False); print(M.round(3), flush=True)

# ---------- 3. SHAP ----------
bg = Xtr[rng.choice(len(Xtr), 50, replace=False)]
ex_idx = rng.choice(len(Xte), 150, replace=False); Xe = Xte[ex_idx]


def shap_vals(f, seed=0):
    e = shap.PermutationExplainer(f, shap.maskers.Independent(bg, max_samples=50), seed=seed)
    return e(Xe, max_evals=2 * X.shape[1] + 1 + 300, silent=True).values


f_att = lambda Z: att[0].predict_proba(Z)[:, 1]
f_lr = lambda Z: lr.predict_proba(Z)[:, 1]
t0 = time.time()
S_att = shap_vals(f_att); S_lr = shap_vals(f_lr)
print("shap time", round(time.time() - t0), flush=True)
g_att = np.abs(S_att).mean(0); g_lr = np.abs(S_lr).mean(0)
G = pd.DataFrame({"feature": FEATS, "modality": [MOD_NAMES[m] for m in MODS for _ in range(SL[m][1]-SL[m][0])],
                  "meanabs_shap_proposed": g_att, "meanabs_shap_lr": g_lr}).sort_values("meanabs_shap_proposed", ascending=False)
G.to_csv(f"{OUT}/shap_global.csv", index=False)
mod_share = G.groupby("modality")[["meanabs_shap_proposed", "meanabs_shap_lr"]].sum()
mod_share = mod_share / mod_share.sum()
mod_share.to_csv(f"{OUT}/shap_modality_share.csv")
rho_models = spearmanr(g_att, g_lr).correlation

# ---------- 4. deletion / insertion faithfulness ----------

def curves(f, Xs, S, order_fn):
    dels, inss = [], []
    for i in range(len(Xs)):
        x = Xs[i]; base = np.zeros_like(x)
        p0 = f(x[None])[0]; cls = int(p0 >= 0.5)
        order = order_fn(i)
        Zd = np.repeat(x[None], len(order) + 1, 0); Zi = np.repeat(base[None], len(order) + 1, 0)
        for k in range(1, len(order) + 1):
            Zd[k:, order[k-1]] = base[order[k-1]]; Zi[k:, order[k-1]] = x[order[k-1]]
        pd_ = f(Zd); pi_ = f(Zi)
        if cls == 0: pd_, pi_ = 1 - pd_, 1 - pi_
        dels.append(np.trapezoid(pd_, dx=1 / len(order))); inss.append(np.trapezoid(pi_, dx=1 / len(order)))
    return np.mean(dels), np.mean(inss)

faith = []
for label, f, S in [("Self-attention fusion (proposed)", f_att, S_att), ("Early fusion: logistic regression", f_lr, S_lr)]:
    d_s, i_s = curves(f, Xe, S, lambda i: np.argsort(-np.abs(S[i])))
    rnd = [curves(f, Xe, S, lambda i, r=r: np.random.RandomState(100 + r + i).permutation(X.shape[1])) for r in range(5)]
    faith.append(dict(model=label, order="SHAP", deletion_auc=d_s, insertion_auc=i_s))
    faith.append(dict(model=label, order="Random (mean of 5)", deletion_auc=np.mean([r[0] for r in rnd]),
                      insertion_auc=np.mean([r[1] for r in rnd])))
F = pd.DataFrame(faith); F.to_csv(f"{OUT}/faithfulness.csv", index=False); print(F.round(3), flush=True)

# ---------- 5. stability ----------
# (a) across explainer sampling seeds, same model; (b) across 5 independently trained models
S_seed = [S_att] + [shap_vals(f_att, seed=s) for s in (1, 2)]
G_models = [g_att] + [np.abs(shap_vals(lambda Z, a=a: a.predict_proba(Z)[:, 1])).mean(0) for a in att[1:]]
S_models_lr = [S_lr] + [shap_vals(f_lr, seed=s) for s in (1, 2)]

def topk_jacc(A, B, k=5):
    out = []
    for a, b in zip(A, B):
        sa = set(np.argsort(-np.abs(a))[:k]); sb = set(np.argsort(-np.abs(b))[:k])
        out.append(len(sa & sb) / len(sa | sb))
    return np.mean(out)

def inst_rho(A, B):
    return np.mean([spearmanr(np.abs(a), np.abs(b)).correlation for a, b in zip(A, B)])

pairs_seed = list(itertools.combinations(range(3), 2))
pairs_mod = list(itertools.combinations(range(5), 2))
stab = dict(
    proposed_explainer_seed_instance_rho=np.mean([inst_rho(S_seed[a], S_seed[b]) for a, b in pairs_seed]),
    proposed_explainer_seed_top5_jaccard=np.mean([topk_jacc(S_seed[a], S_seed[b]) for a, b in pairs_seed]),
    lr_explainer_seed_instance_rho=np.mean([inst_rho(S_models_lr[a], S_models_lr[b]) for a, b in pairs_seed]),
    proposed_retrain_global_rho=np.mean([spearmanr(G_models[a], G_models[b]).correlation for a, b in pairs_mod]),
    proposed_retrain_global_rho_min=np.min([spearmanr(G_models[a], G_models[b]).correlation for a, b in pairs_mod]),
    proposed_vs_lr_global_rho=rho_models,
)
# attention weights received by each modality token (avg over heads, queries, instances, models)
Aw = np.mean([a.attention(Xte).mean(axis=(0, 1, 2)) for a in att], 0)
stab.update({f"attention_received_{m}": float(w) for m, w in zip(MODS, Aw)})
# parameter count and CPU latency (batch of 1)
a0 = att[0]; x1 = Xte[:1]; a0.predict_proba(x1)
t0 = time.perf_counter(); [a0.predict_proba(x1) for _ in range(500)]
stab["proposed_params"] = a0.n_params(); stab["proposed_cpu_latency_ms"] = (time.perf_counter() - t0) / 500 * 1000
json.dump({k: float(v) for k, v in stab.items()}, open(f"{OUT}/stability_misc.json", "w"), indent=2)
print(json.dumps({k: round(float(v), 4) for k, v in stab.items()}, indent=1))
print(mod_share.round(3))
