"""Repeated stratified 5x5 CV, leave-one-modality-out ablation, temporal hold-out and
missing-modality robustness on the synthetic benchmark. All numbers written to ../results/.
Hyperparameters for the two neural fusion models were fixed beforehand on an inner
validation split of the training portion of one preliminary five-fold split."""
import json, time
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, StackingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             roc_auc_score, brier_score_loss)
from common import load, standardize, FusionNet, MODS

import os
from common import ROOT
OUT = str(ROOT / "results")
os.makedirs(OUT, exist_ok=True)
df, Xdf, y, year, SL, NAMES = load()
X = Xdf.values

ATT = dict(fusion="attention", enc="mlp", d=8, heads=2, lr=3e-3, wd=1e-2, epochs=3000, patience=200)
CAT = dict(fusion="concat", enc="linear", d=8, heads=2, lr=1e-2, wd=1e-2, epochs=3000, patience=200)


def cols(mods):
    return np.concatenate([np.arange(*SL[m]) for m in mods])


def sel(mods):
    c = cols(mods)
    return FunctionTransformer(lambda Z, c=c: Z[:, c])


def lr_model(mods=MODS):
    return make_pipeline(sel(mods), LogisticRegression(max_iter=5000))


def models():
    late = StackingClassifier(
        estimators=[(m, lr_model([m])) for m in MODS],
        final_estimator=LogisticRegression(max_iter=5000), cv=5, stack_method="predict_proba")
    return {
        "Majority class": lambda s: DummyClassifier(strategy="most_frequent"),
        "Numerical-only (LR)": lambda s: lr_model(["num"]),
        "Textual-only (LR)": lambda s: lr_model(["txt"]),
        "Visual-only (LR)": lambda s: lr_model(["img"]),
        "Blockchain-only (LR)": lambda s: lr_model(["bc"]),
        "Early fusion: logistic regression": lambda s: lr_model(),
        "Early fusion: gradient boosting": lambda s: HistGradientBoostingClassifier(random_state=s),
        "Early fusion: MLP": lambda s: MLPClassifier((64, 32), alpha=1e-1, early_stopping=False,
                                                     max_iter=300, random_state=s),
        "Late fusion (stacked)": lambda s: late,
        "Intermediate fusion, no attention": lambda s: FusionNet(SL, seed=s, **CAT),
        "Self-attention fusion (proposed)": lambda s: FusionNet(SL, seed=s, **ATT),
    }


def metrics(yt, p):
    yh = (p >= 0.5).astype(int)
    return dict(acc=accuracy_score(yt, yh), bal_acc=balanced_accuracy_score(yt, yh),
                macro_f1=f1_score(yt, yh, average="macro"), auc=roc_auc_score(yt, p),
                brier=brier_score_loss(yt, p))


def nb_ttest(d, n_tr, n_te):
    """Nadeau-Bengio corrected resampled t-test for repeated k-fold CV."""
    d = np.asarray(d); J = len(d)
    var = d.var(ddof=1)
    t = d.mean() / np.sqrt((1 / J + n_te / n_tr) * var) if var > 0 else np.inf
    p = 2 * stats.t.sf(abs(t), J - 1)
    return t, p


def main():
    rows, abl = [], []
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    t0 = time.time()
    for k, (tr, te) in enumerate(rskf.split(X, y)):
        Xtr, Xte = standardize(X[tr], X[te])
        for name, mk in models().items():
            m = mk(k).fit(Xtr, y[tr]); p = m.predict_proba(Xte)[:, 1]
            rows.append(dict(fold=k, model=name, **metrics(y[te], p)))
        # leave-one-modality-out ablation (retrained from scratch), proposed model and LR
        for drop in MODS:
            keep = [m for m in MODS if m != drop]
            fa = FusionNet(SL, mods=keep, seed=k, **ATT).fit(Xtr, y[tr])
            abl.append(dict(fold=k, model="Self-attention fusion (proposed)", without=drop,
                            **metrics(y[te], fa.predict_proba(Xte)[:, 1])))
            fl = lr_model(keep).fit(Xtr, y[tr])
            abl.append(dict(fold=k, model="Early fusion: logistic regression", without=drop,
                            **metrics(y[te], fl.predict_proba(Xte)[:, 1])))
        print(f"fold {k+1}/25 done, {time.time()-t0:.0f}s", flush=True)
    R = pd.DataFrame(rows); R.to_csv(f"{OUT}/cv_folds.csv", index=False)
    A = pd.DataFrame(abl); A.to_csv(f"{OUT}/ablation_folds.csv", index=False)


if __name__ == "__main__":
    main()
