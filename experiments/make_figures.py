"""Publication figures (600 dpi PNG, single-column width 3.4 in) from the results files."""
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
R = str(ROOT / "results"); F = str(ROOT / "figures")
os.makedirs(F, exist_ok=True)
BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#9a9a9a", "#191919", "#555555"
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                     "axes.edgecolor": INK2, "axes.linewidth": 0.6, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.labelcolor": INK, "text.color": INK,
                     "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
W = 3.4
import io
def save(fig, path, target=3.35):
    for _ in range(3):
        buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=100); buf.seek(0)
        from PIL import Image as _I
        w = _I.open(buf).size[0] / 100.0
        if abs(w - target) < 0.03: break
        fw, fh = fig.get_size_inches(); k = target / w
        fig.set_size_inches(fw * k, fh * k)
    fig.savefig(path)
SHORT = {"Majority class": "Majority class", "Numerical-only (LR)": "Numerical only",
         "Textual-only (LR)": "Textual only", "Visual-only (LR)": "Visual only",
         "Blockchain-only (LR)": "Blockchain only",
         "Early fusion: logistic regression": "Early fusion: LR",
         "Early fusion: gradient boosting": "Early fusion: GB", "Early fusion: MLP": "Early fusion: MLP",
         "Late fusion (stacked)": "Late fusion", "Intermediate fusion, no attention": "No-attention fusion",
         "Self-attention fusion (proposed)": "Self-attention (proposed)"}
LR, PROP = "Early fusion: logistic regression", "Self-attention fusion (proposed)"


def clean(ax, grid_axis="x"):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color="#e3e3e3", lw=0.5); ax.set_axisbelow(True)


# ---------- Fig 1: framework diagram (top-to-bottom flow) ----------
def fig1():
    fig, ax = plt.subplots(figsize=(W, 3.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    def box(x, y, w, h, text, fc="#f4f7fb", ec="#5f7fa8", fs=6.6, bold=False, it=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.5", fc=fc, ec=ec, lw=0.7))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.15,
                fontweight="bold" if bold else "normal", style="italic" if it else "normal")
    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK2, mutation_scale=7))
    mods = ["Numerical\n10 features", "Textual\n16 features", "Visual\n2 features", "Blockchain\n8 features"]
    xs = [1, 26, 51, 76]
    for x, t in zip(xs, mods):
        box(x, 86, 23, 11, t)
        box(x + 3, 70, 17, 9, "MLP $f_m$ + $e_m$", fc="#fff6ef", ec="#c9773f", fs=6.4)
        arrow(x + 11.5, 85.4, x + 11.5, 79.6)
        arrow(x + 11.5, 69.4, 50 + (x + 11.5 - 50) * 0.35, 59.6)
    ax.text(100, 74.5, "encoders", fontsize=6, color=INK2, ha="right", va="center", rotation=90)
    box(18, 47, 64, 12, "Inter-modality self-attention fusion\n4 modality tokens, 2 heads, pre-LN transformer block", fc="#eef4ee", ec="#5b8f5b")
    arrow(50, 46.4, 50, 40.6)
    box(30, 30, 40, 10, "Decision head: $\\hat{y}$ = P(suitable)")
    arrow(40, 29.4, 25, 21.6); arrow(60, 29.4, 75, 21.6)
    box(1, 3, 47, 18, "Explanation\nSHAP attributions, attention weights,\nablation; faithfulness and\nstability checks", fc="#f7f7f7", ec="#8a8a8a", fs=6.3)
    box(52, 3, 47, 18, "Evaluation\n5×5 repeated CV, corrected t-tests,\nleave-one-modality-out ablation,\ntemporal hold-out, missing modality", fc="#f7f7f7", ec="#8a8a8a", fs=6.3)
    save(fig, f"{F}/fig1_framework.png"); plt.close(fig)


# ---------- Fig 2: fold-level ROC-AUC ----------
def fig2():
    cv = pd.read_csv(f"{R}/cv_folds.csv")
    order = (cv.groupby("model").auc.mean().sort_values()).index.tolist()
    order = [m for m in order if m != "Majority class"]
    fig, ax = plt.subplots(figsize=(W, 2.9))
    rng = np.random.RandomState(1)
    for i, m in enumerate(order):
        v = cv[cv.model == m].auc.values
        col = BLUE if m == LR else ORANGE if m == PROP else GRAY
        ax.boxplot(v, positions=[i], orientation="horizontal", widths=0.55, showfliers=False, patch_artist=True,
                   boxprops=dict(fc="white", ec=col, lw=0.8), medianprops=dict(color=col, lw=1.2),
                   whiskerprops=dict(color=col, lw=0.7), capprops=dict(color=col, lw=0.7))
        ax.scatter(v, i + rng.uniform(-0.18, 0.18, len(v)), s=5, color=col, alpha=0.75, lw=0, zorder=3)
        ax.text(1.003, i, f"{v.mean():.3f}", va="center", fontsize=7, color=INK)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([SHORT[m] for m in order])
    ax.set_xlim(0.4, 1.0); ax.set_xlabel("ROC-AUC on each of 25 test folds")
    ax.axvline(0.5, color="#bbbbbb", lw=0.6, ls=":"); ax.text(0.505, -0.9, "chance", fontsize=6.5, color=INK2)
    ax.text(1.003, len(order) - 0.2, "mean", fontsize=6.5, color=INK2)
    clean(ax); save(fig, f"{F}/fig2_fold_auc.png"); plt.close(fig)


# ---------- Fig 3: ablation ----------
def fig3():
    a = pd.read_csv(f"{R}/ablation_summary.csv")
    mods = [("txt", "Textual"), ("num", "Numerical"), ("img", "Visual"), ("bc", "Blockchain")]
    fig, ax = plt.subplots(figsize=(W, 1.9))
    y = np.arange(len(mods)); h = 0.36
    for j, (model, col, hatch, lab) in enumerate([(LR, BLUE, None, "Early fusion: LR"),
                                                   (PROP, ORANGE, "////", "Self-attention (proposed)")]):
        full = a[(a.model == model) & (a.without == "none")].auc.item()
        d = [a[(a.model == model) & (a.without == k)].auc.item() - full for k, _ in mods]
        bars = ax.barh(y + (j - 0.5) * h * 1.05, d, height=h, color=col, hatch=hatch, ec="white", lw=0.3, label=lab)
        for b, v in zip(bars, d):
            ax.text(v + (-0.004 if v < 0 else 0.004), b.get_y() + h / 2, f"{v:+.3f}", va="center",
                    ha="right" if v < 0 else "left", fontsize=6.5)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels([f"Without {n.lower()}" for _, n in mods]); ax.invert_yaxis()
    ax.set_xlim(-0.165, 0.06); ax.set_xlabel("Change in mean ROC-AUC vs. all four modalities")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, handlelength=1.2); clean(ax)
    save(fig, f"{F}/fig3_ablation.png"); plt.close(fig)


# ---------- Fig 4: SHAP global importance ----------
NICE = {"property_condition_score": "Property condition score", "whitepaper_risk_score": "Whitepaper risk score",
        "trading_volume_usd": "Trading volume", "rental_yield_pct": "Rental yield", "liquidity_ratio": "Liquidity ratio",
        "market_momentum": "Market momentum", "token_holder_concentration": "Holder concentration",
        "volatility_index": "Volatility index", "annual_rent_usd": "Annual rent",
        "disclosure_sentiment_Positive": "Sentiment: positive", "image_count": "Image count",
        "token_price_usd": "Token price", "monthly_transactions": "Monthly transactions",
        "property_value_usd": "Property value"}

def fig4():
    g = pd.read_csv(f"{R}/shap_global.csv")
    top_lr = g.sort_values("meanabs_shap_lr", ascending=False).feature.head(8).tolist()
    top_p = g.sort_values("meanabs_shap_proposed", ascending=False).feature.head(8).tolist()
    feats = top_lr + [f for f in top_p if f not in top_lr]
    gg = g.set_index("feature").loc[feats]
    fig, ax = plt.subplots(figsize=(W, 3.0))
    y = np.arange(len(feats)); h = 0.38
    ax.barh(y - h / 2 * 1.05, gg.meanabs_shap_lr, height=h, color=BLUE, ec="white", lw=0.3, label="Early fusion: LR")
    ax.barh(y + h / 2 * 1.05, gg.meanabs_shap_proposed, height=h, color=ORANGE, hatch="////", ec="white", lw=0.3,
            label="Self-attention (proposed)")
    labels = [NICE.get(f, f) for f in feats]
    ax.set_yticks(y); ax.set_yticklabels(labels); ax.invert_yaxis()
    ax.axhline(7.5, color="#bbbbbb", lw=0.6, ls="--")
    ax.text(0.138, 7.25, "label-relevant features above the line", fontsize=6.3, color=INK2, ha="right")
    ax.set_xlabel("Mean |SHAP value| (150 hold-out cases)"); ax.legend(frameon=False, loc="lower right")
    clean(ax); save(fig, f"{F}/fig4_shap.png"); plt.close(fig)


# ---------- Fig 5: deletion / insertion curves ----------
def fig5():
    c = json.load(open(f"{R}/faithfulness_curves.json"))
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.15), sharey=True)
    M = len(c["lr"]["del_shap"]) - 1; x = np.arange(M + 1)
    for ax, kind, title in [(axes[0], "del", "(a) Deletion (lower is better)"), (axes[1], "ins", "(b) Insertion (higher is better)")]:
        for key, col, lab in [("lr", BLUE, "LR"), ("proposed", ORANGE, "Proposed")]:
            ax.plot(x, c[key][f"{kind}_shap"], color=col, lw=1.1, label=f"{lab}, SHAP order")
            ax.plot(x, c[key][f"{kind}_rand"], color=col, lw=1.0, ls=(0, (2.5, 1.5)), label=f"{lab}, random order")
        ax.set_title(title, fontsize=7.5, loc="left"); ax.set_xlabel("Features removed / added")
        ax.set_xlim(0, M); ax.set_xticks([0, 12, 24, 36]); clean(ax, "y")
    axes[0].set_ylabel("P(predicted class)"); axes[0].set_ylim(0.5, 1.0)
    h, l = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(bottom=0.30, wspace=0.12)
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=6.8)
    save(fig, f"{F}/fig5_faithfulness.png"); plt.close(fig)


# ---------- Fig 6: three views of modality importance ----------
def fig6():
    st = json.load(open(f"{R}/stability_misc.json"))
    sh = pd.read_csv(f"{R}/shap_modality_share.csv").set_index("modality")
    ab = pd.read_csv(f"{R}/ablation_summary.csv")
    mods = [("num", "Numerical"), ("txt", "Textual"), ("img", "Visual"), ("bc", "Blockchain")]
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.55), sharey=True)
    y = np.arange(4)
    att = [st[f"attention_received_{k}"] for k, _ in mods]
    axes[0].barh(y, att, height=0.55, color=ORANGE, hatch="////", ec="white", lw=0.3)
    axes[0].axvline(0.25, color=INK2, lw=0.6, ls=":"); axes[0].set_title("(a) Attention weight", fontsize=7, loc="left")
    axes[0].set_xlim(0, 0.4)
    h = 0.36
    for j, (col, hatch, colname) in enumerate([(BLUE, None, "meanabs_shap_lr"), (ORANGE, "////", "meanabs_shap_proposed")]):
        axes[1].barh(y + (j - 0.5) * h * 1.05, [sh.loc[n, colname] for _, n in mods], height=h, color=col, hatch=hatch, ec="white", lw=0.3)
        model = LR if j == 0 else PROP
        full = ab[(ab.model == model) & (ab.without == "none")].auc.item()
        drop = [full - ab[(ab.model == model) & (ab.without == k)].auc.item() for k, _ in mods]
        axes[2].barh(y + (j - 0.5) * h * 1.05, drop, height=h, color=col, hatch=hatch, ec="white", lw=0.3,
                     label=["Early fusion: LR", "Self-attention (proposed)"][j])
    axes[1].set_title("(b) SHAP share", fontsize=7, loc="left"); axes[1].set_xlim(0, 0.5)
    axes[2].set_title("(c) AUC lost if removed", fontsize=7, loc="left"); axes[2].axvline(0, color=INK2, lw=0.6)
    axes[2].set_xlim(-0.05, 0.15)
    axes[0].set_yticks(y); axes[0].set_yticklabels([n for _, n in mods]); axes[0].invert_yaxis()
    axes[0].set_xticks([0, 0.2]); axes[1].set_xticks([0, 0.25]); axes[2].set_xticks([0, 0.1])
    fig.subplots_adjust(wspace=0.18)
    for ax in axes: clean(ax); ax.tick_params(axis="x", labelsize=6.5)
    h_, l_ = axes[2].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.55, -0.22), fontsize=6.8)
    save(fig, f"{F}/fig6_modality_importance.png"); plt.close(fig)


for f in (fig1, fig2, fig3, fig4, fig5, fig6):
    f()
print("ok")
