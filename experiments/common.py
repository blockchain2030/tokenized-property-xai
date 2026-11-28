"""Shared data loading, feature groups and the attention-fusion model (JAX).

Benchmark: synthetic 'Multimodal Tokenized Property Benchmark Dataset' (1,250 rows,
Master_Dataset sheet of data/tokenized_property_benchmark.xlsx). Each modality is represented by modality-level features only;
no raw documents, images or transaction graphs exist in the benchmark.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
import optax

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "tokenized_property_benchmark.xlsx"

NUM = ["property_value_usd", "token_price_usd", "total_tokens", "annual_rent_usd",
       "rental_yield_pct", "occupancy_rate", "liquidity_ratio", "volatility_index",
       "trading_volume_usd", "market_momentum"]
TXT_NUM = ["document_length_words", "whitepaper_risk_score"]
TXT_CAT = ["document_type", "disclosure_sentiment", "dominant_risk_clause"]
IMG = ["image_count", "property_condition_score"]
BC_NUM = ["token_holders", "monthly_transactions", "token_holder_concentration",
          "transaction_graph_density", "average_gas_fee_usd", "wallet_age_days"]
BC_CAT = ["blockchain_network"]
MODS = ["num", "txt", "img", "bc"]
MOD_NAMES = {"num": "Numerical", "txt": "Textual", "img": "Visual", "bc": "Blockchain"}


def load():
    df = pd.read_excel(DATA, sheet_name="Master_Dataset")
    y = df["investment_suitability"].values.astype(int)
    year = pd.to_datetime(df["collection_date"]).dt.year.values
    blocks, names = {}, {}
    blocks["num"] = df[NUM].astype(float)
    t = pd.concat([df[TXT_NUM].astype(float),
                   pd.get_dummies(df[TXT_CAT], prefix=TXT_CAT).astype(float)], axis=1)
    blocks["txt"] = t
    blocks["img"] = df[IMG].astype(float)
    b = pd.concat([df[BC_NUM].astype(float),
                   pd.get_dummies(df[BC_CAT], prefix=BC_CAT).astype(float)], axis=1)
    blocks["bc"] = b
    for m in MODS:
        names[m] = list(blocks[m].columns)
    X = pd.concat([blocks[m] for m in MODS], axis=1)
    slices, s = {}, 0
    for m in MODS:
        slices[m] = (s, s + blocks[m].shape[1]); s += blocks[m].shape[1]
    return df, X, y, year, slices, names


def standardize(Xtr, Xte):
    mu = Xtr.mean(0); sd = Xtr.std(0); sd[sd == 0] = 1.0
    return (Xtr - mu) / sd, (Xte - mu) / sd


# ---------------- attention-fusion network ----------------

def _dense(key, din, dout):
    w = jax.random.normal(key, (din, dout)) * jnp.sqrt(2.0 / din)
    return {"w": w, "b": jnp.zeros(dout)}


def _ln(x, p, eps=1e-5):
    mu = x.mean(-1, keepdims=True); var = x.var(-1, keepdims=True)
    return (x - mu) / jnp.sqrt(var + eps) * p["g"] + p["b"]


def init_params(key, dims, d=32, heads=2, fusion="attention", enc="mlp"):
    """dims: list of input dims per active modality."""
    M = len(dims)
    keys = iter(jax.random.split(key, 64))
    p = {"enc": [], "fusion": fusion}
    for din in dims:
        if enc == "mlp":
            p["enc"].append({"l1": _dense(next(keys), din, d), "l2": _dense(next(keys), d, d)})
        else:
            p["enc"].append({"l1": _dense(next(keys), din, d)})
    p["mod_emb"] = jax.random.normal(next(keys), (M, d)) * 0.02
    p["ln0"] = {"g": jnp.ones(d), "b": jnp.zeros(d)}
    p["q"] = _dense(next(keys), d, d); p["k"] = _dense(next(keys), d, d)
    p["v"] = _dense(next(keys), d, d); p["o"] = _dense(next(keys), d, d)
    p["ln1"] = {"g": jnp.ones(d), "b": jnp.zeros(d)}
    p["ff1"] = _dense(next(keys), d, 2 * d); p["ff2"] = _dense(next(keys), 2 * d, d)
    p["ln2"] = {"g": jnp.ones(d), "b": jnp.zeros(d)}
    p["h1"] = _dense(next(keys), M * d, d); p["h2"] = _dense(next(keys), d, 1)
    return p


def split_params(p):
    meta = {"fusion": p["fusion"]}
    arr = {k: v for k, v in p.items() if k != "fusion"}
    return arr, meta


def forward(arr, xs, mask, heads=2, fusion="attention", return_attn=False):
    """xs: list of (B, d_m) arrays; mask: (M,) 1=present, 0=missing."""
    toks = []
    for enc, x in zip(arr["enc"], xs):
        if "l2" in enc:
            h = jax.nn.relu(x @ enc["l1"]["w"] + enc["l1"]["b"])
            toks.append(h @ enc["l2"]["w"] + enc["l2"]["b"])
        else:  # linear modality encoder
            toks.append(x @ enc["l1"]["w"] + enc["l1"]["b"])
    Z = jnp.stack(toks, 1) + arr["mod_emb"][None]           # (B, M, d)
    Z = Z * mask[None, :, None]
    B, M, d = Z.shape
    attn = None
    if fusion == "attention":
        # pre-LN transformer block: U = Z + MHA(LN(Z)); F = U + FFN(LN(U))
        dh = d // heads
        Zn = _ln(Z, arr["ln0"])
        def proj(P):
            return (Zn @ P["w"] + P["b"]).reshape(B, M, heads, dh).transpose(0, 2, 1, 3)
        Q, K, V = proj(arr["q"]), proj(arr["k"]), proj(arr["v"])
        logits = Q @ K.transpose(0, 1, 3, 2) / jnp.sqrt(dh)        # (B,H,M,M)
        logits = jnp.where(mask[None, None, None, :] > 0, logits, -1e9)
        attn = jax.nn.softmax(logits, -1)
        O = (attn @ V).transpose(0, 2, 1, 3).reshape(B, M, d)
        O = O @ arr["o"]["w"] + arr["o"]["b"]
        U = Z + O
        Un = _ln(U, arr["ln1"])
        F = U + (jax.nn.relu(Un @ arr["ff1"]["w"] + arr["ff1"]["b"]) @ arr["ff2"]["w"]
                 + arr["ff2"]["b"])
    else:  # "concat": same encoders, no cross-modal attention (ablation of the fusion operator)
        F = Z
    F = F * mask[None, :, None]
    f = F.reshape(B, M * d)
    h = jax.nn.relu(f @ arr["h1"]["w"] + arr["h1"]["b"])
    out = (h @ arr["h2"]["w"] + arr["h2"]["b"])[:, 0]
    if return_attn:
        return out, attn
    return out


class FusionNet:
    """sklearn-like wrapper. Early stopping on an inner 15% stratified validation split."""

    def __init__(self, slices, mods=MODS, fusion="attention", d=32, heads=2, lr=3e-3,
                 wd=1e-3, epochs=400, patience=40, seed=0, enc="mlp"):
        self.slices, self.mods, self.fusion, self.enc = slices, list(mods), fusion, enc
        self.d, self.heads, self.lr, self.wd = d, heads, lr, wd
        self.epochs, self.patience, self.seed = epochs, patience, seed

    def _xs(self, X):
        return [jnp.asarray(X[:, self.slices[m][0]:self.slices[m][1]]) for m in self.mods]

    def fit(self, X, y):
        rng = np.random.RandomState(self.seed)
        idx = np.arange(len(y)); val = []
        for c in (0, 1):
            ci = idx[y == c]; rng.shuffle(ci); val += list(ci[: max(1, int(0.15 * len(ci)))])
        val = np.array(sorted(val)); tr = np.setdiff1d(idx, val)
        xs_tr, xs_va = self._xs(X[tr]), self._xs(X[val])
        ytr, yva = jnp.asarray(y[tr], dtype=jnp.float32), jnp.asarray(y[val], dtype=jnp.float32)
        dims = [self.slices[m][1] - self.slices[m][0] for m in self.mods]
        p = init_params(jax.random.PRNGKey(self.seed), dims, self.d, self.heads, self.fusion, self.enc)
        arr, _ = split_params(p)
        mask = jnp.ones(len(self.mods))
        opt = optax.adamw(self.lr, weight_decay=self.wd)
        st = opt.init(arr)
        fusion, heads = self.fusion, self.heads

        def loss_fn(a, xs, yy):
            z = forward(a, xs, mask, heads, fusion)
            return optax.sigmoid_binary_cross_entropy(z, yy).mean()

        @jax.jit
        def step(a, s):
            l, g = jax.value_and_grad(loss_fn)(a, xs_tr, ytr)
            upd, s = opt.update(g, s, a)
            return optax.apply_updates(a, upd), s, l

        vloss = jax.jit(lambda a: loss_fn(a, xs_va, yva))
        best, best_a, bad = 1e9, arr, 0
        for ep in range(self.epochs):
            arr, st, _ = step(arr, st)
            v = float(vloss(arr))
            if v < best - 1e-5:
                best, best_a, bad = v, arr, 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.arr_ = best_a; self.epochs_run_ = ep + 1
        self._pred = jax.jit(lambda a, xs, mk: jax.nn.sigmoid(forward(a, xs, mk, heads, fusion)))
        return self

    def predict_proba(self, X, mask=None):
        mk = jnp.ones(len(self.mods)) if mask is None else jnp.asarray(mask, dtype=jnp.float32)
        p1 = np.asarray(self._pred(self.arr_, self._xs(X), mk))
        return np.stack([1 - p1, p1], 1)

    def attention(self, X):
        _, A = forward(self.arr_, self._xs(X), jnp.ones(len(self.mods)), self.heads,
                       self.fusion, return_attn=True)
        return np.asarray(A)  # (B,H,M,M)

    def n_params(self):
        return int(sum(np.size(x) for x in jax.tree_util.tree_leaves(self.arr_)))
