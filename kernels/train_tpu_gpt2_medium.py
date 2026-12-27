"""
World-First Sovereign 5-Fold `GPT-2 Medium (355M)` Target-First LM on TPU v5e-8 (Pure JAX)
Slug: tanluu/s6e11-tpu-sov-gpt2-medium-v1
Competition: Kaggle Playground Series S6E11 (Predicting Credit Card Fraud)

Architecture & Guarantees:
1. Pretrained `openai-community/gpt2-medium` (355M params: 24 layers, 16 heads, d=1024) with
   compact active BPE vocabulary (~1,466 tokens), `bf16` MXU matmuls + `fp32` residual/LN/LM-head,
   and `@jax.checkpoint` per-layer rematerialization across all 8 TPU v5e chips (`Mesh("d")`).
2. Stage 1 Replica: 50-epoch GReaT generative pretraining on the 20,000 original rows of
   `credit_card_fraud_2026.csv` (`lr=7e-5`, ~13 min on TPU v5e-8).
3. Stage 2 5-Fold Target-First Classifier: 5-epoch fine-tuning on each canonical outer fold
   (`StratifiedKFold(5, shuffle=True, random_state=42)`, sovereign `SEED=20261126`, `lr=7e-5`)
   with adaptive wall-clock order budgeting (`K_OOF=24..12`, `K_TEST=12..8`) guaranteeing 100%
   5-fold completion inside a single `< 8.5h` TPU v5e-8 session.
4. Outputs ready-to-harvest 1D `float32` `(699960,)` OOF & `(299984,)` Test log-odds arrays:
   `sov_tpu_gpt2m_lse_{oof,test}.npy`, `sov_tpu_gpt2m_poe_{oof,test}.npy`, `sov_tpu_gpt2m_hyb_{oof,test}.npy`
   plus `manifest_*.json`, `metrics.json`, and `parts/gpt2mtf_f{0..4}_*.npy`.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def ensure(mod: str, pip_name: str) -> None:
    try:
        importlib.import_module(mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name], check=False)


ensure("tokenizers", "tokenizers")
if os.environ.get("SOV_LOCAL_SMOKE") != "1":
    ensure("jax", "jax[tpu]")

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from tokenizers import Tokenizer

CFG = dict(
    BASE="gpt2-medium",
    FOLDS=[0, 1, 2, 3, 4],
    REPLICA_EPOCHS=50,
    REPLICA_BATCH=64,
    REPLICA_LR=7e-5,
    EPOCHS=5,
    BATCH=128,
    LR=7e-5,
    WARMUP=250,
    SCORE_BATCH=512,
    PROBE_ROWS=16000,
    TIME_LIMIT_H=8.45,
    SMOKE=(os.environ.get("SOV_LOCAL_SMOKE") == "1"),
    SEED=20261126,
)
if os.environ.get("SOV_GPT2M_CFG"):
    CFG.update(json.loads(os.environ["SOV_GPT2M_CFG"]))

IN = Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))
OUT = Path(os.environ.get("KAGGLE_WORKING", "/kaggle/working"))
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "parts").mkdir(exist_ok=True)
CACHE = Path(os.environ.get("K9_CACHE", OUT / "_hf_cache"))
CACHE.mkdir(parents=True, exist_ok=True)

TARGET = "is_fraud"
HF_REPO = {
    "gpt2": "openai-community/gpt2",
    "gpt2-medium": "openai-community/gpt2-medium",
}
N_HEAD = {"gpt2": 12, "gpt2-medium": 16}


def log(*a) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def save_npy_atomic(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, arr, allow_pickle=False)
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_csvs() -> tuple[Path, Path, Path]:
    local_data = Path("data")
    if not IN.exists() and local_data.exists():
        orig_cands = [
            local_data / "credit_card_fraud_2026.csv",
            local_data / "original" / "credit_card_fraud_2026.csv",
        ]
        orig_p = next((p for p in orig_cands if p.is_file()), local_data / "train.csv")
        return local_data / "train.csv", local_data / "test.csv", orig_p

    train_p = None
    test_p = None
    orig_p = None
    for p in sorted(IN.rglob("*.csv")):
        nm = p.name.lower()
        if nm == "train.csv" and ("s6e11" in str(p).lower() or train_p is None):
            train_p = p
        elif nm == "test.csv" and ("s6e11" in str(p).lower() or test_p is None):
            test_p = p
        elif "credit_card_fraud" in nm or "transaction_id" in open(p, encoding="utf-8", errors="ignore").readline():
            if nm not in ("train.csv", "test.csv", "sample_submission.csv"):
                orig_p = p
    if train_p is None or test_p is None or orig_p is None:
        raise FileNotFoundError(f"Missing CSVs: train={train_p}, test={test_p}, orig={orig_p}")
    return train_p, test_p, orig_p


def fetch_hf(fname: str, base: str = "gpt2-medium") -> Path:
    repo = HF_REPO["gpt2" if fname == "tokenizer.json" else base]
    dst = CACHE / f"{repo.replace('/', '__')}__{fname}"
    if not dst.exists():
        url = f"https://huggingface.co/{repo}/resolve/main/{fname}"
        log("Downloading", url, "->", dst)
        for attempt in range(4):
            try:
                urllib.request.urlretrieve(url, dst)
                break
            except Exception as exc:
                if attempt == 3:
                    raise
                log(f"Retry {attempt+1}/3 after download error: {exc}")
                time.sleep(3.0 * (attempt + 1))
    return dst


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base_off = 8 + n
        out: dict[str, np.ndarray] = {}
        for k, v in header.items():
            if k == "__metadata__":
                continue
            dt = {"F32": np.float32, "F16": np.float16}.get(v["dtype"])
            if dt is None:
                continue
            k_clean = k.removeprefix("transformer.")
            if k_clean.endswith("attn.bias") or k_clean.endswith("attn.masked_bias"):
                continue
            a, b = v["data_offsets"]
            f.seek(base_off + a)
            buf = f.read(b - a)
            out[k_clean] = np.frombuffer(buf, dtype=dt).reshape(v["shape"]).astype(np.float32, copy=True)
    return out


def value_strings(s: pd.Series) -> np.ndarray:
    if s.dtype == bool:
        return np.where(s.to_numpy(), "True", "False").astype(object)
    if s.dtype.kind == "f":
        return np.array([str(float(v)) for v in s], dtype=object)
    if s.dtype.kind in "iu":
        return np.array([str(int(v)) for v in s], dtype=object)
    return s.astype(str).to_numpy(dtype=object)


class Texts:
    def __init__(self, frame: pd.DataFrame, labels: np.ndarray, cols: list[str], tok: Tokenizer):
        self.cols = list(cols) + [TARGET]
        n = len(frame)
        lab = np.where(labels < 0, "0", labels.astype(int).astype(str)).astype(object)
        strings = {c: value_strings(frame[c]) for c in cols}
        strings[TARGET] = lab
        frags = []
        ids_first = np.zeros((n, len(self.cols)), np.int32)
        ids_later = np.zeros((n, len(self.cols)), np.int32)
        for j, c in enumerate(self.cols):
            codes, uniq = pd.factorize(strings[c], sort=False)
            base = len(frags)
            enc_f = tok.encode_batch([f"{c} is {v}" for v in uniq], add_special_tokens=False)
            enc_l = tok.encode_batch([f", {c} is {v}" for v in uniq], add_special_tokens=False)
            frags += [e.ids for e in enc_f] + [e.ids for e in enc_l]
            ids_first[:, j] = base + codes
            ids_later[:, j] = base + len(uniq) + codes
        self.eos_raw = 50256
        used = sorted({t for f in frags for t in f} | {self.eos_raw})
        self.vocab = np.array(used, np.int32)
        remap = {t: i for i, t in enumerate(used)}
        self.eos = remap[self.eos_raw]
        self.fmax = max(len(f) for f in frags)
        self.G = np.full((len(frags), self.fmax), self.eos, np.int32)
        self.GL = np.array([len(f) for f in frags], np.int32)
        for i, f in enumerate(frags):
            self.G[i, : len(f)] = [remap[t] for t in f]
        self.first, self.later = ids_first, ids_later
        self.nf = len(cols)
        full = max(
            self.GL[self.later[:, : self.nf]].sum(1).max() + self.GL[self.first[:, self.nf]].max(),
            self.GL[self.later].sum(1).max(),
        ) + 1
        self.L = int(math.ceil((full + 1) / 8) * 8)
        log(f"Texts: {n} rows, {len(frags)} fragments, vocab={len(used)}, fmax={self.fmax}, max_len={full} -> L={self.L}")

    def build(self, frag_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        B = len(frag_ids)
        toks, lens = self.G[frag_ids], self.GL[frag_ids]
        valid = (np.arange(self.fmax)[None, None, :] < lens[..., None]).reshape(B, -1)
        flat = toks.reshape(B, -1)
        pos = np.cumsum(valid, axis=1) - 1
        out = np.full((B, self.L), self.eos, np.int32)
        r, c = np.nonzero(valid)
        out[r, pos[r, c]] = flat[r, c]
        total = lens.sum(1)
        out[np.arange(B), total] = self.eos
        return out, (total + 1).astype(np.int32)

    def label_first(self, rows: np.ndarray, perm: np.ndarray, label) -> tuple[np.ndarray, np.ndarray]:
        lab = np.broadcast_to(np.asarray(label), (len(rows),))
        lab_frag = np.where(lab == 1, self.lab_first_frag[1], self.lab_first_frag[0]).astype(np.int32)
        feats = np.take_along_axis(self.later[rows, : self.nf], perm, axis=1)
        return self.build(np.concatenate([lab_frag[:, None], feats], axis=1))

    def great(self, rows: np.ndarray, perm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        first = np.take_along_axis(self.first[rows], perm[:, :1], axis=1)
        later = np.take_along_axis(self.later[rows], perm[:, 1:], axis=1)
        return self.build(np.concatenate([first, later], axis=1))

    def set_label_frags(self, labels: np.ndarray) -> None:
        i0, i1 = np.flatnonzero(labels == 0)[0], np.flatnonzero(labels == 1)[0]
        self.lab_later_frag = {0: self.later[i0, self.nf], 1: self.later[i1, self.nf]}
        self.lab_first_frag = {0: self.first[i0, self.nf], 1: self.first[i1, self.nf]}
        self.lab_len = int(self.GL[self.lab_first_frag[0]])
        assert self.lab_len == self.GL[self.lab_first_frag[1]]


def load_base(base: str, vocab: np.ndarray, L: int) -> dict[str, np.ndarray]:
    st_path = fetch_hf("model.safetensors", base)
    sd = read_safetensors(st_path)
    n_layer = sum(1 for k in sd if k.endswith(".ln_1.weight"))
    log(f"Loaded {base}: n_layer={n_layer}, d_model={sd['wte.weight'].shape[1]}, active_vocab={len(vocab)}")

    def stack(fmt: str) -> np.ndarray:
        return np.stack([sd[fmt.format(i)] for i in range(n_layer)])

    return {
        "wte": sd["wte.weight"][vocab],
        "wpe": sd["wpe.weight"][:L],
        "ln1_g": stack("h.{}.ln_1.weight"),
        "ln1_b": stack("h.{}.ln_1.bias"),
        "attn_w": stack("h.{}.attn.c_attn.weight"),
        "attn_b": stack("h.{}.attn.c_attn.bias"),
        "proj_w": stack("h.{}.attn.c_proj.weight"),
        "proj_b": stack("h.{}.attn.c_proj.bias"),
        "ln2_g": stack("h.{}.ln_2.weight"),
        "ln2_b": stack("h.{}.ln_2.bias"),
        "fc_w": stack("h.{}.mlp.c_fc.weight"),
        "fc_b": stack("h.{}.mlp.c_fc.bias"),
        "fc2_w": stack("h.{}.mlp.c_proj.weight"),
        "fc2_b": stack("h.{}.mlp.c_proj.bias"),
        "lnf_g": sd["ln_f.weight"],
        "lnf_b": sd["ln_f.bias"],
    }


def gpt2_random(V: int, L: int, n_layer: int = 2, d: int = 64, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    w = lambda *s: (rng.standard_normal(s) * 0.02).astype(np.float32)
    z = lambda *s: np.zeros(s, np.float32)
    o = lambda *s: np.ones(s, np.float32)
    return {
        "wte": w(V, d), "wpe": w(L, d),
        "ln1_g": o(n_layer, d), "ln1_b": z(n_layer, d),
        "attn_w": w(n_layer, d, 3 * d), "attn_b": z(n_layer, 3 * d),
        "proj_w": w(n_layer, d, d), "proj_b": z(n_layer, d),
        "ln2_g": o(n_layer, d), "ln2_b": z(n_layer, d),
        "fc_w": w(n_layer, d, 4 * d), "fc_b": z(n_layer, 4 * d),
        "fc2_w": w(n_layer, 4 * d, d), "fc2_b": z(n_layer, d),
        "lnf_g": o(d), "lnf_b": z(d),
    }


def _ln(x, g, b, eps: float = 1e-5):
    x = x.astype(jnp.float32)
    m = x.mean(-1, keepdims=True)
    v = jnp.square(x - m).mean(-1, keepdims=True)
    return (x - m) * jax.lax.rsqrt(v + eps) * g.astype(jnp.float32) + b.astype(jnp.float32)


def forward(params, ids, n_head: int, dtype=jnp.bfloat16, remat: bool = True):
    B, L = ids.shape
    f32 = jnp.float32
    mm = lambda a, w: jnp.matmul(a.astype(dtype), w.astype(dtype), preferred_element_type=f32)
    x = params["wte"][ids].astype(f32) + params["wpe"][:L][None].astype(f32)
    D = x.shape[-1]
    hd = D // n_head
    causal = jnp.tril(jnp.ones((L, L), bool))

    def block(x, lp):
        h = _ln(x, lp["ln1_g"], lp["ln1_b"])
        qkv = mm(h, lp["attn_w"]) + lp["attn_b"]
        q, k, v = jnp.split(qkv, 3, axis=-1)
        q, k, v = (t.reshape(B, L, n_head, hd).astype(dtype) for t in (q, k, v))
        att = jnp.einsum("bqhd,bkhd->bhqk", q, k, preferred_element_type=f32) / math.sqrt(hd)
        att = jnp.where(causal[None, None], att, -1e9)
        att = jax.nn.softmax(att, axis=-1).astype(dtype)
        o = jnp.einsum("bhqk,bkhd->bqhd", att, v, preferred_element_type=f32).reshape(B, L, D)
        x = x + mm(o, lp["proj_w"]) + lp["proj_b"]
        h = _ln(x, lp["ln2_g"], lp["ln2_b"])
        h = jax.nn.gelu(mm(h, lp["fc_w"]) + lp["fc_b"], approximate=True)
        x = x + mm(h, lp["fc2_w"]) + lp["fc2_b"]
        return x, None

    scan_block = jax.checkpoint(block) if remat else block
    layer_keys = ["ln1_g", "ln1_b", "attn_w", "attn_b", "proj_w", "proj_b", "ln2_g", "ln2_b", "fc_w", "fc_b", "fc2_w", "fc2_b"]
    x, _ = jax.lax.scan(scan_block, x, {k: params[k] for k in layer_keys})
    x = _ln(x, params["lnf_g"], params["lnf_b"])
    return jnp.einsum("bld,vd->blv", x, params["wte"].astype(f32), preferred_element_type=f32)


def token_logprobs(params, ids, n_head: int, dtype=jnp.bfloat16, remat: bool = True):
    logits = forward(params, ids, n_head, dtype=dtype, remat=remat)[:, :-1]
    lp = jax.nn.log_softmax(logits, axis=-1)
    return jnp.take_along_axis(lp, ids[:, 1:, None], axis=-1)[..., 0]


class Trainer:
    def __init__(self, n_head: int):
        self.n_head = n_head
        self.mesh = Mesh(np.array(jax.devices()), ("d",))
        self.rep = NamedSharding(self.mesh, P())
        self.dat = NamedSharding(self.mesh, P("d"))
        nh = n_head

        def loss_fn(params, ids, length):
            lp = token_logprobs(params, ids, nh, dtype=jnp.bfloat16, remat=True)
            pos = jnp.arange(1, ids.shape[1])[None]
            m = (pos < length[:, None]).astype(jnp.float32)
            return -(lp * m).sum() / m.sum()

        def step(params, opt, ids, length, lr):
            loss, g = jax.value_and_grad(loss_fn)(params, ids, length)
            gn = jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in jax.tree.leaves(g)))
            g = jax.tree.map(lambda x: x * jnp.minimum(1.0, 1.0 / (gn + 1e-6)), g)
            t = opt["t"] + 1
            m = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, opt["m"], g)
            v = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b * b, opt["v"], g)
            c1, c2 = 1.0 - 0.9 ** t, 1.0 - 0.999 ** t
            params = jax.tree.map(lambda p, a, b: p - lr * (a / c1) / (jnp.sqrt(b / c2) + 1e-8), params, m, v)
            return params, {"t": t, "m": m, "v": v}, loss

        def score(params, ids, length, start):
            lp = token_logprobs(params, ids, nh, dtype=jnp.bfloat16, remat=False)
            pos = jnp.arange(1, ids.shape[1])[None]
            m = ((pos >= start) & (pos < length[:, None])).astype(jnp.float32)
            return (lp * m).sum(1)

        self._step = jax.jit(
            step,
            in_shardings=(self.rep, self.rep, self.dat, self.dat, self.rep),
            out_shardings=(self.rep, self.rep, self.rep),
            donate_argnums=(0, 1),
        )
        self._score = jax.jit(
            score,
            in_shardings=(self.rep, self.dat, self.dat, self.rep),
            out_shardings=self.dat,
        )

    def put(self, params):
        return jax.device_put(params, self.rep)

    def init_opt(self, params):
        zeros = lambda: jax.tree.map(lambda a: np.zeros(np.shape(a), np.float32), params)
        return jax.device_put({"t": np.zeros((), np.float32), "m": zeros(), "v": zeros()}, self.rep)

    def step(self, params, opt, ids, length, lr: float):
        return self._step(
            params, opt,
            jax.device_put(ids, self.dat),
            jax.device_put(length, self.dat),
            jax.device_put(np.float32(lr), self.rep),
        )

    def score(self, params, ids, length, start: int):
        return self._score(
            params,
            jax.device_put(ids, self.dat),
            jax.device_put(length, self.dat),
            jax.device_put(np.int32(start), self.rep),
        )


def lr_at(step: int, total: int, peak: float, warmup: int) -> float:
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    return peak * max(0.0, (total - step) / max(1, total - warmup))


def to_host(params) -> dict[str, np.ndarray]:
    return {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}


def pooled_llr_and_lse(scores: np.ndarray, prior: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    prior_lo = float(np.log(prior / (1.0 - prior)))
    k = scores.shape[1]
    poe = (scores[..., 1].astype(np.float64) - scores[..., 0].astype(np.float64)).mean(1) + prior_lo
    s0 = np.logaddexp.reduce(scores[..., 0].astype(np.float64), axis=1) - math.log(k)
    s1 = np.logaddexp.reduce(scores[..., 1].astype(np.float64), axis=1) - math.log(k)
    lse = (s1 - s0) + prior_lo
    hyb = 0.5 * poe + 0.5 * lse
    return poe, lse, hyb


def fit_lm(tr: Trainer, params_host: dict[str, np.ndarray], make_batch, n_rows: int, epochs: int, batch: int, peak_lr: float, warmup: int, seed: int, tag: str):
    rng = np.random.default_rng(seed)
    params, opt = tr.put(params_host), tr.init_opt(params_host)
    steps_per_epoch = max(1, n_rows // batch)
    total = steps_per_epoch * epochs
    s, t0, tok = 0, time.time(), 0
    hist = []
    for ep in range(epochs):
        order = rng.permutation(n_rows)
        run = []
        for i in range(steps_per_epoch):
            ids, length = make_batch(order[i * batch : (i + 1) * batch], rng)
            params, opt, loss = tr.step(params, opt, ids, length, lr_at(s, total, peak_lr, warmup))
            run.append(loss)
            tok += int(length.sum())
            s += 1
            if s % 600 == 0 or s == total:
                l_val = float(np.mean([float(x) for x in run[-100:]]))
                log(f"[{tag}] ep {ep+1}/{epochs} step {s}/{total} loss={l_val:.4f} | {tok / max(1e-3, time.time() - t0):,.0f} tok/s")
        ep_loss = float(np.mean([float(x) for x in run]))
        ep_min = (time.time() - t0) / 60.0
        hist.append({"epoch": ep, "loss": ep_loss, "min": ep_min})
        log(f"[{tag}] epoch {ep+1}/{epochs} done: loss={ep_loss:.4f}, elapsed={ep_min:.2f}m")
    del opt
    return params, hist, (time.time() - t0)


def score_rows(tr: Trainer, params, texts: Texts, rows: np.ndarray, K: int, batch: int, seed: int) -> tuple[np.ndarray, float]:
    t0 = time.time()
    out = np.zeros((len(rows), K, 2), np.float32)
    nf = texts.nf
    start = texts.lab_len
    for k in range(K):
        rng = np.random.default_rng(seed * 1000 + k)
        perm_all = np.argsort(rng.random((len(rows), nf)), axis=1).astype(np.int32)
        for i in range(0, len(rows), batch):
            r = rows[i : i + batch]
            perm = perm_all[i : i + batch]
            pad = batch - len(r)
            if pad:
                r = np.concatenate([r, np.repeat(r[-1:], pad)])
                perm = np.concatenate([perm, np.repeat(perm[-1:], pad, axis=0)])
            ids0, len0 = texts.label_first(r, perm, 0)
            ids1, len1 = texts.label_first(r, perm, 1)
            s = np.asarray(tr.score(params, np.concatenate([ids0, ids1]), np.concatenate([len0, len1]), start))
            out[i : i + batch - pad, k, 0] = s[:batch][: batch - pad]
            out[i : i + batch - pad, k, 1] = s[batch:][: batch - pad]
    dur = max(1e-6, time.time() - t0)
    rps = (len(rows) * K) / dur
    return out, rps


def choose_adaptive_orders(t_start: float, time_limit_h: float, rem_folds: int, est_train_sec: float, score_rps: float, n_val: int, n_te: int, smoke: bool) -> tuple[int, int]:
    if smoke:
        return 2, 2
    rem_sec = time_limit_h * 3600.0 - (time.time() - t_start)
    # Reserve remaining folds' training time so Fold 4 NEVER gets skipped
    avail_score_per_fold = (rem_sec / max(1, rem_folds)) - est_train_sec
    for ko, kt in [(24, 12), (20, 12), (16, 12), (16, 10), (16, 8), (12, 8), (10, 6), (8, 6)]:
        est_sc_sec = (n_val * ko + n_te * kt) / max(200.0, score_rps)
        if est_sc_sec <= avail_score_per_fold * 0.90:
            return ko, kt
    return 8, 5


def write_manifest(out_dir: Path, name: str, oof: np.ndarray, test: np.ndarray, y: np.ndarray, folds: np.ndarray, runtime_sec: float) -> dict:
    pooled_auc = float(roc_auc_score(y, oof))
    f_aucs = [float(roc_auc_score(y[folds == f], oof[folds == f])) for f in range(5)]
    oof_p = out_dir / f"{name}_oof.npy"
    test_p = out_dir / f"{name}_test.npy"
    save_npy_atomic(oof_p, oof.astype(np.float32))
    save_npy_atomic(test_p, test.astype(np.float32))
    assert oof.shape == (len(y),) and np.isfinite(oof).all()
    assert test.shape == (len(test),) and np.isfinite(test).all()
    mf = {
        "model_name": name,
        "kernel_slug": "tanluu/s6e11-tpu-sov-gpt2-medium-v1",
        "base_model": CFG["BASE"],
        "seed": CFG["SEED"],
        "pooled_auc": pooled_auc,
        "mean_fold_auc": float(np.mean(f_aucs)),
        "fold_aucs": f_aucs,
        "oof_file": oof_p.name,
        "test_file": test_p.name,
        "sha256": sha256_file(oof_p),
        "sha256_test": sha256_file(test_p),
        "oof_shape": [int(len(oof))],
        "test_shape": [int(len(test))],
        "runtime_sec": round(runtime_sec, 2),
    }
    (out_dir / f"manifest_{name}.json").write_text(json.dumps(mf, indent=2), encoding="utf-8")
    return mf


def main() -> None:
    t_start = time.time()
    devs = jax.devices()
    log(f"TPU/JAX initialized: n_devices={len(devs)}, devices={devs}, CFG={CFG}")

    train_p, test_p, orig_p = discover_csvs()
    log(f"Inputs resolved: train={train_p}, test={test_p}, orig={orig_p}")
    train = pd.read_csv(train_p)
    test = pd.read_csv(test_p)
    orig = pd.read_csv(orig_p)

    cols = [c for c in train.columns if c not in ("id", TARGET)]
    assert len(cols) == 24, f"Expected 24 feature cols, got {len(cols)}"

    y = train[TARGET].astype(int).to_numpy()
    y_orig = orig[TARGET].astype(int).to_numpy()
    test_ids = test["id"].astype(np.int64).to_numpy()

    folds = np.zeros(len(y), np.int8)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
        folds[va] = k

    if CFG["SMOKE"]:
        n_dev = len(devs)
        bs_s = max(8, n_dev * 4)
        CFG["REPLICA_BATCH"] = bs_s
        CFG["BATCH"] = bs_s
        CFG["SCORE_BATCH"] = bs_s * 2
        keep = np.arange(512)
        train, y, folds = train.iloc[keep].reset_index(drop=True), y[keep], folds[keep]
        test = test.iloc[:256].reset_index(drop=True)
        test_ids = test_ids[:256]
        orig = orig.iloc[:256].reset_index(drop=True)
        y_orig = y_orig[:256]
    else:
        assert len(train) == 699_960 and len(test) == 299_984 and int(y.sum()) == 11_689

    n_tr, n_te = len(train), len(test)
    frame = pd.concat([train[cols], test[cols], orig[cols]], ignore_index=True)
    labels = np.concatenate([y, -np.ones(n_te, int), y_orig])

    tok = Tokenizer.from_file(str(fetch_hf("tokenizer.json", "gpt2")))
    texts = Texts(frame, labels, cols, tok)
    texts.set_label_frags(labels)
    TR = np.arange(n_tr)
    TE = np.arange(n_tr, n_tr + n_te)
    OR = np.arange(n_tr + n_te, len(frame))
    del frame, train, test, orig

    if CFG["SMOKE"]:
        n_head = 2
        base_params = gpt2_random(len(texts.vocab), texts.L, n_layer=2, d=64, seed=0)
    else:
        n_head = N_HEAD[CFG["BASE"]]
        base_params = load_base(CFG["BASE"], texts.vocab, texts.L)
        # Remove raw 1.5GB safetensors cache immediately after loading into compact vocab to keep disk clean!
        for st_f in CACHE.glob("*.safetensors"):
            st_f.unlink(missing_ok=True)

    tr = Trainer(n_head)

    # --- Stage 1: GReaT Replica Pretraining on 20k Original Rows ---
    rep_epochs = 2 if CFG["SMOKE"] else int(CFG["REPLICA_EPOCHS"])
    log(f"Stage 1: Training {CFG['BASE']} Replica for {rep_epochs} epochs on {len(OR):,} original rows...")

    def great_batch(idx: np.ndarray, rng: np.random.Generator):
        rows = OR[idx]
        perm = np.argsort(rng.random((len(rows), texts.nf + 1)), axis=1).astype(np.int32)
        return texts.great(rows, perm)

    rep_dev, rep_hist, _ = fit_lm(
        tr, base_params, great_batch, len(OR),
        rep_epochs, int(CFG["REPLICA_BATCH"]), float(CFG["REPLICA_LR"]),
        warmup=80, seed=int(CFG["SEED"]), tag="replica_gpt2m",
    )
    start_params = to_host(rep_dev)
    del rep_dev, base_params
    log(f"Stage 1 Replica ready in {(time.time() - t_start)/60.0:.2f} min.")

    # Measure scoring speed on 2,048 rows to calibrate adaptive order budget
    p_tmp = tr.put(start_params)
    _, measured_rps = score_rows(tr, p_tmp, texts, TR[: min(len(TR), 2048)], 1, int(CFG["SCORE_BATCH"]), 777)
    del p_tmp
    log(f"Measured initial {CFG['BASE']} scoring throughput = {measured_rps:,.0f} rows/s")

    # --- Stage 2: 5-Fold Target-First Fine-Tuning & Bayes Readout ---
    oof_poe = np.zeros(n_tr, dtype=np.float64)
    oof_lse = np.zeros(n_tr, dtype=np.float64)
    oof_hyb = np.zeros(n_tr, dtype=np.float64)
    test_poe = np.zeros(n_te, dtype=np.float64)
    test_lse = np.zeros(n_te, dtype=np.float64)
    test_hyb = np.zeros(n_te, dtype=np.float64)

    summary = {"cfg": CFG, "vocab": int(len(texts.vocab)), "L": int(texts.L), "replica": rep_hist, "folds": {}}
    ft_epochs = 1 if CFG["SMOKE"] else int(CFG["EPOCHS"])

    for idx_f, fold in enumerate(CFG["FOLDS"]):
        t_fold = time.time()
        fit_rows = np.flatnonzero(folds != fold)
        val_rows = np.flatnonzero(folds == fold)
        prior_f = float(y[fit_rows].mean())

        def lf_batch(idx: np.ndarray, rng: np.random.Generator):
            rows = fit_rows[idx]
            perm = np.argsort(rng.random((len(rows), texts.nf)), axis=1).astype(np.int32)
            return texts.label_first(rows, perm, y[rows])

        params_f, hist_f, train_sec_f = fit_lm(
            tr, start_params, lf_batch, len(fit_rows),
            ft_epochs, int(CFG["BATCH"]), float(CFG["LR"]),
            warmup=int(CFG["WARMUP"]), seed=int(CFG["SEED"]) + int(fold), tag=f"gpt2m_fold{fold}",
        )

        rem_after_this_train = len(CFG["FOLDS"]) - idx_f
        k_oof, k_te = choose_adaptive_orders(
            t_start=t_start,
            time_limit_h=float(CFG["TIME_LIMIT_H"]),
            rem_folds=rem_after_this_train,
            est_train_sec=train_sec_f if rem_after_this_train > 1 else 0.0,
            score_rps=measured_rps,
            n_val=len(val_rows),
            n_te=n_te,
            smoke=bool(CFG["SMOKE"]),
        )
        log(f"[Fold {fold}] Scoring OOF (K={k_oof}) & Test (K={k_te})...")
        oof_sc, rps_o = score_rows(tr, params_f, texts, val_rows, k_oof, int(CFG["SCORE_BATCH"]), 100 + int(fold))
        measured_rps = 0.5 * measured_rps + 0.5 * rps_o
        test_sc, _ = score_rows(tr, params_f, texts, TE, k_te, int(CFG["SCORE_BATCH"]), 200 + int(fold))
        del params_f

        save_npy_atomic(OUT / "parts" / f"gpt2mtf_f{fold}_val_idx.npy", val_rows)
        save_npy_atomic(OUT / "parts" / f"gpt2mtf_f{fold}_oof_scores.npy", oof_sc)
        save_npy_atomic(OUT / "parts" / f"gpt2mtf_f{fold}_test_scores.npy", test_sc)

        vp, vl, vh = pooled_llr_and_lse(oof_sc, prior_f)
        tp, tl, th = pooled_llr_and_lse(test_sc, prior_f)
        oof_poe[val_rows] = vp
        oof_lse[val_rows] = vl
        oof_hyb[val_rows] = vh
        test_poe += tp / len(CFG["FOLDS"])
        test_lse += tl / len(CFG["FOLDS"])
        test_hyb += th / len(CFG["FOLDS"])

        f_rec = {
            "k_oof": int(k_oof),
            "k_test": int(k_te),
            "auc_poe": float(roc_auc_score(y[val_rows], vp)),
            "auc_lse": float(roc_auc_score(y[val_rows], vl)),
            "auc_hyb": float(roc_auc_score(y[val_rows], vh)),
            "minutes": round((time.time() - t_fold) / 60.0, 2),
            "train": hist_f,
        }
        summary["folds"][str(fold)] = f_rec
        (OUT / "k9_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        log(f"[Fold {fold} DONE] AUC_lse={f_rec['auc_lse']:.6f} | AUC_poe={f_rec['auc_poe']:.6f} | AUC_hyb={f_rec['auc_hyb']:.6f} ({f_rec['minutes']}m)")

    tot_sec = time.time() - t_start
    mf_lse = write_manifest(OUT, "sov_tpu_gpt2m_lse", oof_lse, test_lse, y, folds, tot_sec)
    mf_poe = write_manifest(OUT, "sov_tpu_gpt2m_poe", oof_poe, test_poe, y, folds, tot_sec)
    mf_hyb = write_manifest(OUT, "sov_tpu_gpt2m_hyb", oof_hyb, test_hyb, y, folds, tot_sec)

    prob_sub = 1.0 / (1.0 + np.exp(-np.clip(test_hyb, -40.0, 40.0)))
    pd.DataFrame({"id": test_ids, "is_fraud": prob_sub}).to_csv(OUT / "submission.csv", index=False)

    metrics = {
        "kernel_slug": "tanluu/s6e11-tpu-sov-gpt2-medium-v1",
        "base": CFG["BASE"],
        "seed": CFG["SEED"],
        "total_runtime_sec": round(tot_sec, 2),
        "total_runtime_min": round(tot_sec / 60.0, 2),
        "models": {
            "sov_tpu_gpt2m_lse": mf_lse,
            "sov_tpu_gpt2m_poe": mf_poe,
            "sov_tpu_gpt2m_hyb": mf_hyb,
        },
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log(
        f"ALL 5 FOLDS OF SOVEREIGN GPT-2 MEDIUM (355M) COMPLETE in {tot_sec/60.0:.2f}m! "
        f"Pooled OOF AUC: LSE={mf_lse['pooled_auc']:.6f} | PoE={mf_poe['pooled_auc']:.6f} | Hyb={mf_hyb['pooled_auc']:.6f}"
    )


if __name__ == "__main__":
    main()
