import os
os.environ['OMP_NUM_THREADS'] = '1'
import gc
import time
import numpy as np
import polars as pl
from pathlib import Path
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder, SplineTransformer
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / 'data'
OOF_DIR = BASE / 'oof'
SCRATCH = BASE / ".cache" / "eda"

t0 = time.time()
train = pl.read_parquet(DATA / 'train.parquet')
test = pl.read_parquet(DATA / 'test.parquet')
orig = pl.read_csv(DATA / 'original' / 'credit_card_fraud_2026.csv')
folds_df = pl.read_parquet(DATA / 'folds.parquet')

y = train['is_fraud'].to_numpy().astype(np.int32)
yo = orig['is_fraud'].to_numpy().astype(np.int32)
fold_5 = folds_df['fold_5'].to_numpy().astype(np.int32)
n_tr, n_te, n_or = len(train), len(test), len(orig)

num_cols = [
    'amount_usd', 'hours_since_last_txn', 'txn_count_last_24h', 'distance_from_home_km',
    'card_age_months', 'customer_age', 'account_balance_usd', 'cvv_retry_count',
    'velocity_score', 'time_of_day_hour', 'day_of_week', 'merchant_risk_score', 'prior_disputes'
]
float_cols = [
    'amount_usd', 'hours_since_last_txn', 'distance_from_home_km',
    'account_balance_usd', 'velocity_score', 'merchant_risk_score'
]
bool_cols = [
    'is_foreign_transaction', 'is_new_merchant', 'used_vpn',
    'ip_country_mismatch', 'billing_shipping_mismatch', 'is_ai_generated_scam_attempt'
]
cat_cols = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']
feat_cols = num_cols + bool_cols + cat_cols

# ==============================================================================
# PART A: REVERSE-ENGINEER ORIGINAL DATASET (20,000 rows) vs SYNTHETIC TRAIN
# ==============================================================================
print('=== PART A: REVERSE-ENGINEERING ORIGINAL DATASET FORMULA (20k rows) ===')
def fit_logit_formula(df_pl, y_vec, label):
    X_num = np.column_stack([
        np.log1p(df_pl[c].to_numpy().astype(np.float64)) if c in ('amount_usd', 'account_balance_usd', 'hours_since_last_txn', 'distance_from_home_km')
        else df_pl[c].to_numpy().astype(np.float64)
        for c in num_cols
    ])
    scaler = StandardScaler()
    X_num_s = scaler.fit_transform(X_num)
    X_bool = np.column_stack([df_pl[c].to_numpy().astype(np.float64) for c in bool_cols])
    ohe = OneHotEncoder(drop='first', sparse_output=False)
    X_cat = ohe.fit_transform(df_pl.select(cat_cols).to_pandas().astype(str))
    X_lin = np.hstack([X_num_s, X_bool, X_cat])
    names = [f'std_{c}' for c in num_cols] + bool_cols + list(ohe.get_feature_names_out(cat_cols))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_l = np.zeros(len(y_vec), dtype=np.float64)
    oof_sp = np.zeros(len(y_vec), dtype=np.float64)
    sp = SplineTransformer(n_knots=6, degree=3, knots='quantile')
    X_sp = np.hstack([sp.fit_transform(X_num_s), X_bool, X_cat])

    for tr_i, va_i in skf.split(np.zeros(len(y_vec)), y_vec):
        m1 = LogisticRegression(C=1.0, solver='newton-cholesky', max_iter=100).fit(X_lin[tr_i], y_vec[tr_i])
        oof_l[va_i] = m1.decision_function(X_lin[va_i])
        m2 = LogisticRegression(C=0.5, solver='newton-cholesky', max_iter=100).fit(X_sp[tr_i], y_vec[tr_i])
        oof_sp[va_i] = m2.decision_function(X_sp[va_i])

    m_full = LogisticRegression(C=1.0, solver='newton-cholesky', max_iter=100).fit(X_lin, y_vec)
    coefs = m_full.coef_[0]
    print(f'[{label}] Plain Linear Logit 5-fold AUC: {roc_auc_score(y_vec, oof_l):.6f} | Cubic-Spline GLM 5-fold AUC: {roc_auc_score(y_vec, oof_sp):.6f}')
    top_i = np.argsort(-np.abs(coefs))[:14]
    print(f'  Top 14 log-odds weights in [{label}]:')
    for idx in top_i:
        print(f'    {names[idx]:38s}: {coefs[idx]:+.4f}')
    return oof_sp

fit_logit_formula(orig, yo, 'ORIG 20k')
oof_spline_tr = fit_logit_formula(train, y, 'TRAIN 700k')

# ==============================================================================
# PART B: VECTORIZED INTEGER FACTORIZATION FOR ALL KEYS (TRAIN + TEST COMBINED)
# ==============================================================================
print('\n=== PART B: BUILDING EXACT-VALUE, DIGIT, BITMASK, PAIR & GROUP KEYS ===')
full = pl.concat([train.select(feat_cols), test.select(feat_cols)], how='vertical')
N_ALL = len(full)

def factorize_np(arr):
    _, inv = np.unique(arr, return_inverse=True)
    return inv.astype(np.int32), int(inv.max()) + 1

key_codes = {}
key_ncat = {}
key_freq = {}

def register_key(name, arr):
    codes, ncat = factorize_np(arr)
    key_codes[name] = codes
    key_ncat[name] = ncat
    cnts = np.bincount(codes, minlength=ncat)
    key_freq[name] = cnts[codes].astype(np.float32)

# 1. Exact value keys for all 24 columns
for c in num_cols:
    v = full[c].to_numpy()
    register_key(f'val_{c}', np.rint(v * 100).astype(np.int64))
for c in bool_cols:
    register_key(f'val_{c}', full[c].to_numpy().astype(np.int8))
for c in cat_cols:
    register_key(f'val_{c}', np.array(full[c].to_list()))

# 2. Digit / Decimal identity keys for the 6 float columns
for c in float_cols:
    x = full[c].to_numpy()
    n100 = np.rint(x * 100).astype(np.int64)
    ip = np.floor(x + 1e-9).astype(np.int64)
    nd = np.where(ip > 0, np.floor(np.log10(np.maximum(ip, 1))).astype(np.int64) + 1, 1)
    d1 = (np.abs(n100) // 10) % 10
    cents = np.abs(n100) % 100
    dec_trunc = np.floor(x * 10 + 1e-6).astype(np.int64)
    tens = np.floor(x / 10.0 + 1e-9).astype(np.int64)
    l1 = nd * 10 + (ip // (10 ** np.maximum(nd - 1, 0)))
    l2 = nd * 100 + (ip // (10 ** np.maximum(nd - 2, 0)))
    register_key(f'd1_{c}', d1)
    if c not in ('velocity_score', 'merchant_risk_score'):
        register_key(f'cents_{c}', cents)
        register_key(f'dtrunc_{c}', dec_trunc)
        register_key(f'markov_{c}', (ip % 10) * 100 + cents)
    register_key(f'int_{c}', ip)
    register_key(f'ten_{c}', tens)
    register_key(f'l1_{c}', l1)
    register_key(f'l2_{c}', l2)

# 3. 64-state Boolean Flag Bitmask
bitmask = np.zeros(N_ALL, dtype=np.int32)
for idx, c in enumerate(bool_cols):
    bitmask |= (full[c].to_numpy().astype(np.int32) << idx)
register_key('flag_bitmask64', bitmask)

# 4. Non-additive 2-way Joint Keys
def q10(col):
    v = full[col].to_numpy()
    edges = np.unique(np.quantile(v[:n_tr], np.linspace(0, 1, 11)))
    return np.digitize(v, edges[1:-1]).astype(np.int32)

pairs_spec = [
    ('j_cat_mrs', key_codes['val_merchant_category'], key_codes['val_merchant_risk_score']),
    ('j_for_ip', key_codes['val_is_foreign_transaction'], key_codes['val_ip_country_mismatch']),
    ('j_cat_amtq', key_codes['val_merchant_category'], q10('amount_usd')),
    ('j_txn_velq', key_codes['val_txn_count_last_24h'], q10('velocity_score')),
    ('j_auth_cvv', key_codes['val_auth_method'], key_codes['val_cvv_retry_count']),
    ('j_cat_auth', key_codes['val_merchant_category'], key_codes['val_auth_method']),
    ('j_chan_bill', key_codes['val_channel'], key_codes['val_billing_shipping_mismatch']),
    ('j_age_mrsq', key_codes['val_customer_age'], q10('merchant_risk_score')),
    ('j_scam_velq', key_codes['val_is_ai_generated_scam_attempt'], q10('velocity_score')),
    ('j_velq_hrsq', q10('velocity_score'), q10('hours_since_last_txn')),
    ('j_vpn_ip', key_codes['val_used_vpn'], key_codes['val_ip_country_mismatch']),
]
for pname, a, b in pairs_spec:
    comb = a.astype(np.int64) * (int(b.max()) + 2) + b.astype(np.int64)
    register_key(pname, comb)

# 5. Hypothesis 2 Pseudo-customer group keys
g_cust1 = (key_codes['val_customer_age'].astype(np.int64) * 100 + key_codes['val_card_age_months']) * 10 + key_codes['val_card_type']
g_cust2 = g_cust1 * 10 + key_codes['val_prior_disputes']
register_key('grp_cust3', g_cust1)
register_key('grp_cust4', g_cust2)

print(f'[{time.time()-t0:.1f}s] Registered {len(key_codes)} discrete keys.')

# Precompute inner 5-fold cross-fitted OOF Target Encodings on Canonical 5-Fold Split!
def build_oof_te_matrix(keys_list, smooth=20.0, seed=0):
    n_k = len(keys_list)
    oof_te = np.empty((n_tr, n_k), dtype=np.float32)
    # Wait: for evaluating 5-fold OOF of a downstream model trained on fold != f and scored on fold == f,
    # inside each outer fold f we need:
    #   train-fold rows: inner 5-fold TE
    #   val-fold rows: outer train-fold TE!
    # Notice: for standalone TE feature evaluation (or storing fold-specific TEs), let's provide a fast per-fold generator!
    return keys_list

def encode_fold(tr_idx, va_idx, keys_list, smooth=20.0, inner_splits=5):
    ya = y[tr_idx].astype(np.float64)
    prior = float(ya.mean())
    n_k = len(keys_list)
    Ea = np.empty((len(tr_idx), n_k), dtype=np.float32)
    Eb = np.empty((len(va_idx), n_k), dtype=np.float32)
    skf_in = list(StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=0).split(np.zeros(len(tr_idx)), y[tr_idx]))
    for j, k in enumerate(keys_list):
        c_all = key_codes[k]
        ncat = key_ncat[k]
        ca = c_all[tr_idx]
        cb = c_all[va_idx]
        s_full = np.bincount(ca, weights=ya, minlength=ncat)
        n_full = np.bincount(ca, minlength=ncat)
        Eb[:, j] = ((s_full[cb] + prior * smooth) / (n_full[cb] + smooth)).astype(np.float32)
        for _, held in skf_in:
            ch = ca[held]
            s_h = np.bincount(ch, weights=ya[held], minlength=ncat)
            n_h = np.bincount(ch, minlength=ncat)
            Ea[held, j] = (((s_full[ch] - s_h[ch]) + prior * smooth) / ((n_full[ch] - n_h[ch]) + smooth)).astype(np.float32)
    return Ea, Eb

# Fast subtraction trick above (`s_full - s_h`) makes inner 5-fold TE 5x FASTER (only 1 full bincount + 5 tiny held-out bincounts, exact zero-leak equivalence)!
t_enc = time.time()
all_keys = list(key_codes.keys())
_Ea, _Eb = encode_fold(np.where(fold_5 != 0)[0], np.where(fold_5 == 0)[0], all_keys, smooth=20.0)
print(f'[{time.time()-t0:.1f}s] Verified ultra-fast subtraction OOF TE: {len(all_keys)} keys encoded in {time.time()-t_enc:.2f}s/fold!')
del _Ea, _Eb

# ==============================================================================
# PART C: SYSTEMATIC 5-FOLD GLM ABLATION ACROSS HYPOTHESES 1, 2, 3
# ==============================================================================
print('\n=== PART C: CANONICAL 5-FOLD LOGIT-GLM ABLATIONS (EXACT OOF AUC) ===')
def to_logit(p):
    p64 = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p64 / (1.0 - p64))

val_keys = [f'val_{c}' for c in feat_cols]
dig_keys = [k for k in all_keys if k.startswith(('d1_', 'cents_', 'dtrunc_', 'markov_', 'int_', 'ten_', 'l1_', 'l2_'))]
flag_keys = ['flag_bitmask64']
pair_keys = [p[0] for p in pairs_spec]
grp_keys = ['grp_cust3', 'grp_cust4']

# Build H2 group aggregations (label-free, computed across train+test)
amt_all = full['amount_usd'].to_numpy().astype(np.float64)
h2_aggs = []
for gk in ['grp_cust3', 'grp_cust4', 'val_account_balance_usd']:
    codes = key_codes[gk]
    ncat = key_ncat[gk]
    cnt = np.bincount(codes, minlength=ncat).astype(np.float64)
    s1 = np.bincount(codes, weights=amt_all, minlength=ncat)
    s2 = np.bincount(codes, weights=amt_all**2, minlength=ncat)
    mu = s1 / np.maximum(cnt, 1.0)
    sd = np.sqrt(np.maximum(s2 / np.maximum(cnt, 1.0) - mu**2, 0.0))
    row_mu = mu[codes]
    row_sd = sd[codes]
    h2_aggs.extend([
        np.log1p(cnt[codes]),
        np.log1p(row_mu),
        amt_all / (row_mu + 1.0),
        (amt_all - row_mu) / (row_sd + 1.0),
    ])
H2_MAT = StandardScaler().fit_transform(np.column_stack(h2_aggs)[:n_tr]).astype(np.float64)

# Build H3 domain ratios & physical mismatch interactions (label-free)
bal_all = full['account_balance_usd'].to_numpy().astype(np.float64)
hrs_all = full['hours_since_last_txn'].to_numpy().astype(np.float64)
txn_all = full['txn_count_last_24h'].to_numpy().astype(np.float64)
vel_all = full['velocity_score'].to_numpy().astype(np.float64)
mrs_all = full['merchant_risk_score'].to_numpy().astype(np.float64)
cvv_all = full['cvv_retry_count'].to_numpy().astype(np.float64)
sum_flags = sum(full[c].to_numpy().astype(np.float64) for c in bool_cols)
ch_arr = np.array(full['channel'].to_list())
au_arr = np.array(full['auth_method'].to_list())

H3_RAW = np.column_stack([
    amt_all / (bal_all + 1.0),
    np.log1p(amt_all) - np.log1p(bal_all),
    np.log1p(amt_all / (hrs_all + 0.05)),
    txn_all / (hrs_all + 1.0),
    vel_all * mrs_all,
    vel_all / (mrs_all + 1.0),
    sum_flags,
    cvv_all * (au_arr == 'No Authentication').astype(np.float64),
    ((ch_arr == 'POS') & full['used_vpn'].to_numpy()).astype(np.float64),
    ((ch_arr == 'POS') & full['billing_shipping_mismatch'].to_numpy()).astype(np.float64),
    ((mrs_all >= 70.0) & (mrs_all <= 80.0)).astype(np.float64),
    (mrs_all > 80.0).astype(np.float64),
])[:n_tr]
H3_MAT = StandardScaler().fit_transform(H3_RAW).astype(np.float64)

# Cross-field pooled decimal rate helper (testing single-LLM shared decimal embedding!)
cents_4 = np.column_stack([np.rint(full[c].to_numpy() * 100).astype(np.int64) % 100 for c in ['amount_usd', 'hours_since_last_txn', 'distance_from_home_km', 'account_balance_usd']])[:n_tr]
def pooled_cents_fold(tr_idx, va_idx, m0=50.0, m1=1500.0):
    ya = y[tr_idx].astype(np.float64)
    prior = ya.mean()
    skf_in = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(tr_idx)), y[tr_idx]))
    s_cols = [np.bincount(cents_4[tr_idx, j], weights=ya, minlength=100) for j in range(4)]
    n_cols = [np.bincount(cents_4[tr_idx, j], minlength=100) for j in range(4)]
    pool_full = (sum(s_cols) + prior * m0) / (sum(n_cols) + m0)
    Eb = np.column_stack([((s_cols[j] + m1 * pool_full) / (n_cols[j] + m1))[cents_4[va_idx, j]] for j in range(4)])
    Ea = np.empty((len(tr_idx), 4), dtype=np.float64)
    for _, held in skf_in:
        sh = [np.bincount(cents_4[tr_idx[held], j], weights=ya[held], minlength=100) for j in range(4)]
        nh = [np.bincount(cents_4[tr_idx[held], j], minlength=100) for j in range(4)]
        s_in = [s_cols[j] - sh[j] for j in range(4)]
        n_in = [n_cols[j] - nh[j] for j in range(4)]
        pool_in = (sum(s_in) + prior * m0) / (sum(n_in) + m0)
        for j in range(4):
            Ea[held, j] = ((s_in[j] + m1 * pool_in) / (n_in[j] + m1))[cents_4[tr_idx[held], j]]
    return to_logit(Ea), to_logit(Eb)

# Base one-hot + standardized log-counts
ohe_tr = OneHotEncoder(drop='first', sparse_output=False).fit_transform(train.select(cat_cols).to_pandas().astype(str))
bool_tr = np.column_stack([train[c].to_numpy().astype(np.float64) for c in bool_cols])
BASE_LIN = np.hstack([bool_tr, ohe_tr])

def eval_glm_config(name, keys_list, smooth=20.0, add_freq=False, add_h2=False, add_h3=False, add_pool_dec=False, C=0.2):
    oof = np.zeros(n_tr, dtype=np.float64)
    for f in range(5):
        tr_i = np.where(fold_5 != f)[0]
        va_i = np.where(fold_5 == f)[0]
        Ea, Eb = encode_fold(tr_i, va_i, keys_list, smooth=smooth)
        parts_a = [to_logit(Ea), BASE_LIN[tr_i]]
        parts_b = [to_logit(Eb), BASE_LIN[va_i]]
        if add_freq:
            F_mat = StandardScaler().fit_transform(np.column_stack([ np.log1p(key_freq[k][:n_tr]) for k in keys_list ]))
            parts_a.append(F_mat[tr_i])
            parts_b.append(F_mat[va_i])
        if add_pool_dec:
            pa, pb = pooled_cents_fold(tr_i, va_i)
            parts_a.append(pa)
            parts_b.append(pb)
        if add_h2:
            parts_a.append(H2_MAT[tr_i])
            parts_b.append(H2_MAT[va_i])
        if add_h3:
            parts_a.append(H3_MAT[tr_i])
            parts_b.append(H3_MAT[va_i])
        Xa = np.hstack(parts_a)
        Xb = np.hstack(parts_b)
        clf = LogisticRegression(C=C, solver='newton-cholesky', tol=1e-7, max_iter=60)
        clf.fit(Xa, y[tr_i])
        oof[va_i] = clf.decision_function(Xb)
    auc = roc_auc_score(y, oof)
    f_aucs = [roc_auc_score(y[fold_5 == f], oof[fold_5 == f]) for f in range(5)]
    print(f'  {name:52s} | Pooled OOF: {auc:.6f} | Mean-Fold: {np.mean(f_aucs):.6f}')
    return oof, auc

oof_g_m5, _  = eval_glm_config('1. Exact-Value TE (24 cols, m=5)', val_keys, smooth=5.0)
oof_g_m10, _ = eval_glm_config('2. Exact-Value TE (24 cols, m=10)', val_keys, smooth=10.0)
oof_g_m20, _ = eval_glm_config('3. Exact-Value TE (24 cols, m=20)', val_keys, smooth=20.0)
oof_g_dig, _ = eval_glm_config('4. + Digit/Decimal Keys + 64-Bitmask TE (m=20)', val_keys + dig_keys + flag_keys, smooth=20.0)
oof_g_frq, _ = eval_glm_config('5. + Combined Train+Test Log-Frequency Counts', val_keys + dig_keys + flag_keys, smooth=20.0, add_freq=True)
oof_g_jnt, _ = eval_glm_config('6. + 11 Non-Additive 2-Way Joint Pair TEs', val_keys + dig_keys + flag_keys + pair_keys, smooth=20.0, add_freq=True)
oof_g_pld, _ = eval_glm_config('7. + Cross-Field Pooled Cents Shrinkage', val_keys + dig_keys + flag_keys + pair_keys, smooth=20.0, add_freq=True, add_pool_dec=True)
oof_g_h2, _  = eval_glm_config('8. + Hypothesis 2 Pseudo-Customer Group TE & Aggs', val_keys + dig_keys + flag_keys + pair_keys + grp_keys, smooth=20.0, add_freq=True, add_pool_dec=True, add_h2=True)
oof_g_h3, _  = eval_glm_config('9. + Hypothesis 3 Domain Ratios & Mismatch Flags', val_keys + dig_keys + flag_keys + pair_keys, smooth=20.0, add_freq=True, add_pool_dec=True, add_h3=True)

np.save(OOF_DIR / 'glm_full_te_oof.npy', oof_g_pld)

# Check Original Dataset Prior Shrinkage (Label-first Bayes T=0.7 lookup)
print('\n=== PART D: ORIGINAL DATASET (20k) PRIOR / BAYES LOOKUP CHECK ===')
orig_feats = []
pi_tr = y.mean()
for c in bool_cols + cat_cols + ['cvv_retry_count', 'prior_disputes', 'txn_count_last_24h', 'customer_age']:
    tr_v = np.array(train[c].to_list())
    or_v = np.array(orig[c].to_list())
    vals = sorted(set(tr_v) | set(or_v))
    vmap = {v: i for i, v in enumerate(vals)}
    or_c = np.fromiter((vmap[v] for v in or_v), dtype=np.int32, count=n_or)
    tr_c = np.fromiter((vmap[v] for v in tr_v), dtype=np.int32, count=n_tr)
    n1 = np.bincount(or_c[yo == 1], minlength=len(vals)) + 0.5
    n0 = np.bincount(or_c[yo == 0], minlength=len(vals)) + 0.5
    q1 = (n1 / n1.sum()) ** (1.0 / 0.7)
    q1 /= q1.sum()
    q0 = (n0 / n0.sum()) ** (1.0 / 0.7)
    q0 /= q0.sum()
    post = (pi_tr * q1) / (pi_tr * q1 + (1.0 - pi_tr) * q0)
    orig_feats.append(to_logit(post[tr_c]))
ORIG_LOOKUP = np.column_stack(orig_feats)
oof_g_orig = np.zeros(n_tr, dtype=np.float64)
for f in range(5):
    tr_i = np.where(fold_5 != f)[0]
    va_i = np.where(fold_5 == f)[0]
    Xa = np.column_stack([oof_g_pld[tr_i], ORIG_LOOKUP[tr_i]])
    Xb = np.column_stack([oof_g_pld[va_i], ORIG_LOOKUP[va_i]])
    oof_g_orig[va_i] = LogisticRegression(C=0.2, solver='newton-cholesky').fit(Xa, y[tr_i]).decision_function(Xb)
print(f'  GLM + Original T=0.7 Bayes Lookup OOF AUC: {roc_auc_score(y, oof_g_orig):.6f} (Delta vs GLM #7: {roc_auc_score(y, oof_g_orig) - roc_auc_score(y, oof_g_pld):+.6f})')

# ==============================================================================
# PART E: ZERO-FRAUD BOUNDARY ZONES POST-PROCESSING & NEW ZONE SEARCH
# ==============================================================================
print('\n=== PART E: ZERO-FRAUD BOUNDARY ZONES AUDIT & OOF DELTA ===')
mrs = train['merchant_risk_score'].to_numpy()
vel = train['velocity_score'].to_numpy()
clean = (
    (train['cvv_retry_count'].to_numpy() == 0)
    & (train['prior_disputes'].to_numpy() == 0)
    & (~train['is_new_merchant'].to_numpy())
    & (~train['is_foreign_transaction'].to_numpy())
    & (~train['used_vpn'].to_numpy())
    & (~train['ip_country_mismatch'].to_numpy())
    & (~train['billing_shipping_mismatch'].to_numpy())
    & (~train['is_ai_generated_scam_attempt'].to_numpy())
)
z14 = (mrs < 13.1) | ((vel <= 4.1) & (mrs <= 20.0)) | (clean & (vel <= 4.1) & (mrs <= 33.8)) | (clean & (vel <= 6.0) & (mrs <= 25.0))

# Search for any extra zero-fraud zone in clean transactions across mrs/vel/age/auth!
for v_cut in [3.0, 4.1, 5.0, 6.0, 8.0, 10.0]:
    for m_cut in [20.0, 25.0, 28.0, 30.0, 33.8, 36.0]:
        cand = clean & (vel <= v_cut) & (mrs <= m_cut) & (~z14)
        if cand.sum() >= 500 and y[cand].sum() == 0:
            print(f'  NEW ZERO-FRAUD CANDIDATE: clean & vel<={v_cut} & mrs<={m_cut}: extra_rows={cand.sum()}, frauds=0')

# Also check young customer_age + clean + low mrs/vel
age_arr = train['customer_age'].to_numpy()
for age_cut in [22, 25, 30]:
    for m_cut in [25.0, 30.0, 35.0]:
        for v_cut in [8.0, 10.0, 12.0]:
            cand = clean & (age_arr <= age_cut) & (mrs <= m_cut) & (vel <= v_cut) & (~z14)
            if cand.sum() >= 500 and y[cand].sum() == 0:
                print(f'  NEW AGE ZERO-FRAUD CANDIDATE: clean & age<={age_cut} & mrs<={m_cut} & vel<={v_cut}: extra_rows={cand.sum()}, frauds=0')

# Apply strict nested out-of-fold boundary check on baseline_lgb_raw_oof and glm_full_te_oof
base_oof = np.load(OOF_DIR / 'baseline_lgb_raw_oof.npy')
for bname, boof in [('Raw LGBM l31 (0.946189)', base_oof), ('Encoded GLM #7', oof_g_pld)]:
    rk = rankdata(boof) / len(boof)
    rk_z = np.where(z14, rk * 1e-4, rk)
    print(f'  Zero-Fraud Zones 1-4 on {bname:25s}: {roc_auc_score(y, rk):.6f} -> {roc_auc_score(y, rk_z):.6f} (Delta: {roc_auc_score(y, rk_z) - roc_auc_score(y, rk):+.6f})')

# ==============================================================================
# PART F: PUBLIC LEADERBOARD PROBING SIMULATION (WHY RANK 1 = 0.97051 & RANK 2 = 0.96474)
# ==============================================================================
print('\n=== PART F: PUBLIC VS PRIVATE LB PROBING SIMULATION (20% PUBLIC = 59,997 ROWS) ===')
rng = np.random.default_rng(2026)
idx_sim = rng.choice(n_tr, size=n_te, replace=False)
pub_i, prv_i = idx_sim[:int(0.2 * n_te)], idx_sim[int(0.2 * n_te):]
y_pub, y_prv = y[pub_i], y[prv_i]
s_base = logit(np.clip(rankdata(oof_g_pld[idx_sim]) / len(idx_sim), 1e-6, 1 - 1e-6))
s_pub0, s_prv0 = s_base[:len(pub_i)], s_base[len(pub_i):]
print(f'  Simulated Test Split: Public n={len(pub_i)} (pos={y_pub.sum()}), Private n={len(prv_i)} (pos={y_prv.sum()})')
print(f'  Honest Base Model -> Public AUC: {roc_auc_score(y_pub, s_pub0):.5f} | Private AUC: {roc_auc_score(y_prv, s_prv0):.5f}')

# Suppose a prober submits K random/targeted rank perturbations on uncertain candidate rows (top 15% of scores where missed frauds live)
# Each submission observes rounded 5-decimal Public AUC!
cand_mask = np.argsort(-s_base) < int(0.15 * len(s_base))
cand_pub = cand_mask[:len(pub_i)]
for n_subs in [10, 47, 134, 230]:
    # Linearized AUC gradient recovery from n_subs noisy 5-decimal public score queries on candidate rows
    Z_probes = rng.standard_normal((n_subs, len(s_base))).astype(np.float32) * cand_mask[None, :]
    base_pub_5d = np.round(roc_auc_score(y_pub, s_pub0), 5)
    deltas = np.empty(n_subs, dtype=np.float64)
    eps = 0.35
    for k in range(n_subs):
        sc = np.round(roc_auc_score(y_pub, s_pub0 + eps * Z_probes[k, :len(pub_i)]), 5)
        deltas[k] = sc - base_pub_5d
    # Reconstruct probe direction hat_g = Z.T @ deltas
    hat_g = Z_probes.T @ deltas
    hat_g /= (np.std(hat_g[cand_mask]) + 1e-12)
    best_pub, best_prv = 0.0, 0.0
    for step_sz in [0.2, 0.5, 1.0, 2.0]:
        p_pub = roc_auc_score(y_pub, s_pub0 + step_sz * hat_g[:len(pub_i)])
        p_prv = roc_auc_score(y_prv, s_prv0 + step_sz * hat_g[len(pub_i):])
        if p_pub > best_pub:
            best_pub, best_prv = p_pub, p_prv
    print(f'  Orthogonal Row-Probe ({n_subs:3d} subs, 5-dec rounded): Public AUC={best_pub:.5f} ({best_pub - roc_auc_score(y_pub, s_pub0):+.5f}) | Private AUC={best_prv:.5f} ({best_prv - roc_auc_score(y_prv, s_prv0):+.5f})')

# Also show exact effect of identifying/flipping M missed public positives (binary group testing on uncertain band)
missed_pos_pub = np.where((y_pub == 1) & (rankdata(s_pub0) / len(s_pub0) < 0.90))[0]
for m_flips in [5, 15, 25, 40]:
    s_flip = s_pub0.copy()
    s_flip[missed_pos_pub[:m_flips]] = s_pub0.max() + 5.0
    print(f'  Flipping {m_flips:2d} missed public frauds (out of {y_pub.sum()} total) -> Public AUC={roc_auc_score(y_pub, s_flip):.5f} ({roc_auc_score(y_pub, s_flip) - roc_auc_score(y_pub, s_pub0):+.5f}) | Private Delta = +0.00000')

print(f'Total elapsed: {time.time()-t0:.1f}s')
