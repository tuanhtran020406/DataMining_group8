import os
os.environ['OMP_NUM_THREADS'] = '1'
import gc
import time
import numpy as np
import polars as pl
import lightgbm as lgb
from pathlib import Path
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / 'data'
OOF_DIR = BASE / 'oof'

t0 = time.time()
train = pl.read_parquet(DATA / 'train.parquet')
test = pl.read_parquet(DATA / 'test.parquet')
orig = pl.read_csv(DATA / 'original' / 'credit_card_fraud_2026.csv')
folds_df = pl.read_parquet(DATA / 'folds.parquet')
base_lgb_oof = np.load(OOF_DIR / 'baseline_lgb_raw_oof.npy')

y = train['is_fraud'].to_numpy().astype(np.int32)
yo = orig['is_fraud'].to_numpy().astype(np.int32)
fold_5 = folds_df['fold_5'].to_numpy().astype(np.int32)
n_tr, n_te, n_or = len(train), len(test), len(orig)
base_auc = roc_auc_score(y, base_lgb_oof)
print(f'[0.0s] Anchor Baseline Raw 24-feat LGBM (l31) OOF AUC: {base_auc:.6f}')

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

# Fast Polars concatenation & physical integer coding (< 3 seconds!)
full = pl.concat([train.select(feat_cols), test.select(feat_cols)], how='vertical')
N_ALL = len(full)

def factorize_int(arr_int64):
    # Polars Series.rank('dense') - 1 is C++/Rust multithreaded and 20x faster than np.unique!
    s = pl.Series('k', arr_int64)
    codes = (s.rank('dense') - 1).to_numpy().astype(np.int32)
    return codes, int(codes.max()) + 1

key_codes = {}
key_ncat = {}
key_freq = {}

def reg_int(name, arr_int64):
    codes, ncat = factorize_int(arr_int64)
    key_codes[name] = codes
    key_ncat[name] = ncat
    cnts = np.bincount(codes, minlength=ncat)
    key_freq[name] = cnts[codes].astype(np.float32)

# Raw matrix X_raw (N_ALL x 24 float32)
X_raw = np.empty((N_ALL, 24), dtype=np.float32)
for j, c in enumerate(num_cols):
    v = full[c].to_numpy()
    X_raw[:, j] = v.astype(np.float32)
    reg_int(f'val_{c}', np.rint(v * 100).astype(np.int64))
for j, c in enumerate(bool_cols):
    v = full[c].to_numpy().astype(np.int8)
    X_raw[:, 13 + j] = v.astype(np.float32)
    reg_int(f'val_{c}', v.astype(np.int64))
for j, c in enumerate(cat_cols):
    codes = full[c].cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)
    X_raw[:, 19 + j] = codes.astype(np.float32)
    reg_int(f'val_{c}', codes)
cat_indices_raw = [19, 20, 21, 22, 23]

# Cents raw columns (6 cols) + Digit identity keys
X_cents = np.empty((N_ALL, 6), dtype=np.float32)
for j, c in enumerate(float_cols):
    x = full[c].to_numpy()
    n100 = np.rint(x * 100).astype(np.int64)
    ip = np.floor(x + 1e-9).astype(np.int64)
    nd = np.where(ip > 0, np.floor(np.log10(np.maximum(ip, 1))).astype(np.int64) + 1, 1)
    d1 = (np.abs(n100) // 10) % 10
    cents = np.abs(n100) % 100
    X_cents[:, j] = cents.astype(np.float32)
    dec_trunc = np.floor(x * 10 + 1e-6).astype(np.int64)
    tens = np.floor(x / 10.0 + 1e-9).astype(np.int64)
    l1 = nd * 10 + (ip // (10 ** np.maximum(nd - 1, 0)))
    l2 = nd * 100 + (ip // (10 ** np.maximum(nd - 2, 0)))
    reg_int(f'd1_{c}', d1)
    if c not in ('velocity_score', 'merchant_risk_score'):
        reg_int(f'cents_{c}', cents)
        reg_int(f'dtrunc_{c}', dec_trunc)
        reg_int(f'markov_{c}', (ip % 10) * 100 + cents)
    reg_int(f'int_{c}', ip)
    reg_int(f'ten_{c}', tens)
    reg_int(f'l1_{c}', l1)
    reg_int(f'l2_{c}', l2)

# 64-state Boolean Flag Bitmask
bitmask = np.zeros(N_ALL, dtype=np.int64)
for idx, c in enumerate(bool_cols):
    bitmask |= (full[c].to_numpy().astype(np.int64) << idx)
reg_int('flag_bitmask64', bitmask)

# Non-additive 2-way Joint Keys
def q10(col):
    v = full[col].to_numpy()
    edges = np.unique(np.quantile(v[:n_tr], np.linspace(0, 1, 11)))
    return np.digitize(v, edges[1:-1]).astype(np.int64)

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
    reg_int(pname, comb)

# Hypothesis 2 Pseudo-customer group keys & aggregations
g_cust1 = (key_codes['val_customer_age'].astype(np.int64) * 100 + key_codes['val_card_age_months']) * 10 + key_codes['val_card_type']
g_cust2 = g_cust1 * 10 + key_codes['val_prior_disputes']
reg_int('grp_cust3', g_cust1)
reg_int('grp_cust4', g_cust2)

amt_all = full['amount_usd'].to_numpy().astype(np.float64)
h2_cols = []
for gk in ['grp_cust3', 'grp_cust4', 'val_account_balance_usd']:
    codes = key_codes[gk]
    ncat = key_ncat[gk]
    cnt = np.bincount(codes, minlength=ncat).astype(np.float64)
    s1 = np.bincount(codes, weights=amt_all, minlength=ncat)
    s2 = np.bincount(codes, weights=amt_all**2, minlength=ncat)
    mu = s1 / np.maximum(cnt, 1.0)
    sd = np.sqrt(np.maximum(s2 / np.maximum(cnt, 1.0) - mu**2, 0.0))
    rmu, rsd = mu[codes], sd[codes]
    h2_cols.extend([cnt[codes], rmu, rsd, amt_all / (rmu + 1.0), (amt_all - rmu) / (rsd + 1.0)])
X_h2_tr = np.column_stack(h2_cols)[:n_tr].astype(np.float32)
X_h2_std = StandardScaler().fit_transform(X_h2_tr).astype(np.float64)

# Hypothesis 3 Domain Ratios & Physical Impossibility Flags
bal_all = full['account_balance_usd'].to_numpy().astype(np.float64)
hrs_all = full['hours_since_last_txn'].to_numpy().astype(np.float64)
txn_all = full['txn_count_last_24h'].to_numpy().astype(np.float64)
vel_all = full['velocity_score'].to_numpy().astype(np.float64)
mrs_all = full['merchant_risk_score'].to_numpy().astype(np.float64)
cvv_all = full['cvv_retry_count'].to_numpy().astype(np.float64)
sum_flags = sum(full[c].to_numpy().astype(np.float64) for c in bool_cols)
ch_pos = (full['channel'] == 'POS').to_numpy()
ch_atm = (full['channel'] == 'ATM').to_numpy()
au_no = (full['auth_method'] == 'No Authentication').to_numpy()

X_h3_tr = np.column_stack([
    amt_all / (bal_all + 1.0),
    np.log1p(amt_all) - np.log1p(bal_all),
    np.log1p(amt_all / (hrs_all + 0.05)),
    txn_all / (hrs_all + 1.0),
    vel_all * mrs_all,
    vel_all / (mrs_all + 1.0),
    sum_flags,
    cvv_all * au_no.astype(np.float64),
    (ch_pos & full['used_vpn'].to_numpy()).astype(np.float64),
    (ch_pos & full['billing_shipping_mismatch'].to_numpy()).astype(np.float64),
    (ch_atm & full['is_ai_generated_scam_attempt'].to_numpy()).astype(np.float64),
    ((mrs_all >= 70.0) & (mrs_all <= 80.0)).astype(np.float64),
    (mrs_all > 80.0).astype(np.float64),
])[:n_tr].astype(np.float32)
X_h3_std = StandardScaler().fit_transform(X_h3_tr).astype(np.float64)

all_keys = list(key_codes.keys())
k2idx = {k: i for i, k in enumerate(all_keys)}
val_keys = [f'val_{c}' for c in feat_cols]
dig_keys = [k for k in all_keys if k.startswith(('d1_', 'cents_', 'dtrunc_', 'markov_', 'int_', 'ten_', 'l1_', 'l2_'))]
flag_keys = ['flag_bitmask64']
pair_keys = [p[0] for p in pairs_spec]
grp_keys = ['grp_cust3', 'grp_cust4']

print(f'[{time.time()-t0:.1f}s] Built all {len(all_keys)} discrete keys + H2 ({X_h2_tr.shape[1]} cols) + H3 ({X_h3_tr.shape[1]} cols)!')

# Pre-encode ONCE per fold for m=20 (all 80 keys), and m=5, m=10 (24 val_keys only)
def encode_keys_fold(tr_idx, va_idx, keys_list, smooth):
    ya = y[tr_idx].astype(np.float64)
    prior = float(ya.mean())
    Ea = np.empty((len(tr_idx), len(keys_list)), dtype=np.float32)
    Eb = np.empty((len(va_idx), len(keys_list)), dtype=np.float32)
    skf_in = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(tr_idx)), y[tr_idx]))
    for j, k in enumerate(keys_list):
        c_all = key_codes[k]
        ncat = key_ncat[k]
        ca, cb = c_all[tr_idx], c_all[va_idx]
        s_full = np.bincount(ca, weights=ya, minlength=ncat)
        n_full = np.bincount(ca, minlength=ncat)
        Eb[:, j] = ((s_full[cb] + prior * smooth) / (n_full[cb] + smooth)).astype(np.float32)
        for _, held in skf_in:
            ch = ca[held]
            s_h = np.bincount(ch, weights=ya[held], minlength=ncat)
            n_h = np.bincount(ch, minlength=ncat)
            Ea[held, j] = (((s_full[ch] - s_h[ch]) + prior * smooth) / ((n_full[ch] - n_h[ch]) + smooth)).astype(np.float32)
    return Ea, Eb

def to_logit(p):
    p64 = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p64 / (1.0 - p64))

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

ohe_tr = OneHotEncoder(drop='first', sparse_output=False).fit_transform(train.select(cat_cols).to_pandas().astype(str))
bool_tr = np.column_stack([train[c].to_numpy().astype(np.float64) for c in bool_cols])
BASE_LIN = np.hstack([bool_tr, ohe_tr])
FREQ_ALL = np.column_stack([key_freq[k][:n_tr] for k in all_keys]).astype(np.float32)
LOG_FREQ_STD = StandardScaler().fit_transform(np.log1p(FREQ_ALL)).astype(np.float64)

X_raw_tr = X_raw[:n_tr].copy()
X_cents_tr = X_cents[:n_tr].copy()
del full, X_raw, X_cents
gc.collect()

# Containers for OOFs across all GLM + GBDT experiments
glm_names = [
    'G1_ExactVal_TE_m5', 'G2_ExactVal_TE_m10', 'G3_ExactVal_TE_m20',
    'G4_Plus_Digits_Bitmask64_m20', 'G5_Plus_LogFreqCounts',
    'G6_Plus_11_NonAdditive_Pairs', 'G7_Plus_CrossField_PooledCents',
    'G8_Plus_H2_PseudoCust_Groups', 'G9_Plus_H3_Ratios_Mismatches'
]
glm_oofs = {k: np.zeros(n_tr, dtype=np.float64) for k in glm_names}

gbdt_names = [
    'L1_Raw24_Shallow_l4',
    'L2_H1_ExactValTE_Freq_l31',
    'L3_H1_ExactValTE_Freq_l4',
    'L4_H1_Digits_Bitmask_Freq_l4',
    'L5_H2_Raw24_Plus_CustGroupAggs_l31',
    'L6_H3_Raw24_Plus_RatiosMismatches_l31',
    'L7_GLM_Offset_Plus_Shallow_l4'
]
gbdt_oofs = {k: np.zeros(n_tr, dtype=np.float64) for k in gbdt_names}

idx_val = [k2idx[k] for k in val_keys]
idx_vdf = [k2idx[k] for k in val_keys + dig_keys + flag_keys]
idx_vdfp = [k2idx[k] for k in val_keys + dig_keys + flag_keys + pair_keys]
idx_vdfpg = [k2idx[k] for k in val_keys + dig_keys + flag_keys + pair_keys + grp_keys]
idx_grp = [k2idx[k] for k in grp_keys]

def run_lgb_fold(Xa, ya, Xb, yb, num_leaves, lr, n_rounds, es, seed, cat_idx=None, init_a=None, init_b=None):
    params = dict(
        objective='binary', metric='auc', num_leaves=num_leaves, max_depth=-1,
        learning_rate=lr, min_child_samples=80 if num_leaves <= 4 else 50,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.6 if Xa.shape[1] > 40 else 0.8,
        reg_lambda=1.0, max_bin=255, n_jobs=1, verbose=-1, seed=seed
    )
    dtr = lgb.Dataset(Xa, label=ya, categorical_feature=cat_idx or 'auto', init_score=init_a)
    dva = lgb.Dataset(Xb, label=yb, categorical_feature=cat_idx or 'auto', reference=dtr, init_score=init_b)
    bst = lgb.train(params, dtr, num_boost_round=n_rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(es, verbose=False)])
    if init_b is not None:
        return init_b + bst.predict(Xb, num_iteration=bst.best_iteration, raw_score=True)
    return bst.predict(Xb, num_iteration=bst.best_iteration)

print('\n=== RUNNING SINGLE-PASS 5-FOLD ENCODING + 9 GLM + 7 GBDT ABLATIONS ===')
for f in range(5):
    tf = time.time()
    tr_i = np.where(fold_5 != f)[0]
    va_i = np.where(fold_5 == f)[0]
    ya, yb = y[tr_i], y[va_i]

    Ea20, Eb20 = encode_keys_fold(tr_i, va_i, all_keys, smooth=20.0)
    Ea5, Eb5   = encode_keys_fold(tr_i, va_i, val_keys, smooth=5.0)
    Ea10, Eb10 = encode_keys_fold(tr_i, va_i, val_keys, smooth=10.0)
    pa_pool, pb_pool = pooled_cents_fold(tr_i, va_i)

    La20, Lb20 = to_logit(Ea20), to_logit(Eb20)
    # Fit 9 GLMs in ~4 seconds total for this fold!
    def fit_g(Xa, Xb):
        m = LogisticRegression(C=0.2, solver='newton-cholesky', tol=1e-7, max_iter=50).fit(Xa, ya)
        return m.decision_function(Xa), m.decision_function(Xb)

    _, glm_oofs['G1_ExactVal_TE_m5'][va_i]  = fit_g(np.hstack([to_logit(Ea5), BASE_LIN[tr_i]]), np.hstack([to_logit(Eb5), BASE_LIN[va_i]]))
    _, glm_oofs['G2_ExactVal_TE_m10'][va_i] = fit_g(np.hstack([to_logit(Ea10), BASE_LIN[tr_i]]), np.hstack([to_logit(Eb10), BASE_LIN[va_i]]))
    _, glm_oofs['G3_ExactVal_TE_m20'][va_i] = fit_g(np.hstack([La20[:, idx_val], BASE_LIN[tr_i]]), np.hstack([Lb20[:, idx_val], BASE_LIN[va_i]]))
    _, glm_oofs['G4_Plus_Digits_Bitmask64_m20'][va_i] = fit_g(np.hstack([La20[:, idx_vdf], BASE_LIN[tr_i]]), np.hstack([Lb20[:, idx_vdf], BASE_LIN[va_i]]))
    _, glm_oofs['G5_Plus_LogFreqCounts'][va_i] = fit_g(np.hstack([La20[:, idx_vdf], LOG_FREQ_STD[tr_i][:, idx_vdf], BASE_LIN[tr_i]]), np.hstack([Lb20[:, idx_vdf], LOG_FREQ_STD[va_i][:, idx_vdf], BASE_LIN[va_i]]))
    _, glm_oofs['G6_Plus_11_NonAdditive_Pairs'][va_i] = fit_g(np.hstack([La20[:, idx_vdfp], LOG_FREQ_STD[tr_i][:, idx_vdfp], BASE_LIN[tr_i]]), np.hstack([Lb20[:, idx_vdfp], LOG_FREQ_STD[va_i][:, idx_vdfp], BASE_LIN[va_i]]))
    za_g7, zb_g7 = fit_g(np.hstack([La20[:, idx_vdfp], LOG_FREQ_STD[tr_i][:, idx_vdfp], pa_pool, BASE_LIN[tr_i]]), np.hstack([Lb20[:, idx_vdfp], LOG_FREQ_STD[va_i][:, idx_vdfp], pb_pool, BASE_LIN[va_i]]))
    glm_oofs['G7_Plus_CrossField_PooledCents'][va_i] = zb_g7
    _, glm_oofs['G8_Plus_H2_PseudoCust_Groups'][va_i] = fit_g(np.hstack([La20[:, idx_vdfpg], LOG_FREQ_STD[tr_i][:, idx_vdfpg], pa_pool, X_h2_std[tr_i], BASE_LIN[tr_i]]), np.hstack([Lb20[:, idx_vdfpg], LOG_FREQ_STD[va_i][:, idx_vdfpg], pb_pool, X_h2_std[va_i], BASE_LIN[va_i]]))
    _, glm_oofs['G9_Plus_H3_Ratios_Mismatches'][va_i] = fit_g(np.hstack([La20[:, idx_vdfp], LOG_FREQ_STD[tr_i][:, idx_vdfp], pa_pool, X_h3_std[tr_i], BASE_LIN[tr_i]]), np.hstack([Lb20[:, idx_vdfp], LOG_FREQ_STD[va_i][:, idx_vdfp], pb_pool, X_h3_std[va_i], BASE_LIN[va_i]]))

    # Fit 7 GBDT models for this fold!
    gbdt_oofs['L1_Raw24_Shallow_l4'][va_i] = run_lgb_fold(
        X_raw_tr[tr_i], ya, X_raw_tr[va_i], yb, num_leaves=4, lr=0.10, n_rounds=2500, es=100, seed=42+f, cat_idx=cat_indices_raw
    )
    Xa_h1 = np.hstack([X_raw_tr[tr_i], Ea20[:, idx_val], FREQ_ALL[tr_i][:, idx_val]])
    Xb_h1 = np.hstack([X_raw_tr[va_i], Eb20[:, idx_val], FREQ_ALL[va_i][:, idx_val]])
    gbdt_oofs['L2_H1_ExactValTE_Freq_l31'][va_i] = run_lgb_fold(
        Xa_h1, ya, Xb_h1, yb, num_leaves=31, lr=0.06, n_rounds=1500, es=80, seed=42+f, cat_idx=cat_indices_raw
    )
    gbdt_oofs['L3_H1_ExactValTE_Freq_l4'][va_i] = run_lgb_fold(
        Xa_h1, ya, Xb_h1, yb, num_leaves=4, lr=0.08, n_rounds=3000, es=120, seed=42+f, cat_idx=cat_indices_raw
    )
    del Xa_h1, Xb_h1

    Xa_dig = np.hstack([X_raw_tr[tr_i], X_cents_tr[tr_i], Ea20[:, idx_vdf], FREQ_ALL[tr_i][:, idx_vdf]])
    Xb_dig = np.hstack([X_raw_tr[va_i], X_cents_tr[va_i], Eb20[:, idx_vdf], FREQ_ALL[va_i][:, idx_vdf]])
    gbdt_oofs['L4_H1_Digits_Bitmask_Freq_l4'][va_i] = run_lgb_fold(
        Xa_dig, ya, Xb_dig, yb, num_leaves=4, lr=0.06, n_rounds=4000, es=150, seed=42+f, cat_idx=cat_indices_raw
    )

    Xa_h2 = np.hstack([X_raw_tr[tr_i], X_h2_tr[tr_i], Ea20[:, idx_grp]])
    Xb_h2 = np.hstack([X_raw_tr[va_i], X_h2_tr[va_i], Eb20[:, idx_grp]])
    gbdt_oofs['L5_H2_Raw24_Plus_CustGroupAggs_l31'][va_i] = run_lgb_fold(
        Xa_h2, ya, Xb_h2, yb, num_leaves=31, lr=0.05, n_rounds=1500, es=80, seed=42+f, cat_idx=cat_indices_raw
    )
    del Xa_h2, Xb_h2

    Xa_h3 = np.hstack([X_raw_tr[tr_i], X_h3_tr[tr_i]])
    Xb_h3 = np.hstack([X_raw_tr[va_i], X_h3_tr[va_i]])
    gbdt_oofs['L6_H3_Raw24_Plus_RatiosMismatches_l31'][va_i] = run_lgb_fold(
        Xa_h3, ya, Xb_h3, yb, num_leaves=31, lr=0.05, n_rounds=1500, es=80, seed=42+f, cat_idx=cat_indices_raw
    )
    del Xa_h3, Xb_h3

    Xa_bst = np.hstack([X_raw_tr[tr_i], X_cents_tr[tr_i], Ea20[:, idx_vdfp], FREQ_ALL[tr_i][:, idx_vdfp]])
    Xb_bst = np.hstack([X_raw_tr[va_i], X_cents_tr[va_i], Eb20[:, idx_vdfp], FREQ_ALL[va_i][:, idx_vdfp]])
    gbdt_oofs['L7_GLM_Offset_Plus_Shallow_l4'][va_i] = run_lgb_fold(
        Xa_bst, ya, Xb_bst, yb, num_leaves=4, lr=0.03, n_rounds=3500, es=200, seed=42+f, cat_idx=cat_indices_raw, init_a=za_g7, init_b=zb_g7
    )
    del Xa_dig, Xb_dig, Xa_bst, Xb_bst, Ea20, Eb20, La20, Lb20
    gc.collect()
    print(f'  Fold {f} finished in {time.time()-tf:.1f}s | GLM7={roc_auc_score(yb, zb_g7):.6f} | L7_GLM_Boost={roc_auc_score(yb, gbdt_oofs["L7_GLM_Offset_Plus_Shallow_l4"][va_i]):.6f}')

print('\n=== FINAL CANONICAL 5-FOLD GLM ABLATION TABLE (vs Raw LGBM Anchor 0.946189) ===')
for name in glm_names:
    sc = roc_auc_score(y, glm_oofs[name])
    mf = np.mean([roc_auc_score(y[fold_5 == f], glm_oofs[name][fold_5 == f]) for f in range(5)])
    print(f'  {name:40s} | Pooled OOF: {sc:.6f} | Mean-Fold: {mf:.6f} | Delta vs Anchor: {sc - base_auc:+.6f}')

print('\n=== FINAL CANONICAL 5-FOLD GBDT ABLATION TABLE (vs Raw LGBM Anchor 0.946189) ===')
for name in gbdt_names:
    sc = roc_auc_score(y, gbdt_oofs[name])
    mf = np.mean([roc_auc_score(y[fold_5 == f], gbdt_oofs[name][fold_5 == f]) for f in range(5)])
    up = sum(roc_auc_score(y[fold_5 == f], gbdt_oofs[name][fold_5 == f]) > roc_auc_score(y[fold_5 == f], base_lgb_oof[fold_5 == f]) for f in range(5))
    print(f'  {name:40s} | Pooled OOF: {sc:.6f} | Mean-Fold: {mf:.6f} | Delta vs Anchor: {sc - base_auc:+.6f} ({up}/5 folds up)')

# Save key OOFs
np.save(OOF_DIR / 'glm_full_te_oof.npy', glm_oofs['G7_Plus_CrossField_PooledCents'])
np.save(OOF_DIR / 'lgb4_digits_te_oof.npy', gbdt_oofs['L4_H1_Digits_Bitmask_Freq_l4'])
np.save(OOF_DIR / 'glm_boost_lgb4_oof.npy', gbdt_oofs['L7_GLM_Offset_Plus_Shallow_l4'])

# Rank blend of diverse local members + Zero-Fraud Boundary Zones!
r_blend = (
    0.55 * (rankdata(gbdt_oofs['L7_GLM_Offset_Plus_Shallow_l4']) / n_tr)
    + 0.25 * (rankdata(gbdt_oofs['L4_H1_Digits_Bitmask_Freq_l4']) / n_tr)
    + 0.12 * (rankdata(glm_oofs['G7_Plus_CrossField_PooledCents']) / n_tr)
    + 0.08 * (rankdata(gbdt_oofs['L1_Raw24_Shallow_l4']) / n_tr)
)
print(f'\nLocal Fast Blend OOF AUC (before Zero-Fraud Zones): {roc_auc_score(y, r_blend):.6f} (Delta: {roc_auc_score(y, r_blend) - base_auc:+.6f})')

# Zero-Fraud Boundary Zones Audit & Search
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
r_blend_z = np.where(z14, r_blend * 1e-4, r_blend)
l7_rk = rankdata(gbdt_oofs['L7_GLM_Offset_Plus_Shallow_l4']) / n_tr
l7_z = np.where(z14, l7_rk * 1e-4, l7_rk)
print(f'L7_GLM_Offset_Plus_Shallow_l4 + Zones 1-4: {roc_auc_score(y, l7_rk):.6f} -> {roc_auc_score(y, l7_z):.6f} ({roc_auc_score(y, l7_z) - roc_auc_score(y, l7_rk):+.6f})')
print(f'Local Fast Blend + Zones 1-4             : {roc_auc_score(y, r_blend):.6f} -> {roc_auc_score(y, r_blend_z):.6f} ({roc_auc_score(y, r_blend_z) - roc_auc_score(y, r_blend):+.6f})')

# Check Original Dataset T=0.7 Bayes Lookup
orig_feats = []
pi_tr = y.mean()
for c in bool_cols + cat_cols + ['cvv_retry_count', 'prior_disputes', 'txn_count_last_24h', 'customer_age']:
    tr_v = train[c].cast(pl.Utf8).to_list()
    or_v = orig[c].cast(pl.Utf8).to_list()
    vals = sorted(set(tr_v) | set(or_v))
    vmap = {v: i for i, v in enumerate(vals)}
    or_c = np.fromiter((vmap[v] for v in or_v), dtype=np.int32, count=n_or)
    tr_c = np.fromiter((vmap[v] for v in tr_v), dtype=np.int32, count=n_tr)
    n1 = np.bincount(or_c[yo == 1], minlength=len(vals)) + 0.5
    n0 = np.bincount(or_c[yo == 0], minlength=len(vals)) + 0.5
    q1 = (n1 / n1.sum()) ** (1.0 / 0.7); q1 /= q1.sum()
    q0 = (n0 / n0.sum()) ** (1.0 / 0.7); q0 /= q0.sum()
    post = (pi_tr * q1) / (pi_tr * q1 + (1.0 - pi_tr) * q0)
    orig_feats.append(to_logit(post[tr_c]))
ORIG_LOOKUP = np.column_stack(orig_feats)
oof_g_orig = np.zeros(n_tr, dtype=np.float64)
for f in range(5):
    tr_i, va_i = np.where(fold_5 != f)[0], np.where(fold_5 == f)[0]
    Xa = np.column_stack([glm_oofs['G7_Plus_CrossField_PooledCents'][tr_i], ORIG_LOOKUP[tr_i]])
    Xb = np.column_stack([glm_oofs['G7_Plus_CrossField_PooledCents'][va_i], ORIG_LOOKUP[va_i]])
    oof_g_orig[va_i] = LogisticRegression(C=0.2, solver='newton-cholesky').fit(Xa, y[tr_i]).decision_function(Xb)
print(f'GLM7 + Orig T=0.7 Lookup OOF AUC         : {roc_auc_score(y, oof_g_orig):.6f} (Delta vs GLM7: {roc_auc_score(y, oof_g_orig) - roc_auc_score(y, glm_oofs["G7_Plus_CrossField_PooledCents"]):+.6f})')

# Public vs Private LB Probing Simulation
print('\n=== PUBLIC VS PRIVATE LB PROBING SIMULATION (20% PUBLIC = 59,997 ROWS) ===')
rng = np.random.default_rng(2026)
idx_sim = rng.choice(n_tr, size=n_te, replace=False)
pub_i, prv_i = idx_sim[:int(0.2 * n_te)], idx_sim[int(0.2 * n_te):]
y_pub, y_prv = y[pub_i], y[prv_i]
s_base = logit(np.clip(rankdata(r_blend_z[idx_sim]) / len(idx_sim), 1e-6, 1 - 1e-6))
s_pub0, s_prv0 = s_base[:len(pub_i)], s_base[len(pub_i):]
pub0_auc, prv0_auc = roc_auc_score(y_pub, s_pub0), roc_auc_score(y_prv, s_prv0)
print(f'  Simulated Test: Public n={len(pub_i)} (frauds={y_pub.sum()}), Private n={len(prv_i)} (frauds={y_prv.sum()})')
print(f'  Honest Model  -> Public AUC: {pub0_auc:.5f} | Private AUC: {prv0_auc:.5f}')

missed_pos_pub = np.where((y_pub == 1) & (rankdata(s_pub0) / len(s_pub0) < 0.90))[0]
for m_flips in [5, 15, 25, 40]:
    s_flip = s_pub0.copy()
    s_flip[missed_pos_pub[:m_flips]] = s_pub0.max() + 5.0
    print(f'  Probing/Flipping {m_flips:2d} missed public frauds -> Public AUC: {roc_auc_score(y_pub, s_flip):.5f} ({roc_auc_score(y_pub, s_flip) - pub0_auc:+.5f}) | Private Delta: +0.00000')

print(f'Total elapsed: {time.time()-t0:.1f}s')
