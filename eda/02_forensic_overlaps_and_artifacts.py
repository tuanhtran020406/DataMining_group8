import gc
import time
import numpy as np
import polars as pl
from scipy.stats import chi2_contingency, spearmanr
from sklearn.metrics import roc_auc_score
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / 'data'
t0 = time.time()

train = pl.read_parquet(DATA / 'train.parquet')
test = pl.read_parquet(DATA / 'test.parquet')
orig = pl.read_csv(DATA / 'original' / 'credit_card_fraud_2026.csv')

y = train['is_fraud'].to_numpy().astype(np.int32)
yo = orig['is_fraud'].to_numpy().astype(np.int32)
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

print('=== 1. EXACT VALUE OVERLAP ACROSS ALL 13 NUMERICAL COLUMNS ===')
print(f'{"Column":24s} | {"Uniq_Tr":>7s} | {"Uniq_Te":>7s} | {"Uniq_Or":>7s} | {"Te_Val_in_Tr%":>13s} | {"Te_Row_in_Tr%":>13s} | {"Tr_Row_in_Or%":>13s} | {"Tr_Cnt>=20%":>11s}')
for c in num_cols:
    v_tr = train[c].to_numpy()
    v_te = test[c].to_numpy()
    v_or = orig[c].to_numpy()
    u_tr = np.unique(v_tr)
    u_te = np.unique(v_te)
    u_or = np.unique(v_or)
    val_ov = 100.0 * np.isin(u_te, u_tr).mean()
    row_ov = 100.0 * np.isin(v_te, u_tr).mean()
    or_ov = 100.0 * np.isin(v_tr, u_or).mean()
    # share of train rows whose value occurs >= 20 times in train+test
    vc = pl.concat([train.select(c), test.select(c)]).group_by(c).len()
    ge20_vals = vc.filter(pl.col('len') >= 20)[c].to_numpy()
    ge20_pct = 100.0 * np.isin(v_tr, ge20_vals).mean()
    print(f'{c:24s} | {len(u_tr):7d} | {len(u_te):7d} | {len(u_or):7d} | {val_ov:12.2f}% | {row_ov:12.2f}% | {or_ov:12.2f}% | {ge20_pct:10.2f}%')

print('\n=== 2. CSV RAW STRING VS PARQUET FLOAT CHECK (TRAILING ZEROS / PRECISION) ===')
csv_str = pl.read_csv(DATA / 'train.csv', columns=float_cols, schema_overrides={c: pl.Utf8 for c in float_cols}, n_rows=200000)
for c in float_cols:
    n_str = csv_str[c].n_unique()
    n_flt = csv_str[c].cast(pl.Float64).n_unique()
    lens = csv_str[c].str.split('.').list.get(1, null_on_oob=True).fill_null('').str.len_chars().value_counts().sort('len_chars' if False else c)
    print(f'  {c:24s}: uniq_str(200k)={n_str:6d} vs uniq_float(200k)={n_flt:6d} | diff={n_str - n_flt}')
del csv_str
gc.collect()

print('\n=== 3. DECIMAL RESIDUE ARTIFACTS (CENTS & FIRST DECIMAL) ===')
first_dec_rates = {}
for c in float_cols:
    x = train[c].to_numpy()
    xo = orig[c].to_numpy()
    d1 = np.floor(np.round(x * 100) / 10).astype(np.int64) % 10
    d1_o = np.floor(np.round(xo * 100) / 10).astype(np.int64) % 10
    cents = np.rint(x * 100).astype(np.int64) % 100
    # chi-square on d1
    ct = np.zeros((10, 2), dtype=np.int64)
    for d in range(10):
        m = (d1 == d)
        ct[d, 0] = (m & (y == 0)).sum()
        ct[d, 1] = (m & (y == 1)).sum()
    chi2, pval, _, _ = chi2_contingency(ct)
    rates = ct[:, 1] / np.maximum(ct.sum(axis=1), 1)
    first_dec_rates[c] = rates
    # orig chi2
    cto = np.zeros((10, 2), dtype=np.int64)
    for d in range(10):
        m = (d1_o == d)
        cto[d, 0] = (m & (yo == 0)).sum()
        cto[d, 1] = (m & (yo == 1)).sum()
    chi2_o, pval_o, _, _ = chi2_contingency(cto)
    # top/bottom cents with >= 2000 rows
    c_n = np.bincount(cents, minlength=100)
    c_s = np.bincount(cents, weights=y, minlength=100)
    elig = c_n >= 2000
    c_rates = c_s[elig] / c_n[elig]
    print(f'  {c:24s} | d1 min..max={100*rates.min():.3f}%..{100*rates.max():.3f}% (ratio={rates.max()/rates.min():.2f}x, chi2={chi2:6.1f}, p={pval:.2e}) | orig_chi2={chi2_o:5.1f} (p={pval_o:.2f}) | cents(n>=2k) spread={c_rates.max()/c_rates.min():.2f}x')

print('\nCross-column correlation of first-decimal fraud rates (testing single-LLM shared token embedding!):')
fc4 = ['amount_usd', 'hours_since_last_txn', 'distance_from_home_km', 'account_balance_usd']
for i in range(len(fc4)):
    for j in range(i+1, len(fc4)):
        r = np.corrcoef(first_dec_rates[fc4[i]], first_dec_rates[fc4[j]])[0, 1]
        print(f'  corr(d1_rate[{fc4[i]}], d1_rate[{fc4[j]}]) = {r:+.4f}')

print('\n=== 4. HYPOTHESIS 2: PSEUDO-CUSTOMER GROUPING & LEDGER LINKING ===')
for gname, gcols in [
    ('age+card_age+card_type', ['customer_age', 'card_age_months', 'card_type']),
    ('age+card_age+card_type+disputes', ['customer_age', 'card_age_months', 'card_type', 'prior_disputes']),
    ('exact_account_balance', ['account_balance_usd']),
    ('balance+card_type+age', ['account_balance_usd', 'card_type', 'customer_age']),
]:
    grp = train.group_by(gcols).agg([
        pl.len().alias('n'),
        pl.col('is_fraud').sum().alias('pos'),
    ])
    n_groups = grp.height
    multi = grp.filter(pl.col('n') >= 2)
    # Within-group pair correlation (do rows in same group co-occur as fraud above marginal expectation?)
    n_arr = grp['n'].to_numpy().astype(np.float64)
    p_arr = grp['pos'].to_numpy().astype(np.float64)
    same_pos_pairs = np.sum(p_arr * (p_arr - 1))
    total_pairs = np.sum(n_arr * (n_arr - 1))
    cond_prob = same_pos_pairs / max(total_pairs, 1.0)
    null_prob = (y.mean()) ** 2
    print(f'  {gname:32s}: groups={n_groups:7d}, groups(n>=2)={multi.height:6d}, mean_sz={n_tr/n_groups:5.2f}, P(both fraud|same grp)={cond_prob:.6f} vs random={null_prob:.6f} (lift={cond_prob/null_prob:.2f}x)')

# Ledger linking check: round(balance - amount, 2) or round(balance + amount, 2) in account_balance_usd
bal_tr = np.rint(train['account_balance_usd'].to_numpy() * 100).astype(np.int64)
amt_tr = np.rint(train['amount_usd'].to_numpy() * 100).astype(np.int64)
bal_set = np.unique(bal_tr)
minus_hit = np.isin(bal_tr - amt_tr, bal_set).mean()
plus_hit = np.isin(bal_tr + amt_tr, bal_set).mean()
rng = np.random.default_rng(42)
perm_amt = rng.permutation(amt_tr)
minus_null = np.isin(bal_tr - perm_amt, bal_set).mean()
plus_null = np.isin(bal_tr + perm_amt, bal_set).mean()
print(f'  Ledger balance - amount match: observed={100*minus_hit:.3f}% vs shuffled_null={100*minus_null:.3f}% (diff={100*(minus_hit-minus_null):+.3f}%)')
print(f'  Ledger balance + amount match: observed={100*plus_hit:.3f}% vs shuffled_null={100*plus_null:.3f}% (diff={100*(plus_hit-plus_null):+.3f}%)')

# Also check in ORIGINAL dataset!
bal_or = np.rint(orig['account_balance_usd'].to_numpy() * 100).astype(np.int64)
amt_or = np.rint(orig['amount_usd'].to_numpy() * 100).astype(np.int64)
bal_or_set = np.unique(bal_or)
or_minus = np.isin(bal_or - amt_or, bal_or_set).mean()
or_null = np.isin(bal_or - rng.permutation(amt_or), bal_or_set).mean()
print(f'  Original ledger balance - amount: observed={100*or_minus:.3f}% vs shuffled_null={100*or_null:.3f}%')

print('\n=== 5. ZERO-FRAUD BOUNDARY ZONES AUDIT (TRAIN & ORIG & TEST) ===')
def eval_zones(df, y_vec=None, label=''):
    mrs = df['merchant_risk_score'].to_numpy()
    vel = df['velocity_score'].to_numpy()
    clean = (
        (df['cvv_retry_count'].to_numpy() == 0)
        & (df['prior_disputes'].to_numpy() == 0)
        & (~df['is_new_merchant'].to_numpy())
        & (~df['is_foreign_transaction'].to_numpy())
        & (~df['used_vpn'].to_numpy())
        & (~df['ip_country_mismatch'].to_numpy())
        & (~df['billing_shipping_mismatch'].to_numpy())
        & (~df['is_ai_generated_scam_attempt'].to_numpy())
    )
    z1 = mrs < 13.1
    z2 = (vel <= 4.1) & (mrs <= 20.0)
    z3 = clean & (vel <= 4.1) & (mrs <= 33.8)
    z4 = clean & (vel <= 6.0) & (mrs <= 25.0)
    z_all = z1 | z2 | z3 | z4
    if y_vec is not None:
        print(f'  [{label}] Z1={z1.sum()} (pos={y_vec[z1].sum()}), Z2={z2.sum()} (pos={y_vec[z2].sum()}), Z3={z3.sum()} (pos={y_vec[z3].sum()}), Z4={z4.sum()} (pos={y_vec[z4].sum()}) | UNION={z_all.sum()} ({100*z_all.mean():.2f}%), pos={y_vec[z_all].sum()}')
    else:
        print(f'  [{label}] Z1={z1.sum()}, Z2={z2.sum()}, Z3={z3.sum()}, Z4={z4.sum()} | UNION={z_all.sum()} ({100*z_all.mean():.2f}%)')

eval_zones(orig, yo, 'ORIG 20k')
eval_zones(train, y, 'TRAIN 700k')
eval_zones(test, None, 'TEST 300k')
print(f'Elapsed: {time.time()-t0:.1f}s')
