import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import gc, json, time
import numpy as np
import polars as pl
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / 'data'
OOF_DIR = BASE / 'oof'
SCRATCH = BASE / ".cache" / "eda"

def centered_logit(p, l0):
    p32 = np.clip(p, 1e-6, 1.0 - 1e-6)
    return (np.log(p32 / (1.0 - p32)) - l0).astype(np.float32)

def run_glm_fold(f):
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    tf = time.time()
    y = np.load(SCRATCH / 'y_tr.npy', mmap_mode='r')
    fold_5 = np.load(SCRATCH / 'fold_5.npy', mmap_mode='r')
    K_TR = np.load(SCRATCH / 'K_TR.npy', mmap_mode='r')
    NCAT_ARR = np.load(SCRATCH / 'NCAT_ARR.npy')
    LOG_FREQ_F32 = np.load(SCRATCH / 'LOG_FREQ_F32.npy', mmap_mode='r')
    BASE_F32 = np.load(SCRATCH / 'BASE_F32.npy', mmap_mode='r')
    X_H2_F32 = np.load(SCRATCH / 'X_H2_F32.npy', mmap_mode='r')
    X_H3_F32 = np.load(SCRATCH / 'X_H3_F32.npy', mmap_mode='r')
    cents_4 = np.load(SCRATCH / 'cents_4.npy', mmap_mode='r')
    meta = json.loads((SCRATCH / 'idx_meta.json').read_text(encoding='utf-8'))

    tr_i = np.where(fold_5 != f)[0]
    va_i = np.where(fold_5 == f)[0]
    ya = np.array(y[tr_i])
    ya64 = ya.astype(np.float64)
    prior = float(ya64.mean())
    l0 = float(np.log(prior / (1.0 - prior)))

    # Load already-cached Ea20 / Eb20!
    Ea20 = np.load(SCRATCH / f'Ea20_f{f}.npy')
    Eb20 = np.load(SCRATCH / f'Eb20_f{f}.npy')

    # Encode only the 24 val_keys for m=5 and m=10
    idx_val = meta['idx_val']
    idx_vdf = meta['idx_vdf']
    idx_vdfp = meta['idx_vdfp']
    idx_vdfpg = meta['idx_vdfpg']

    K_a = np.array(K_TR[tr_i][:, idx_val])
    K_b = np.array(K_TR[va_i][:, idx_val])
    skf_in = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(tr_i)), ya))

    def enc_val(smooth):
        Ea = np.empty((len(tr_i), len(idx_val)), dtype=np.float32)
        Eb = np.empty((len(va_i), len(idx_val)), dtype=np.float32)
        for j, c_idx in enumerate(idx_val):
            ncat = int(NCAT_ARR[c_idx])
            ca, cb = K_a[:, j], K_b[:, j]
            s_full = np.bincount(ca, weights=ya64, minlength=ncat)
            n_full = np.bincount(ca, minlength=ncat)
            Eb[:, j] = ((s_full[cb] + prior * smooth) / (n_full[cb] + smooth)).astype(np.float32)
            for _, held in skf_in:
                ch = ca[held]
                s_h = np.bincount(ch, weights=ya64[held], minlength=ncat)
                n_h = np.bincount(ch, minlength=ncat)
                Ea[held, j] = (((s_full[ch] - s_h[ch]) + prior * smooth) / ((n_full[ch] - n_h[ch]) + smooth)).astype(np.float32)
        return centered_logit(Ea, l0), centered_logit(Eb, l0)

    La5, Lb5 = enc_val(5.0)
    La10, Lb10 = enc_val(10.0)
    del K_a, K_b

    # Pooled cents across 4 float columns
    c4a, c4b = np.array(cents_4[tr_i]), np.array(cents_4[va_i])
    s_cols = [np.bincount(c4a[:, j], weights=ya64, minlength=100) for j in range(4)]
    n_cols = [np.bincount(c4a[:, j], minlength=100) for j in range(4)]
    pool_full = (sum(s_cols) + prior * 50.0) / (sum(n_cols) + 50.0)
    pb_pool = centered_logit(np.column_stack([((s_cols[j] + 1500.0 * pool_full) / (n_cols[j] + 1500.0))[c4b[:, j]] for j in range(4)]).astype(np.float32), l0)
    pa_raw = np.empty((len(tr_i), 4), dtype=np.float32)
    for _, held in skf_in:
        sh = [np.bincount(c4a[held, j], weights=ya64[held], minlength=100) for j in range(4)]
        nh = [np.bincount(c4a[held, j], minlength=100) for j in range(4)]
        s_in = [s_cols[j] - sh[j] for j in range(4)]
        n_in = [n_cols[j] - nh[j] for j in range(4)]
        pool_in = (sum(s_in) + prior * 50.0) / (sum(n_in) + 50.0)
        for j in range(4):
            pa_raw[held, j] = ((s_in[j] + 1500.0 * pool_in) / (n_in[j] + 1500.0))[c4a[held, j]].astype(np.float32)
    pa_pool = centered_logit(pa_raw, l0)
    del c4a, c4b, pa_raw

    La20 = centered_logit(Ea20, l0)
    Lb20 = centered_logit(Eb20, l0)
    del Ea20, Eb20
    Ba, Bb = np.array(BASE_F32[tr_i]), np.array(BASE_F32[va_i])
    Fa, Fb = np.array(LOG_FREQ_F32[tr_i]), np.array(LOG_FREQ_F32[va_i])

    def fit_lr(parts_a, parts_b, return_train=False):
        Xa = np.hstack(parts_a).astype(np.float64)
        Xb = np.hstack(parts_b).astype(np.float64)
        m = LogisticRegression(C=0.1, solver='newton-cholesky', tol=1e-5, max_iter=30).fit(Xa, ya)
        zb = m.decision_function(Xb)
        za = m.decision_function(Xa) if return_train else None
        del Xa, Xb, m
        gc.collect()
        return za, zb

    res = {}
    _, res['G1_ExactVal_TE_m5']  = fit_lr([La5, Ba], [Lb5, Bb])
    _, res['G2_ExactVal_TE_m10'] = fit_lr([La10, Ba], [Lb10, Bb])
    del La5, Lb5, La10, Lb10
    _, res['G3_ExactVal_TE_m20'] = fit_lr([La20[:, idx_val], Ba], [Lb20[:, idx_val], Bb])
    _, res['G4_Plus_Digits_Bitmask64_m20'] = fit_lr([La20[:, idx_vdf], Ba], [Lb20[:, idx_vdf], Bb])
    _, res['G5_Plus_LogFreqCounts'] = fit_lr([La20[:, idx_vdf], Fa[:, idx_vdf], Ba], [Lb20[:, idx_vdf], Fb[:, idx_vdf], Bb])
    _, res['G6_Plus_11_NonAdditive_Pairs'] = fit_lr([La20[:, idx_vdfp], Fa[:, idx_vdfp], Ba], [Lb20[:, idx_vdfp], Fb[:, idx_vdfp], Bb])
    za_g7, zb_g7 = fit_lr([La20[:, idx_vdfp], Fa[:, idx_vdfp], pa_pool, Ba], [Lb20[:, idx_vdfp], Fb[:, idx_vdfp], pb_pool, Bb], return_train=True)
    res['G7_Plus_CrossField_PooledCents'] = zb_g7
    np.save(SCRATCH / f'za_g7_f{f}.npy', za_g7.astype(np.float32))
    np.save(SCRATCH / f'zb_g7_f{f}.npy', zb_g7.astype(np.float32))
    _, res['G8_Plus_H2_PseudoCust_Groups'] = fit_lr([La20[:, idx_vdfpg], Fa[:, idx_vdfpg], pa_pool, np.array(X_H2_F32[tr_i]), Ba], [Lb20[:, idx_vdfpg], Fb[:, idx_vdfpg], pb_pool, np.array(X_H2_F32[va_i]), Bb])
    _, res['G9_Plus_H3_Ratios_Mismatches'] = fit_lr([La20[:, idx_vdfp], Fa[:, idx_vdfp], pa_pool, np.array(X_H3_F32[tr_i]), Ba], [Lb20[:, idx_vdfp], Fb[:, idx_vdfp], pb_pool, np.array(X_H3_F32[va_i]), Bb])

    return f, va_i, res, time.time() - tf

def main():
    t0 = time.time()
    train = pl.read_parquet(DATA / 'train.parquet')
    orig = pl.read_csv(DATA / 'original' / 'credit_card_fraud_2026.csv')
    folds_df = pl.read_parquet(DATA / 'folds.parquet')
    base_lgb_oof = np.load(OOF_DIR / 'baseline_lgb_raw_oof.npy')

    y = train['is_fraud'].to_numpy().astype(np.int32)
    yo = orig['is_fraud'].to_numpy().astype(np.int32)
    fold_5 = folds_df['fold_5'].to_numpy().astype(np.int32)
    n_tr, n_or, n_te = len(train), len(orig), 299984
    base_auc = roc_auc_score(y, base_lgb_oof)

    glm_names = [
        'G1_ExactVal_TE_m5', 'G2_ExactVal_TE_m10', 'G3_ExactVal_TE_m20',
        'G4_Plus_Digits_Bitmask64_m20', 'G5_Plus_LogFreqCounts',
        'G6_Plus_11_NonAdditive_Pairs', 'G7_Plus_CrossField_PooledCents',
        'G8_Plus_H2_PseudoCust_Groups', 'G9_Plus_H3_Ratios_Mismatches'
    ]
    glm_oofs = {k: np.zeros(n_tr, dtype=np.float64) for k in glm_names}

    print('=== RUNNING 5-FOLD EXACT NEWTON-CHOLESKY GLM ABLATIONS (max_workers=2) ===')
    with ProcessPoolExecutor(max_workers=2) as ex:
        for f, va_i, res, dt in ex.map(run_glm_fold, range(5)):
            for k in glm_names:
                glm_oofs[k][va_i] = res[k]
            print(f'  Fold {f} finished in {dt:.1f}s | G3_m20={roc_auc_score(y[va_i], res["G3_ExactVal_TE_m20"]):.6f} | G7_Full={roc_auc_score(y[va_i], res["G7_Plus_CrossField_PooledCents"]):.6f}')

    print('\n=== CANONICAL 5-FOLD GLM ABLATION RESULTS (Anchor Raw LGBM l31 = 0.946189) ===')
    for name in glm_names:
        sc = roc_auc_score(y, glm_oofs[name])
        mf = np.mean([roc_auc_score(y[fold_5 == f], glm_oofs[name][fold_5 == f]) for f in range(5)])
        up = sum(roc_auc_score(y[fold_5 == f], glm_oofs[name][fold_5 == f]) > roc_auc_score(y[fold_5 == f], base_lgb_oof[fold_5 == f]) for f in range(5))
        print(f'  {name:36s} | Pooled OOF: {sc:.6f} | Mean-Fold: {mf:.6f} | Delta vs LGBM_Raw: {sc - base_auc:+.6f} ({up}/5 folds)')

    np.save(OOF_DIR / 'glm_full_te_oof.npy', glm_oofs['G7_Plus_CrossField_PooledCents'])

    # Original T=0.7 Bayes Lookup check
    bool_cols = ['is_foreign_transaction', 'is_new_merchant', 'used_vpn', 'ip_country_mismatch', 'billing_shipping_mismatch', 'is_ai_generated_scam_attempt']
    cat_cols = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']
    orig_feats = []
    pi_tr = y.mean()
    l0_tr = np.log(pi_tr / (1.0 - pi_tr))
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
        orig_feats.append(centered_logit(post[tr_c], l0_tr))
    ORIG_LOOKUP = np.column_stack(orig_feats).astype(np.float64)
    oof_g_orig = np.zeros(n_tr, dtype=np.float64)
    g7_col = glm_oofs['G7_Plus_CrossField_PooledCents'][:, None]
    for f in range(5):
        tr_i, va_i = np.where(fold_5 != f)[0], np.where(fold_5 == f)[0]
        Xa = np.hstack([g7_col[tr_i], ORIG_LOOKUP[tr_i]])
        Xb = np.hstack([g7_col[va_i], ORIG_LOOKUP[va_i]])
        oof_g_orig[va_i] = LogisticRegression(C=0.1, solver='newton-cholesky').fit(Xa, y[tr_i]).decision_function(Xb)
    print(f'  G7 + Orig T=0.7 Bayes Lookup         | Pooled OOF: {roc_auc_score(y, oof_g_orig):.6f} | Delta vs G7: {roc_auc_score(y, oof_g_orig) - roc_auc_score(y, glm_oofs["G7_Plus_CrossField_PooledCents"]):+.6f}')

    # Zero-Fraud Boundary Zones Audit & Search
    print('\n=== ZERO-FRAUD BOUNDARY ZONES AUDIT & NEW ZONE SEARCH ===')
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
    age_arr = train['customer_age'].to_numpy()
    for age_cut in [21, 23, 25]:
        for m_cut in [28.0, 32.0, 35.0]:
            for v_cut in [8.0, 10.0, 12.0]:
                cand = clean & (age_arr <= age_cut) & (mrs <= m_cut) & (vel <= v_cut) & (~z14)
                if cand.sum() >= 300 and y[cand].sum() == 0:
                    print(f'  NEW AGE ZERO-FRAUD ZONE: clean & age<={age_cut} & mrs<={m_cut} & vel<={v_cut} -> extra_train={cand.sum()}, frauds=0')

    for bname, boof in [('Baseline Raw LGBM l31', base_lgb_oof), ('Encoded GLM G7', glm_oofs['G7_Plus_CrossField_PooledCents'])]:
        rk = rankdata(boof) / n_tr
        rk_z = np.where(z14, rk * 1e-4, rk)
        print(f'  {bname:25s} + Zones 1-4: {roc_auc_score(y, rk):.6f} -> {roc_auc_score(y, rk_z):.6f} ({roc_auc_score(y, rk_z) - roc_auc_score(y, rk):+.6f})')

    # Public vs Private LB Probing Simulation
    print('\n=== PUBLIC VS PRIVATE LB PROBING SIMULATION (20% PUBLIC = 59,997 ROWS) ===')
    rng = np.random.default_rng(2026)
    idx_sim = rng.choice(n_tr, size=n_te, replace=False)
    pub_i, prv_i = idx_sim[:int(0.2 * n_te)], idx_sim[int(0.2 * n_te):]
    y_pub, y_prv = y[pub_i], y[prv_i]
    g7_rk_z = np.where(z14, (rankdata(glm_oofs['G7_Plus_CrossField_PooledCents']) / n_tr) * 1e-4, rankdata(glm_oofs['G7_Plus_CrossField_PooledCents']) / n_tr)
    s_base = logit(np.clip(rankdata(g7_rk_z[idx_sim]) / len(idx_sim), 1e-6, 1 - 1e-6))
    s_pub0, s_prv0 = s_base[:len(pub_i)], s_base[len(pub_i):]
    pub0_auc, prv0_auc = roc_auc_score(y_pub, s_pub0), roc_auc_score(y_prv, s_prv0)
    print(f'  Simulated Test: Public n={len(pub_i)} (frauds={y_pub.sum()}), Private n={len(prv_i)} (frauds={y_prv.sum()})')
    print(f'  Honest Base   -> Public AUC: {pub0_auc:.5f} | Private AUC: {prv0_auc:.5f}')

    missed_pos_pub = np.where((y_pub == 1) & (rankdata(s_pub0) / len(s_pub0) < 0.90))[0]
    for m_flips in [5, 15, 25, 40]:
        s_flip = s_pub0.copy()
        s_flip[missed_pos_pub[:m_flips]] = s_pub0.max() + 5.0
        print(f'  Flipping {m_flips:2d} missed public frauds -> Public AUC: {roc_auc_score(y_pub, s_flip):.5f} ({roc_auc_score(y_pub, s_flip) - pub0_auc:+.5f}) | Private Delta: +0.00000')

    print(f'Total elapsed: {time.time()-t0:.1f}s')

if __name__ == '__main__':
    main()
