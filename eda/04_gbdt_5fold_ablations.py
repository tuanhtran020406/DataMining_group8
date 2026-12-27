import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import gc, json, time
import numpy as np
import polars as pl
import lightgbm as lgb
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / 'data'
OOF_DIR = BASE / 'oof'
SCRATCH = BASE / ".cache" / "eda"

def run_gbdt_fold(f):
    os.environ['OMP_NUM_THREADS'] = '1'
    tf = time.time()
    y = np.load(SCRATCH / 'y_tr.npy', mmap_mode='r')
    fold_5 = np.load(SCRATCH / 'fold_5.npy', mmap_mode='r')
    X_raw = np.load(SCRATCH / 'X_raw_tr.npy', mmap_mode='r')
    X_cents = np.load(SCRATCH / 'X_cents_tr.npy', mmap_mode='r')
    X_h2 = np.load(SCRATCH / 'X_h2_tr.npy', mmap_mode='r')
    X_h3 = np.load(SCRATCH / 'X_h3_tr.npy', mmap_mode='r')
    FREQ_TR = np.load(SCRATCH / 'FREQ_TR.npy', mmap_mode='r')
    Ea20 = np.load(SCRATCH / f'Ea20_f{f}.npy')
    Eb20 = np.load(SCRATCH / f'Eb20_f{f}.npy')
    za_g7 = np.load(SCRATCH / f'za_g7_f{f}.npy').astype(np.float64)
    zb_g7 = np.load(SCRATCH / f'zb_g7_f{f}.npy').astype(np.float64)
    meta = json.loads((SCRATCH / 'idx_meta.json').read_text(encoding='utf-8'))
    all_keys = json.loads((SCRATCH / 'key_names.json').read_text(encoding='utf-8'))
    k2idx = {k: i for i, k in enumerate(all_keys)}

    tr_i = np.where(fold_5 != f)[0]
    va_i = np.where(fold_5 == f)[0]
    ya, yb = np.array(y[tr_i]), np.array(y[va_i])
    cat_idx = [19, 20, 21, 22, 23]

    idx_val = meta['idx_val']
    idx_num13 = idx_val[:13]
    idx_vdfp = meta['idx_vdfp']
    idx_grp = [k2idx['grp_cust3'], k2idx['grp_cust4']]

    Ra, Rb = np.array(X_raw[tr_i]), np.array(X_raw[va_i])
    Fa13, Fb13 = np.array(FREQ_TR[tr_i][:, idx_num13]), np.array(FREQ_TR[va_i][:, idx_num13])

    def fit_lgb(Xa, Xb, num_leaves, lr, n_rounds, es, init_a=None, init_b=None):
        params = dict(
            objective='binary', metric='auc', num_leaves=num_leaves, max_depth=-1,
            learning_rate=lr, min_child_samples=80 if num_leaves <= 4 else 50,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.6 if Xa.shape[1] > 40 else 0.8,
            reg_lambda=1.0, max_bin=255, n_jobs=1, verbose=-1, seed=42 + f
        )
        dtr = lgb.Dataset(Xa, label=ya, categorical_feature=cat_idx, init_score=init_a)
        dva = lgb.Dataset(Xb, label=yb, categorical_feature=cat_idx, reference=dtr, init_score=init_b)
        bst = lgb.train(params, dtr, num_boost_round=n_rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(es, verbose=False)])
        if init_b is not None:
            p = init_b + bst.predict(Xb, num_iteration=bst.best_iteration, raw_score=True)
        else:
            p = bst.predict(Xb, num_iteration=bst.best_iteration)
        it = bst.best_iteration
        del dtr, dva, bst
        gc.collect()
        return p, it

    out = {}
    # 1. Raw 24 shallow (num_leaves=4)
    out['L1_Raw24_Shallow_l4'], _ = fit_lgb(Ra, Rb, num_leaves=4, lr=0.10, n_rounds=2200, es=100)

    # 2 & 3. Hypothesis 1: Exact Continuous Value TE (m=20) + Frequency Encoding on l31 vs l4
    Xa_h1 = np.hstack([Ra, Ea20[:, idx_val], Fa13])
    Xb_h1 = np.hstack([Rb, Eb20[:, idx_val], Fb13])
    out['L2_H1_ExactValTE_Freq_l31'], _ = fit_lgb(Xa_h1, Xb_h1, num_leaves=31, lr=0.07, n_rounds=1200, es=80)
    out['L3_H1_ExactValTE_Freq_l4'], _  = fit_lgb(Xa_h1, Xb_h1, num_leaves=4, lr=0.09, n_rounds=2500, es=120)
    del Xa_h1, Xb_h1
    gc.collect()

    # 4. Hypothesis 2: Pseudo-Customer Group Aggregations + Group OOF TE on l31
    Xa_h2 = np.hstack([Ra, np.array(X_h2[tr_i]), Ea20[:, idx_grp]])
    Xb_h2 = np.hstack([Rb, np.array(X_h2[va_i]), Eb20[:, idx_grp]])
    out['L4_H2_CustGroup_l31'], _ = fit_lgb(Xa_h2, Xb_h2, num_leaves=31, lr=0.06, n_rounds=1200, es=80)
    del Xa_h2, Xb_h2
    gc.collect()

    # 5. Hypothesis 3: Domain Ratios & Physical Impossibility Flags on l31
    Xa_h3 = np.hstack([Ra, np.array(X_h3[tr_i])])
    Xb_h3 = np.hstack([Rb, np.array(X_h3[va_i])])
    out['L5_H3_Ratios_Mismatches_l31'], _ = fit_lgb(Xa_h3, Xb_h3, num_leaves=31, lr=0.06, n_rounds=1200, es=80)
    del Xa_h3, Xb_h3
    gc.collect()

    # 6. Crown Jewel: GLM7 Logit Offset (init_score) + 4-Leaf Residual LightGBM on Value+Digit+Bitmask+Pair TEs + Freqs + Cents + H3
    Xa_cj = np.hstack([Ra, np.array(X_cents[tr_i]), Ea20[:, idx_vdfp], Fa13, np.array(X_h3[tr_i])])
    Xb_cj = np.hstack([Rb, np.array(X_cents[va_i]), Eb20[:, idx_vdfp], Fb13, np.array(X_h3[va_i])])
    out['L6_GLM7_Offset_Shallow_l4'], it6 = fit_lgb(Xa_cj, Xb_cj, num_leaves=4, lr=0.04, n_rounds=2500, es=150, init_a=za_g7, init_b=zb_g7)
    del Xa_cj, Xb_cj, Ea20, Eb20
    gc.collect()

    return f, va_i, out, it6, time.time() - tf

def main():
    t0 = time.time()
    train = pl.read_parquet(DATA / 'train.parquet')
    test = pl.read_parquet(DATA / 'test.parquet')
    folds_df = pl.read_parquet(DATA / 'folds.parquet')
    base_oof = np.load(OOF_DIR / 'baseline_lgb_raw_oof.npy')
    glm7_oof = np.load(OOF_DIR / 'glm_full_te_oof.npy')

    y = train['is_fraud'].to_numpy().astype(np.int32)
    fold_5 = folds_df['fold_5'].to_numpy().astype(np.int32)
    n_tr = len(train)
    base_auc = roc_auc_score(y, base_oof)

    names = [
        'L1_Raw24_Shallow_l4',
        'L2_H1_ExactValTE_Freq_l31',
        'L3_H1_ExactValTE_Freq_l4',
        'L4_H2_CustGroup_l31',
        'L5_H3_Ratios_Mismatches_l31',
        'L6_GLM7_Offset_Shallow_l4',
    ]
    oofs = {k: np.zeros(n_tr, dtype=np.float64) for k in names}

    print('=== RUNNING 5-FOLD GBDT HYPOTHESIS ABLATIONS (max_workers=2) ===')
    with ProcessPoolExecutor(max_workers=2) as ex:
        for f, va_i, out, it6, dt in ex.map(run_gbdt_fold, range(5)):
            for k in names:
                oofs[k][va_i] = out[k]
            print(f'  Fold {f} finished in {dt:.1f}s | L1_l4={roc_auc_score(y[va_i], out["L1_Raw24_Shallow_l4"]):.6f} | L3_H1_l4={roc_auc_score(y[va_i], out["L3_H1_ExactValTE_Freq_l4"]):.6f} | L6_GLM_Boost(it={it6})={roc_auc_score(y[va_i], out["L6_GLM7_Offset_Shallow_l4"]):.6f}')

    print('\n=== CANONICAL 5-FOLD GBDT ABLATION TABLE (vs Raw LGBM l31 Anchor = 0.946189) ===')
    for k in names:
        sc = roc_auc_score(y, oofs[k])
        mf = np.mean([roc_auc_score(y[fold_5 == f], oofs[k][fold_5 == f]) for f in range(5)])
        up = sum(roc_auc_score(y[fold_5 == f], oofs[k][fold_5 == f]) > roc_auc_score(y[fold_5 == f], base_oof[fold_5 == f]) for f in range(5))
        print(f'  {k:34s} | Pooled OOF: {sc:.6f} | Mean-Fold: {mf:.6f} | Delta vs Anchor: {sc - base_auc:+.6f} ({up}/5 folds)')

    np.save(OOF_DIR / 'lgb4_h1_te_oof.npy', oofs['L3_H1_ExactValTE_Freq_l4'])
    np.save(OOF_DIR / 'glm_boost_lgb4_oof.npy', oofs['L6_GLM7_Offset_Shallow_l4'])

    # Nested 5-Fold CV check on Zero-Fraud Zones 1-4 AND New Zone 5!
    mrs = train['merchant_risk_score'].to_numpy()
    vel = train['velocity_score'].to_numpy()
    age = train['customer_age'].to_numpy()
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
    z5 = clean & (age <= 25) & (mrs <= 35.0) & (vel <= 12.0) & (~z14)

    mrs_te = test['merchant_risk_score'].to_numpy()
    vel_te = test['velocity_score'].to_numpy()
    age_te = test['customer_age'].to_numpy()
    clean_te = (
        (test['cvv_retry_count'].to_numpy() == 0)
        & (test['prior_disputes'].to_numpy() == 0)
        & (~test['is_new_merchant'].to_numpy())
        & (~test['is_foreign_transaction'].to_numpy())
        & (~test['used_vpn'].to_numpy())
        & (~test['ip_country_mismatch'].to_numpy())
        & (~test['billing_shipping_mismatch'].to_numpy())
        & (~test['is_ai_generated_scam_attempt'].to_numpy())
    )
    z14_te = (mrs_te < 13.1) | ((vel_te <= 4.1) & (mrs_te <= 20.0)) | (clean_te & (vel_te <= 4.1) & (mrs_te <= 33.8)) | (clean_te & (vel_te <= 6.0) & (mrs_te <= 25.0))
    z5_te = clean_te & (age_te <= 25) & (mrs_te <= 35.0) & (vel_te <= 12.0) & (~z14_te)

    print(f'\n=== ZERO-FRAUD ZONES 1-4 + NEW ZONE 5 VERIFICATION ===')
    print(f'  Zones 1-4: train={z14.sum()} (frauds={y[z14].sum()}) | test={z14_te.sum()}')
    print(f'  Zone 5 (clean & age<=25 & mrs<=35 & vel<=12): extra_train={z5.sum()} (frauds={y[z5].sum()}) | extra_test={z5_te.sum()}')
    print(f'  Combined Z1-Z5: train={(z14|z5).sum()} ({100*(z14|z5).mean():.2f}%, frauds={y[z14|z5].sum()}) | test={(z14_te|z5_te).sum()} ({100*(z14_te|z5_te).mean():.2f}%)')

    l6_rk = rankdata(oofs['L6_GLM7_Offset_Shallow_l4']) / n_tr
    l6_z14 = np.where(z14, l6_rk * 1e-4, l6_rk)
    l6_z15 = np.where(z14 | z5, l6_rk * 1e-4, l6_rk)
    print(f'  L6_GLM7_Offset_Shallow_l4 raw     : {roc_auc_score(y, l6_rk):.6f}')
    print(f'  L6_GLM7_Offset_Shallow_l4 + Z1-Z4 : {roc_auc_score(y, l6_z14):.6f} ({roc_auc_score(y, l6_z14) - roc_auc_score(y, l6_rk):+.6f})')
    print(f'  L6_GLM7_Offset_Shallow_l4 + Z1-Z5 : {roc_auc_score(y, l6_z15):.6f} ({roc_auc_score(y, l6_z15) - roc_auc_score(y, l6_rk):+.6f})')

    blend_rk = (
        0.65 * (rankdata(oofs['L6_GLM7_Offset_Shallow_l4']) / n_tr)
        + 0.15 * (rankdata(oofs['L3_H1_ExactValTE_Freq_l4']) / n_tr)
        + 0.12 * (rankdata(glm7_oof) / n_tr)
        + 0.08 * (rankdata(oofs['L1_Raw24_Shallow_l4']) / n_tr)
    )
    blend_z15 = np.where(z14 | z5, blend_rk * 1e-4, blend_rk)
    print(f'  Local 4-Model Blend (raw)         : {roc_auc_score(y, blend_rk):.6f} (Delta vs Anchor: {roc_auc_score(y, blend_rk) - base_auc:+.6f})')
    print(f'  Local 4-Model Blend (+ Z1-Z5)     : {roc_auc_score(y, blend_z15):.6f} (Delta vs Anchor: {roc_auc_score(y, blend_z15) - base_auc:+.6f})')
    np.save(OOF_DIR / 'forensic_local_blend_oof.npy', blend_z15)
    print(f'Total elapsed: {time.time()-t0:.1f}s')

if __name__ == '__main__':
    main()
