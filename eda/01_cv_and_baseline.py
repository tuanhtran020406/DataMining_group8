import os
os.environ['OMP_NUM_THREADS'] = '1'
import gc
import time
import numpy as np
import polars as pl
import lightgbm as lgb
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / 'data'
OOF_DIR = BASE / 'oof'
SCRATCH = BASE / ".cache" / "eda"
OOF_DIR.mkdir(exist_ok=True, parents=True)
SCRATCH.mkdir(exist_ok=True, parents=True)

def fit_adv_fold(args):
    f, tr_i, va_i, x_path, y_path, cat_indices = args
    os.environ['OMP_NUM_THREADS'] = '1'
    X = np.load(x_path, mmap_mode='r')
    y_adv = np.load(y_path, mmap_mode='r')
    params = dict(
        objective='binary', metric='None', max_depth=5, num_leaves=31,
        learning_rate=0.08, subsample_for_bin=100000, max_bin=255,
        colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
        n_jobs=1, verbose=-1, seed=42 + f
    )
    dtr = lgb.Dataset(np.array(X[tr_i]), label=np.array(y_adv[tr_i]), categorical_feature=cat_indices)
    bst = lgb.train(params, dtr, num_boost_round=200)
    preds = bst.predict(np.array(X[va_i])).astype(np.float32)
    imp = bst.feature_importance(importance_type='gain')
    return f, va_i, preds, imp

def fit_cv_fold(args):
    f, x_path, y_path, f_path, cat_indices, num_leaves, lr, n_rounds, es = args
    os.environ['OMP_NUM_THREADS'] = '1'
    X = np.load(x_path, mmap_mode='r')
    y = np.load(y_path, mmap_mode='r')
    fold_5 = np.load(f_path, mmap_mode='r')
    tr_i = np.where(fold_5 != f)[0]
    va_i = np.where(fold_5 == f)[0]
    params = dict(
        objective='binary', metric='auc', num_leaves=num_leaves, max_depth=-1,
        learning_rate=lr, min_child_samples=50, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=1.0, max_bin=255,
        n_jobs=1, verbose=-1, seed=42 + f
    )
    dtr = lgb.Dataset(np.array(X[tr_i]), label=np.array(y[tr_i]), categorical_feature=cat_indices)
    dva = lgb.Dataset(np.array(X[va_i]), label=np.array(y[va_i]), categorical_feature=cat_indices, reference=dtr)
    bst = lgb.train(params, dtr, num_boost_round=n_rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(es, verbose=False)])
    preds = bst.predict(np.array(X[va_i]), num_iteration=bst.best_iteration)
    imp = bst.feature_importance(importance_type='gain')
    return f, va_i, preds, bst.best_iteration, imp

def main():
    t0 = time.time()
    train = pl.read_parquet(DATA / 'train.parquet')
    test = pl.read_parquet(DATA / 'test.parquet')
    folds_df = pl.read_parquet(DATA / 'folds.parquet')

    y = train['is_fraud'].to_numpy().astype(np.int32)
    fold_5 = folds_df['fold_5'].to_numpy().astype(np.int32)
    n_tr, n_te = len(train), len(test)

    cat_cols = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']
    bool_cols = ['is_foreign_transaction', 'is_new_merchant', 'used_vpn', 'ip_country_mismatch', 'billing_shipping_mismatch', 'is_ai_generated_scam_attempt']
    feat_cols = [c for c in test.columns if c != 'id']
    num_cols = [c for c in feat_cols if c not in cat_cols and c not in bool_cols]
    ordered_cols = num_cols + bool_cols + cat_cols
    cat_indices = list(range(len(num_cols) + len(bool_cols), len(ordered_cols)))

    X_all = np.empty((n_tr + n_te, len(ordered_cols)), dtype=np.float32)
    for j, c in enumerate(num_cols + bool_cols):
        X_all[:n_tr, j] = train[c].to_numpy().astype(np.float32)
        X_all[n_tr:, j] = test[c].to_numpy().astype(np.float32)
    for k, c in enumerate(cat_cols):
        j = len(num_cols) + len(bool_cols) + k
        s_tr = train[c].to_list()
        s_te = test[c].to_list()
        cats = sorted(set(s_tr) | set(s_te))
        cmap = {v: i for i, v in enumerate(cats)}
        X_all[:n_tr, j] = np.fromiter((cmap[v] for v in s_tr), dtype=np.float32, count=n_tr)
        X_all[n_tr:, j] = np.fromiter((cmap[v] for v in s_te), dtype=np.float32, count=n_te)

    del train, test, folds_df
    gc.collect()

    x_all_path = SCRATCH / 'X_all_raw24.npy'
    y_adv_path = SCRATCH / 'y_adv.npy'
    x_tr_path = SCRATCH / 'X_tr_raw24.npy'
    y_tr_path = SCRATCH / 'y_tr.npy'
    f5_path = SCRATCH / 'fold_5.npy'

    y_adv = np.zeros(n_tr + n_te, dtype=np.int32)
    y_adv[n_tr:] = 1
    np.save(x_all_path, X_all)
    np.save(y_adv_path, y_adv)
    np.save(x_tr_path, X_all[:n_tr])
    np.save(y_tr_path, y)
    np.save(f5_path, fold_5)
    del X_all
    gc.collect()
    print(f'[{time.time()-t0:.1f}s] Saved mmap arrays.')

    print('\n=== 1. ADVERSARIAL VALIDATION (3-FOLD LGBM, max_depth=5, n_estimators=200) ===')
    skf_adv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    adv_tasks = [(f, tr_i, va_i, str(x_all_path), str(y_adv_path), cat_indices)
                 for f, (tr_i, va_i) in enumerate(skf_adv.split(np.zeros(len(y_adv)), y_adv))]
    oof_adv = np.zeros(len(y_adv), dtype=np.float32)
    imp_adv = np.zeros(len(ordered_cols), dtype=np.float64)
    with ProcessPoolExecutor(max_workers=3) as ex:
        for f, va_i, preds, imp in ex.map(fit_adv_fold, adv_tasks):
            oof_adv[va_i] = preds
            imp_adv += imp / 3.0
    adv_auc = roc_auc_score(y_adv, oof_adv)
    print(f'[{time.time()-t0:.1f}s] Adversarial Validation 3-Fold ROC AUC: {adv_auc:.6f}')
    for idx in np.argsort(-imp_adv)[:8]:
        print(f'  {ordered_cols[idx]:28s}: gain={imp_adv[idx]:.1f} ({100*imp_adv[idx]/max(imp_adv.sum(),1e-9):.1f}%)')
    del y_adv, oof_adv
    gc.collect()

    print('\n=== 2. CLEAN BASELINE 5-FOLD LIGHTGBM ON RAW 24 FEATURES (num_leaves=31) ===')
    cv_tasks = [(f, str(x_tr_path), str(y_tr_path), str(f5_path), cat_indices, 31, 0.05, 2500, 100) for f in range(5)]
    oof_31 = np.zeros(n_tr, dtype=np.float64)
    imp_31 = np.zeros(len(ordered_cols), dtype=np.float64)
    f_aucs_31 = [0.0] * 5
    with ProcessPoolExecutor(max_workers=3) as ex:
        for f, va_i, preds, best_it, imp in ex.map(fit_cv_fold, cv_tasks):
            oof_31[va_i] = preds
            fa = roc_auc_score(y[va_i], preds)
            f_aucs_31[f] = fa
            imp_31 += imp / 5.0
            print(f'  [raw_lgb_l31] Fold {f}: best_iter={best_it:4d} | AUC={fa:.6f}')
    auc_31 = roc_auc_score(y, oof_31)
    mauc_31 = float(np.mean(f_aucs_31))
    print(f'==> [raw_lgb_l31] ({time.time()-t0:.1f}s) Pooled OOF AUC: {auc_31:.6f} | Mean-Fold AUC: {mauc_31:.6f}')
    np.save(OOF_DIR / 'baseline_lgb_raw_oof.npy', oof_31)
    print("Saved", OOF_DIR / "baseline_lgb_raw_oof.npy")
    print('Top 12 predictive features by gain (raw_lgb_l31):')
    for idx in np.argsort(-imp_31)[:12]:
        print(f'  {ordered_cols[idx]:28s}: {100*imp_31[idx]/imp_31.sum():5.2f}%')

    print('\n=== 3. SHALLOW 5-FOLD LIGHTGBM ON RAW 24 FEATURES (num_leaves=4) ===')
    cv4_tasks = [(f, str(x_tr_path), str(y_tr_path), str(f5_path), cat_indices, 4, 0.06, 5000, 150) for f in range(5)]
    oof_4 = np.zeros(n_tr, dtype=np.float64)
    f_aucs_4 = [0.0] * 5
    with ProcessPoolExecutor(max_workers=3) as ex:
        for f, va_i, preds, best_it, _ in ex.map(fit_cv_fold, cv4_tasks):
            oof_4[va_i] = preds
            fa = roc_auc_score(y[va_i], preds)
            f_aucs_4[f] = fa
            print(f'  [raw_lgb_l4]  Fold {f}: best_iter={best_it:4d} | AUC={fa:.6f}')
    auc_4 = roc_auc_score(y, oof_4)
    mauc_4 = float(np.mean(f_aucs_4))
    print(f'==> [raw_lgb_l4]  ({time.time()-t0:.1f}s) Pooled OOF AUC: {auc_4:.6f} | Mean-Fold AUC: {mauc_4:.6f} | Delta vs l31: {auc_4 - auc_31:+.6f}')
    np.save(OOF_DIR / 'baseline_lgb_l4_raw_oof.npy', oof_4)

if __name__ == '__main__':
    main()
