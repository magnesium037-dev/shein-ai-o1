#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""O1 爆品早知道 · 预测入口（四路集成 + 表头发现）。

接口:
    python3 predict.py --data-dir <数据目录> --out submission.csv

要点:
    - 全特征 LGB / 冷启动专家 LGB / QM-LambdaMART / SciPy 线性
    - 表头发现、批次正则、特征白名单、合并断言、utf-8-sig
    - 决策 Bayes margin，lambda 固定为 0（含 SciPy 回退）
    - 冷启动路由：shop_id 不在训练集
    - LambdaMART 按 (listing_batch, shop_main_cate) 分组；分位数对齐只在 shop_main_cate 内
    - 代价按表头发现 true_tier/decision/cost；否则用默认代价表
"""
import argparse
import csv
import os
import re
import time
from collections import defaultdict

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import eigh
from scipy.optimize import minimize

TIERS = ["S", "A", "B", "C", "D"]
TIER2IDX = {t: i for i, t in enumerate(TIERS)}
TIER2REL = {"S": 4, "A": 3, "B": 2, "C": 1, "D": 0}
GAIN_VEC = np.array([15.0, 7.0, 3.0, 1.0, 0.0], dtype=np.float64)
DEFAULT_COST = {
    ("S", "驳回"): 12.0, ("A", "驳回"): 8.0, ("B", "驳回"): 2.0,
    ("B", "放行"): 2.0, ("C", "放行"): 3.0, ("D", "放行"): 4.0,
    ("S", "放行"): 0.0, ("A", "放行"): 0.0, ("C", "驳回"): 0.0, ("D", "驳回"): 0.0,
}
BATCH_RE = re.compile(r"^B(\d+)$", re.IGNORECASE)

CAT_FEATURES = [
    "shop_main_cate", "fulfillment_mode", "supplier_region",
    "cate_group", "shop_level", "supplier_layer",
]

NUM_FEATURES = [
    "price", "has_price_ref", "is_complete_flag",
    "n_attr_rows_clean", "n_attr_types_clean",
    "is_old_shop_clean", "is_fashion_shop_clean", "is_mid_price_shop_clean",
    "is_full_managed", "is_semi_managed", "is_self_operated",
    "supplier_region_is_cn", "supplier_layer_ord", "shop_level_ord",
    "score_band_num", "score_band_miss", "onsale_band_num", "follow_band_num",
    "follow_minus_onsale", "log_price",
    "price_ratio_main_cate", "price_pct_main_cate", "price_ratio_cate_code",
    "attr_has_text", "attr_char_len", "attr_token_cnt", "attr_avg_token_len",
    "attr_density", "attr_has_english", "attr_has_digit", "attr_empty_placeholder_ratio",
    "attr_svd_0", "attr_svd_1", "attr_svd_2", "attr_svd_3",
    "attr_svd_4", "attr_svd_5", "attr_svd_6", "attr_svd_7",
    "tfidf_p_S", "tfidf_p_A", "tfidf_p_B", "tfidf_p_C", "tfidf_p_D", "tfidf_exp_gain",
    "char_tfidf_gain", "char_tfidf_margin",
    "hist_cum_sku", "hist_log_cum_sku", "hist_has_history", "hist_hit_rate_num", "hist_gmv_band_clean",
    "hist_delta_sku_1b", "hist_active_batches", "hist_sku_velocity",
    "demand_index", "supply_count",
    "ct_log_demand", "ct_log_supply", "ct_supply_demand_ratio",
    "ct_demand_pct_in_batch", "ct_supply_pct_in_batch", "ct_supply_log_ratio_1b",
    "ct_dem_diff_1b", "ct_sup_roll2",
    "shop_batch_sku_share", "supplier_batch_sku_share", "cate_batch_sku_share", "shop_batch_log_sku_share",
    "shop_batch_price_ref_rate", "shop_batch_n_cates", "shop_batch_cate_focus",
    "shop_batch_mean_attr_rows", "shop_batch_burst_ratio",
    "cate_batch_cn_rate", "cate_batch_fm_rate", "cate_batch_mean_attr_rows",
    "cate_batch_n_shops", "item_attr_vs_cate_batch",
    "eb_cond_prior_gain", "eb_cond_prior_hit", "eb_cond_prior_d",
    "eb_main_cate_gain_prior", "eb_main_cate_hit_prior",
    "eb_cate_gain_prior", "eb_cate_hit_prior", "eb_cate_d_prior", "eb_cate_prior_cnt",
    "eb_cate_fm_gain", "eb_margin_cate", "eb_cate_recent_gain",
    "eb_shop_gain_cond_m3", "eb_shop_hit_cond_m3", "eb_shop_d_cond_m3", "eb_shop_post_var",
    "eb_shop_is_s", "eb_shop_margin", "eb_shop_recent_gain",
    "eb_supplier_gain_cond_m5", "eb_supplier_hit_cond_m5", "eb_supplier_d_cond_m5",
    "eb_attr_tok_gain_mean", "eb_attr_tok_gain_max", "eb_attr_tok_hit_mean",
    "eb_attr_tok_hit_max", "eb_attr_tok_matched_cnt",
    "eb_shop_prior_cnt", "eb_supplier_prior_cnt", "hist_eb_hit_cond_m3",
    "grp_pct_follow_minus_onsale", "grp_pct_follow_band_num", "grp_pct_onsale_band_num",
    "grp_pct_ct_log_supply", "grp_pct_eb_cond_prior_gain", "grp_pct_eb_shop_gain_cond_m3",
    "grp_pct_hist_eb_hit_cond_m3", "grp_pct_tfidf_exp_gain",
    "grp_pct_n_attr_rows", "grp_pct_price_ratio_cc", "grp_pct_eb_cate_fm_gain",
    "grp_diff_follow_minus_onsale",
    "inter_full_x_cn", "inter_full_x_complete", "inter_full_x_has_price",
]


def parse_batch_num(val):
    if pd.isna(val):
        return np.nan
    m = BATCH_RE.match(str(val).strip())
    return float(int(m.group(1))) if m else np.nan


def _safe_read_table(path: str):
    for enc in ("utf-8-sig", "utf-8"):
        try:
            return pd.read_csv(path, encoding=enc)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, OSError, ValueError):
            continue
        except Exception:
            continue
    return None


def load_cost_vectors(data_dir: str):
    """Discover cost table by header; ignore scrambled filenames."""
    cost = dict(DEFAULT_COST)
    found = None
    for name in sorted(os.listdir(data_dir)):
        path = os.path.join(data_dir, name)
        if not os.path.isfile(path):
            continue
        frame = _safe_read_table(path)
        if frame is None or frame.empty:
            continue
        cols = {c.strip().lower() for c in frame.columns.astype(str)}
        if {"true_tier", "decision", "cost"}.issubset(cols):
            found = frame
            print("[Discover] cost_matrix=%s" % name)
            break
    if found is not None:
        colmap = {c.strip().lower(): c for c in found.columns.astype(str)}
        for _, r in found.iterrows():
            t = str(r[colmap["true_tier"]]).strip()
            d = str(r[colmap["decision"]]).strip()
            if t in TIER2IDX and d in ("放行", "驳回"):
                try:
                    cost[(t, d)] = float(r[colmap["cost"]])
                except (TypeError, ValueError):
                    pass
    else:
        print("[Discover] cost_matrix missing; using DEFAULT_COST")
    c_allow = np.array([cost[(t, "放行")] for t in TIERS], dtype=np.float64)
    c_reject = np.array([cost[(t, "驳回")] for t in TIERS], dtype=np.float64)
    return c_allow, c_reject


def _is_item_feature_table(frame: pd.DataFrame) -> bool:
    return (
        {"item_id", "listing_batch", "shop_id", "cate_code"}.issubset(frame.columns)
        and "cum_sku" not in frame.columns
        and "demand_index" not in frame.columns
    )


def _select_test_table(train: pd.DataFrame, unlabeled_candidates):
    train_ids = set(train["item_id"].astype(str))
    train_batches = set(train["listing_batch"].astype(str))
    scored = []
    print("[Discover] unlabeled item-table candidates:")
    for name, frame in unlabeled_candidates:
        batches = sorted(frame["listing_batch"].astype(str).unique().tolist())
        n_rows = len(frame)
        n_overlap = len(train_ids & set(frame["item_id"].astype(str)))
        dup_items = bool(frame["item_id"].duplicated().any())
        print(
            "  - %s rows=%d batches=%s overlap_train_ids=%d dup_item_id=%s"
            % (name, n_rows, batches, n_overlap, dup_items)
        )
        ok = (
            (not dup_items) and n_overlap == 0 and len(batches) == 1
            and batches[0] not in train_batches and n_rows >= 500
        )
        if not ok:
            continue
        batch = batches[0]
        if batch in ("B06", "B07") and n_rows == 3000:
            preference = 3
        elif batch in ("B06", "B07"):
            preference = 2
        else:
            preference = 1
        scored.append((preference, -abs(n_rows - 3000), name, frame, batch, n_rows))
    if not scored:
        raise RuntimeError("No valid unlabeled test table by header assertions")
    scored.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    _pref, _dist, test_name, test, batch, n_rows = scored[0]
    if batch in ("B06", "B07") and n_rows != 3000:
        raise RuntimeError("Official-looking test batch %s has %d rows (expected 3000)" % (batch, n_rows))
    print("[Discover] selected test=%s batch=%s rows=%d" % (test_name, batch, n_rows))
    return test_name, test


def discover_tables(data_dir: str):
    candidates = []
    for name in sorted(os.listdir(data_dir)):
        path = os.path.join(data_dir, name)
        if not os.path.isfile(path):
            continue
        low = name.lower()
        if low.startswith(("ml_ready_", "assumption_", "submission", "b05_", "rolling_", "sample_submission", "baseline_scores")):
            continue
        if not low.endswith((".csv", ".py", ".txt", ".tsv")):
            continue
        frame = _safe_read_table(path)
        if frame is None or frame.empty:
            continue
        candidates.append((name, frame))

    def pick(predicate):
        for name, frame in candidates:
            if predicate(frame):
                return name, frame
        return None, None

    train_cands = [(n, f) for n, f in candidates if _is_item_feature_table(f) and "tier" in f.columns]
    if not train_cands:
        raise RuntimeError("Could not discover labeled train table by header")
    train_name, train = train_cands[0]
    unlabeled = [(n, f) for n, f in candidates if _is_item_feature_table(f) and "tier" not in f.columns]
    test_name, test = _select_test_table(train, unlabeled)
    hist_name, shop_hist = pick(lambda f: {"shop_id", "batch", "cum_sku", "hit_rate_band", "gmv_band"}.issubset(f.columns))
    trend_name, cat_trend = pick(lambda f: {"cate_code", "batch", "demand_index", "supply_count"}.issubset(f.columns))
    if shop_hist is None or cat_trend is None:
        raise RuntimeError("Could not discover shop_hist / category_trend by header")
    if set(train["item_id"].astype(str)) & set(test["item_id"].astype(str)):
        raise RuntimeError("Train/test item_id overlap detected")
    test_batches = sorted(test["listing_batch"].astype(str).unique().tolist())
    train_batches = set(train["listing_batch"].astype(str))
    if len(test_batches) != 1 or test_batches[0] in train_batches:
        raise RuntimeError("Test batch invalid: %s" % test_batches)
    print(
        "[Discover] train=%s(%d) test=%s(%d,%s) shop_hist=%s category_trend=%s"
        % (train_name, len(train), test_name, len(test), test_batches[0], hist_name, trend_name)
    )
    return train.copy(), test.copy(), shop_hist.copy(), cat_trend.copy()


def parse_score_band(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if not s or s.lower() == "miss":
        return np.nan
    m = re.match(r"^(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)$", s)
    if m:
        return 0.5 * (float(m.group(1)) + float(m.group(2)))
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_log2_band(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    if s.startswith("b") and s[1:].isdigit():
        return float(int(s[1:]))
    return np.nan


def parse_hit_rate_band(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if not s or s == "无历史":
        return np.nan
    m = re.match(r"^(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)%?$", s)
    if m:
        lo, hi = float(m.group(1)), float(m.group(2))
        return min(0.5 * (lo + hi) / 100.0, 1.0)
    return np.nan


def tokenize_attr(val):
    if pd.isna(val):
        return []
    s = str(val).strip()
    return [t.strip() for t in s.split("；") if t.strip()] if s else []


def tokenize_attr_with_bigrams(val):
    toks = tokenize_attr(val)
    if not toks:
        return []
    uniq = sorted(set(toks))
    bigrams = [f"{toks[i]}||{toks[i+1]}" for i in range(min(len(toks) - 1, 10))]
    return uniq + bigrams


def tokenize_attr_char_ngrams(val):
    toks = tokenize_attr(val)
    if not toks:
        return []
    uniq = sorted(set(toks))
    out = list(uniq)
    for t in uniq:
        n = len(t)
        if n >= 2:
            for i in range(n - 1):
                out.append("c2:" + t[i : i + 2])
        if n >= 3:
            for i in range(n - 2):
                out.append("c3:" + t[i : i + 3])
    return out


def build_category_trend_features(ct: pd.DataFrame) -> pd.DataFrame:
    ct = ct.copy()
    ct["batch_num"] = ct["batch"].map(parse_batch_num)
    ct = ct.sort_values(["cate_code", "batch_num"]).reset_index(drop=True)

    ct["ct_log_demand"] = np.log1p(ct["demand_index"].clip(lower=0))
    ct["ct_log_supply"] = np.log1p(ct["supply_count"].clip(lower=0))
    ct["ct_supply_demand_ratio"] = ct["ct_log_demand"] - ct["ct_log_supply"]
    ct["ct_demand_pct_in_batch"] = ct.groupby("batch")["demand_index"].rank(pct=True)
    ct["ct_supply_pct_in_batch"] = ct.groupby("batch")["supply_count"].rank(pct=True)

    grp = ct.groupby("cate_code", sort=False)
    prev_supply = grp["supply_count"].shift(1)
    ct["ct_supply_log_ratio_1b"] = np.log1p(ct["supply_count"].clip(lower=0)) - np.log1p(prev_supply.clip(lower=0))
    ct["ct_dem_diff_1b"] = ct["demand_index"] - grp["demand_index"].shift(1)
    ct["ct_sup_roll2"] = np.log1p(
        grp["supply_count"].transform(lambda s: s.rolling(2, min_periods=1).mean()).clip(lower=0)
    )

    return ct[[
        "cate_code", "batch", "demand_index", "supply_count",
        "ct_log_demand", "ct_log_supply", "ct_supply_demand_ratio",
        "ct_demand_pct_in_batch", "ct_supply_pct_in_batch", "ct_supply_log_ratio_1b",
        "ct_dem_diff_1b", "ct_sup_roll2",
    ]]


def build_tfidf_csr(docs, tok2idx, idf):
    n_vocab = len(tok2idx)
    rows, cols, vals = [], [], []
    for r_idx, toks in enumerate(docs):
        if not toks:
            continue
        tf = defaultdict(int)
        for t in toks:
            if t in tok2idx:
                tf[tok2idx[t]] += 1
        if not tf:
            continue
        tmp, norm_sq = [], 0.0
        for c_idx, cnt in sorted(tf.items()):
            w = (1.0 + np.log(cnt)) * idf[c_idx]
            tmp.append((c_idx, w))
            norm_sq += w * w
        inv_norm = 1.0 / np.sqrt(norm_sq) if norm_sq > 0 else 1.0
        for c_idx, w in tmp:
            rows.append(r_idx)
            cols.append(c_idx)
            vals.append(w * inv_norm)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(docs), n_vocab), dtype=np.float64)


def fit_transform_attr_svd(attr_series: pd.Series, fit_mask: np.ndarray, n_components: int = 8, min_df: int = 10) -> pd.DataFrame:
    all_docs = [tokenize_attr(v) for v in attr_series]
    fit_indices = np.where(fit_mask)[0]

    df_cnt = defaultdict(int)
    for idx in fit_indices:
        for t in sorted(set(all_docs[idx])):
            df_cnt[t] += 1
    vocab = sorted([t for t, c in df_cnt.items() if c >= min_df])
    tok2idx = {t: i for i, t in enumerate(vocab)}
    n_fit = max(len(fit_indices), 1)
    n_vocab = len(vocab)
    if n_vocab <= n_components:
        return pd.DataFrame(np.nan, columns=[f"attr_svd_{j}" for j in range(n_components)], index=attr_series.index)

    idf = np.array([np.log((1.0 + n_fit) / (1.0 + df_cnt[t])) + 1.0 for t in vocab], dtype=np.float64)
    X_fit = build_tfidf_csr([all_docs[i] for i in fit_indices], tok2idx, idf)
    X_all = build_tfidf_csr(all_docs, tok2idx, idf)

    gram = (X_fit.T @ X_fit).toarray()
    _, evecs = eigh(gram, subset_by_index=[n_vocab - n_components, n_vocab - 1])
    vt = evecs[:, ::-1].T
    for j in range(n_components):
        idx_max = np.argmax(np.abs(vt[j]))
        if vt[j, idx_max] < 0:
            vt[j] = -vt[j]

    proj = X_all @ vt.T
    proj[attr_series.isna().values, :] = np.nan
    return pd.DataFrame(proj, columns=[f"attr_svd_{j}" for j in range(n_components)], index=attr_series.index)


def compute_strict_prior_tfidf_oof(df: pd.DataFrame, min_df: int = 8) -> pd.DataFrame:
    """严格按 batch < listing_batch 拟合纯 SciPy 有监督 TF-IDF（词+二元组）5 档概率。"""
    cols = [f"tfidf_p_{t}" for t in TIERS] + ["tfidf_exp_gain"]
    out = pd.DataFrame(np.nan, index=df.index, columns=cols, dtype=np.float64)

    all_docs = [tokenize_attr_with_bigrams(v) for v in df["attr_vals"].values]
    has_text = df["attr_vals"].notna().values
    labeled_mask = df["y_cls"].notna().values
    batches = sorted(df["batch_num"].dropna().unique())

    for b in batches:
        hist_pos = np.where(labeled_mask & has_text & (df["batch_num"].values < b))[0]
        cur_pos = np.where(has_text & (df["batch_num"].values == b))[0]
        if len(hist_pos) < 200 or len(cur_pos) == 0:
            continue

        df_cnt = defaultdict(int)
        for idx in hist_pos:
            for t in sorted(set(all_docs[idx])):
                df_cnt[t] += 1
        vocab = sorted([t for t, c in df_cnt.items() if c >= min_df])
        if len(vocab) < 10:
            continue
        tok2idx = {t: i for i, t in enumerate(vocab)}
        n_hist = float(len(hist_pos))
        idf = np.array([np.log((1.0 + n_hist) / (1.0 + df_cnt[t])) + 1.0 for t in vocab], dtype=np.float64)

        X_tr = build_tfidf_csr([all_docs[i] for i in hist_pos], tok2idx, idf)
        X_cur = build_tfidf_csr([all_docs[i] for i in cur_pos], tok2idx, idf)
        y_tr = df["y_cls"].values[hist_pos].astype(int)

        d = X_tr.shape[1]
        K = 5
        Y_oh = np.eye(K, dtype=np.float64)[y_tr]
        reg = 3.0 / n_hist

        def loss_and_grad(params):
            W = params[: d * K].reshape(d, K)
            bias = params[d * K :]
            Z = X_tr @ W + bias
            Z -= Z.max(axis=1, keepdims=True)
            E = np.exp(Z)
            P = E / E.sum(axis=1, keepdims=True)
            nll = -np.mean(np.sum(Y_oh * np.log(np.clip(P, 1e-12, 1.0)), axis=1))
            reg_term = 0.5 * reg * np.sum(W * W)
            diff = (P - Y_oh) / n_hist
            gW = np.asarray(X_tr.T @ diff) + reg * W
            gb = diff.sum(axis=0)
            return nll + reg_term, np.concatenate([gW.ravel(), gb])

        w0 = np.zeros(d * K + K, dtype=np.float64)
        res = minimize(loss_and_grad, w0, jac=True, method="L-BFGS-B", options={"maxiter": 80, "ftol": 1e-7})
        W = res.x[: d * K].reshape(d, K)
        bias = res.x[d * K :]

        Z_cur = X_cur @ W + bias
        Z_cur -= Z_cur.max(axis=1, keepdims=True)
        E_cur = np.exp(Z_cur)
        P_cur = E_cur / E_cur.sum(axis=1, keepdims=True)

        cur_idx = df.index[cur_pos]
        for k_i, t in enumerate(TIERS):
            out.loc[cur_idx, f"tfidf_p_{t}"] = P_cur[:, k_i]
        out.loc[cur_idx, "tfidf_exp_gain"] = (P_cur @ GAIN_VEC) / 15.0

    return out


def compute_strict_prior_char_tfidf_ridge_oof(df: pd.DataFrame, min_df: int = 10, alpha: float = 10.0) -> pd.DataFrame:
    """严格按 batch < listing_batch 拟合字符 2-3gram TF-IDF Ridge OOF，分别预测 gain 与 cost_margin。"""
    from sklearn.linear_model import Ridge

    cols = ["char_tfidf_gain", "char_tfidf_margin"]
    out = pd.DataFrame(np.nan, index=df.index, columns=cols, dtype=np.float64)

    all_docs = [tokenize_attr_char_ngrams(v) for v in df["attr_vals"].to_numpy()]
    has_text = df["attr_vals"].notna().to_numpy()
    labeled_mask = df["gain"].notna().to_numpy()
    batches = sorted(df["batch_num"].dropna().unique())
    margin_map = {t: DEFAULT_COST[(t, "驳回")] - DEFAULT_COST[(t, "放行")] for t in TIERS}
    margin_vals = df["tier"].map(margin_map).to_numpy(dtype=np.float64, copy=True)
    gain_vals = df["gain"].to_numpy(dtype=np.float64, copy=True)

    for b in batches:
        hist_pos = np.where(labeled_mask & has_text & (df["batch_num"].to_numpy() < b))[0]
        cur_pos = np.where(has_text & (df["batch_num"].to_numpy() == b))[0]
        if len(hist_pos) < 200 or len(cur_pos) == 0:
            continue

        df_cnt = defaultdict(int)
        for idx in hist_pos:
            for t in sorted(set(all_docs[idx])):
                df_cnt[t] += 1
        vocab = sorted([t for t, c in df_cnt.items() if c >= min_df])
        if len(vocab) < 10:
            continue
        tok2idx = {t: i for i, t in enumerate(vocab)}
        n_hist = float(len(hist_pos))
        idf = np.array([np.log((1.0 + n_hist) / (1.0 + df_cnt[t])) + 1.0 for t in vocab], dtype=np.float64)

        X_tr = build_tfidf_csr([all_docs[i] for i in hist_pos], tok2idx, idf)
        X_cur = build_tfidf_csr([all_docs[i] for i in cur_pos], tok2idx, idf)

        cur_idx = df.index[cur_pos]
        rg = Ridge(alpha=alpha, solver="lsqr", tol=1e-7)
        rg.fit(X_tr, gain_vals[hist_pos] / 15.0)
        out.loc[cur_idx, "char_tfidf_gain"] = rg.predict(X_cur)

        rm = Ridge(alpha=alpha, solver="lsqr", tol=1e-7)
        rm.fit(X_tr, margin_vals[hist_pos])
        out.loc[cur_idx, "char_tfidf_margin"] = rm.predict(X_cur)

    return out


def compute_strict_prior_eb_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    cols_nan = [
        "eb_cond_prior_gain", "eb_cond_prior_hit", "eb_cond_prior_d",
        "eb_main_cate_gain_prior", "eb_main_cate_hit_prior",
        "eb_cate_gain_prior", "eb_cate_hit_prior", "eb_cate_d_prior", "eb_cate_prior_cnt",
        "eb_cate_fm_gain", "eb_margin_cate", "eb_cate_recent_gain",
        "eb_shop_gain_cond_m3", "eb_shop_hit_cond_m3", "eb_shop_d_cond_m3", "eb_shop_post_var",
        "eb_shop_is_s", "eb_shop_margin", "eb_shop_recent_gain",
        "eb_supplier_gain_cond_m5", "eb_supplier_hit_cond_m5", "eb_supplier_d_cond_m5",
        "eb_attr_tok_gain_mean", "eb_attr_tok_gain_max", "eb_attr_tok_hit_mean", "eb_attr_tok_hit_max",
        "eb_attr_tok_matched_cnt",
    ]
    for c in cols_nan:
        out[c] = np.nan
    out["eb_shop_prior_cnt"] = 0.0
    out["eb_supplier_prior_cnt"] = 0.0

    batches = sorted(df["batch_num"].dropna().unique())
    labeled_mask = df["gain"].notna()
    margin_map = {t: DEFAULT_COST[(t, "驳回")] - DEFAULT_COST[(t, "放行")] for t in TIERS}
    margin_series = df["tier"].map(margin_map).astype(float)
    is_s_series = (df["tier"] == "S").astype(float)
    is_s_series = is_s_series.where(labeled_mask, np.nan)

    for b in batches:
        cur_idx = df.index[df["batch_num"] == b]
        hist = df.loc[labeled_mask & (df["batch_num"] < b)]
        if len(hist) == 0:
            continue

        g_gain = float(hist["gain"].mean())
        g_hit = float(hist["is_sa"].mean())
        g_d = float(hist["is_d"].mean())

        l1 = hist.groupby(["fulfillment_mode", "supplier_region_is_cn"]).agg(
            cnt=("gain", "size"), gain_sum=("gain", "sum"), hit_sum=("is_sa", "sum"), d_sum=("is_d", "sum")
        )
        l1_gain = ((l1["gain_sum"] + 20.0 * g_gain) / (l1["cnt"] + 20.0)).to_dict()
        l1_hit = ((l1["hit_sum"] + 20.0 * g_hit) / (l1["cnt"] + 20.0)).to_dict()
        l1_d = ((l1["d_sum"] + 20.0 * g_d) / (l1["cnt"] + 20.0)).to_dict()

        cur_l1_keys = list(zip(df.loc[cur_idx, "fulfillment_mode"], df.loc[cur_idx, "supplier_region_is_cn"]))
        cur_l1_gain = pd.Series([l1_gain.get(k, g_gain) for k in cur_l1_keys], index=cur_idx)
        cur_l1_hit = pd.Series([l1_hit.get(k, g_hit) for k in cur_l1_keys], index=cur_idx)
        cur_l1_d = pd.Series([l1_d.get(k, g_d) for k in cur_l1_keys], index=cur_idx)

        l2 = hist.groupby(["shop_main_cate", "fulfillment_mode", "supplier_region_is_cn"]).agg(
            cnt=("gain", "size"), gain_sum=("gain", "sum"), hit_sum=("is_sa", "sum"), d_sum=("is_d", "sum")
        )
        l2_cnt_map = l2["cnt"].to_dict()
        l2_gsum_map = l2["gain_sum"].to_dict()
        l2_hsum_map = l2["hit_sum"].to_dict()
        l2_dsum_map = l2["d_sum"].to_dict()

        cur_l2_keys = list(zip(
            df.loc[cur_idx, "shop_main_cate"],
            df.loc[cur_idx, "fulfillment_mode"],
            df.loc[cur_idx, "supplier_region_is_cn"],
        ))
        l2_cnt = pd.Series([l2_cnt_map.get(k, 0.0) for k in cur_l2_keys], index=cur_idx)
        cond_gain = (pd.Series([l2_gsum_map.get(k, 0.0) for k in cur_l2_keys], index=cur_idx) + 10.0 * cur_l1_gain) / (l2_cnt + 10.0)
        cond_hit = (pd.Series([l2_hsum_map.get(k, 0.0) for k in cur_l2_keys], index=cur_idx) + 10.0 * cur_l1_hit) / (l2_cnt + 10.0)
        cond_d = (pd.Series([l2_dsum_map.get(k, 0.0) for k in cur_l2_keys], index=cur_idx) + 10.0 * cur_l1_d) / (l2_cnt + 10.0)

        out.loc[cur_idx, "eb_cond_prior_gain"] = cond_gain
        out.loc[cur_idx, "eb_cond_prior_hit"] = cond_hit
        out.loc[cur_idx, "eb_cond_prior_d"] = cond_d

        mc = hist.groupby("shop_main_cate").agg(cnt=("gain", "size"), gain_sum=("gain", "sum"), hit_sum=("is_sa", "sum"))
        mc_g = ((mc["gain_sum"] + 20.0 * g_gain) / (mc["cnt"] + 20.0)).to_dict()
        mc_h = ((mc["hit_sum"] + 20.0 * g_hit) / (mc["cnt"] + 20.0)).to_dict()
        out.loc[cur_idx, "eb_main_cate_gain_prior"] = df.loc[cur_idx, "shop_main_cate"].map(mc_g).fillna(g_gain)
        out.loc[cur_idx, "eb_main_cate_hit_prior"] = df.loc[cur_idx, "shop_main_cate"].map(mc_h).fillna(g_hit)

        cc = hist.groupby("cate_code").agg(
            cnt=("gain", "size"), gain_sum=("gain", "sum"), hit_sum=("is_sa", "sum"), d_sum=("is_d", "sum")
        )
        cur_cc = df.loc[cur_idx, "cate_code"]
        cc_cnt = cur_cc.map(cc["cnt"]).fillna(0.0)
        out.loc[cur_idx, "eb_cate_prior_cnt"] = cc_cnt
        out.loc[cur_idx, "eb_cate_gain_prior"] = (cur_cc.map(cc["gain_sum"]).fillna(0.0) + 10.0 * cond_gain) / (cc_cnt + 10.0)
        out.loc[cur_idx, "eb_cate_hit_prior"] = (cur_cc.map(cc["hit_sum"]).fillna(0.0) + 10.0 * cond_hit) / (cc_cnt + 10.0)
        out.loc[cur_idx, "eb_cate_d_prior"] = (cur_cc.map(cc["d_sum"]).fillna(0.0) + 10.0 * cond_d) / (cc_cnt + 10.0)

        hist_ext = hist.assign(_margin=margin_series.loc[hist.index], _is_s=is_s_series.loc[hist.index])
        g_margin = float(hist_ext["_margin"].mean())
        g_s = float(hist_ext["_is_s"].mean())

        cf = hist_ext.groupby(["cate_code", "fulfillment_mode"], observed=False).agg(
            cnt=("gain", "size"), gain_sum=("gain", "sum")
        )
        cf_keys = list(zip(cur_cc, df.loc[cur_idx, "fulfillment_mode"]))
        cf_cnt = pd.Series([cf["cnt"].get(k, 0.0) for k in cf_keys], index=cur_idx)
        cf_gsum = pd.Series([cf["gain_sum"].get(k, 0.0) for k in cf_keys], index=cur_idx)
        out.loc[cur_idx, "eb_cate_fm_gain"] = (cf_gsum + 8.0 * cond_gain) / (cf_cnt + 8.0)

        cc_m = hist_ext.groupby("cate_code").agg(cnt=("_margin", "size"), msum=("_margin", "sum"))
        out.loc[cur_idx, "eb_margin_cate"] = (cur_cc.map(cc_m["msum"]).fillna(0.0) + 10.0 * g_margin) / (cc_cnt + 10.0)

        sh = hist_ext.groupby("shop_id").agg(
            cnt=("gain", "size"), gain_sum=("gain", "sum"), hit_sum=("is_sa", "sum"),
            d_sum=("is_d", "sum"), msum=("_margin", "sum"), ssum=("_is_s", "sum"),
        )
        cur_sh = df.loc[cur_idx, "shop_id"]
        sh_cnt = cur_sh.map(sh["cnt"]).fillna(0.0)
        sh_hsum = cur_sh.map(sh["hit_sum"]).fillna(0.0)
        out.loc[cur_idx, "eb_shop_prior_cnt"] = sh_cnt
        out.loc[cur_idx, "eb_shop_gain_cond_m3"] = (cur_sh.map(sh["gain_sum"]).fillna(0.0) + 3.0 * cond_gain) / (sh_cnt + 3.0)
        out.loc[cur_idx, "eb_shop_hit_cond_m3"] = (sh_hsum + 3.0 * cond_hit) / (sh_cnt + 3.0)
        out.loc[cur_idx, "eb_shop_d_cond_m3"] = (cur_sh.map(sh["d_sum"]).fillna(0.0) + 3.0 * cond_d) / (sh_cnt + 3.0)
        out.loc[cur_idx, "eb_shop_is_s"] = (cur_sh.map(sh["ssum"]).fillna(0.0) + 5.0 * g_s) / (sh_cnt + 5.0)
        out.loc[cur_idx, "eb_shop_margin"] = (cur_sh.map(sh["msum"]).fillna(0.0) + 3.0 * g_margin) / (sh_cnt + 3.0)
        alpha = sh_hsum + 3.0 * cond_hit
        beta = (sh_cnt - sh_hsum) + 3.0 * (1.0 - cond_hit)
        out.loc[cur_idx, "eb_shop_post_var"] = (alpha * beta) / (((alpha + beta) ** 2) * (alpha + beta + 1.0))

        prev_b = hist_ext["batch_num"].max()
        rec = hist_ext[hist_ext["batch_num"] == prev_b]
        if len(rec) > 0:
            r_gain = float(rec["gain"].mean())
            rc = rec.groupby("cate_code").agg(cnt=("gain", "size"), gsum=("gain", "sum"))
            rs = rec.groupby("shop_id").agg(cnt=("gain", "size"), gsum=("gain", "sum"))
            out.loc[cur_idx, "eb_cate_recent_gain"] = (
                cur_cc.map(rc["gsum"]).fillna(0.0) + 10.0 * r_gain
            ) / (cur_cc.map(rc["cnt"]).fillna(0.0) + 10.0)
            out.loc[cur_idx, "eb_shop_recent_gain"] = (
                cur_sh.map(rs["gsum"]).fillna(0.0) + 3.0 * r_gain
            ) / (cur_sh.map(rs["cnt"]).fillna(0.0) + 3.0)

        sup = hist.groupby("supplier_id").agg(
            cnt=("gain", "size"), gain_sum=("gain", "sum"), hit_sum=("is_sa", "sum"), d_sum=("is_d", "sum")
        )
        cur_sup = df.loc[cur_idx, "supplier_id"]
        sup_cnt = cur_sup.map(sup["cnt"]).fillna(0.0)
        out.loc[cur_idx, "eb_supplier_prior_cnt"] = sup_cnt
        out.loc[cur_idx, "eb_supplier_gain_cond_m5"] = (cur_sup.map(sup["gain_sum"]).fillna(0.0) + 5.0 * cond_gain) / (sup_cnt + 5.0)
        out.loc[cur_idx, "eb_supplier_hit_cond_m5"] = (cur_sup.map(sup["hit_sum"]).fillna(0.0) + 5.0 * cond_hit) / (sup_cnt + 5.0)
        out.loc[cur_idx, "eb_supplier_d_cond_m5"] = (cur_sup.map(sup["d_sum"]).fillna(0.0) + 5.0 * cond_d) / (sup_cnt + 5.0)

        tok_cnt, tok_gsum, tok_hsum = defaultdict(int), defaultdict(float), defaultdict(float)
        for av, gv, hv in zip(hist["attr_vals"].values, hist["gain"].values, hist["is_sa"].values):
            for t in sorted(set(tokenize_attr(av))):
                tok_cnt[t] += 1
                tok_gsum[t] += gv
                tok_hsum[t] += hv

        tok_g_eb = {t: (tok_gsum[t] + 10.0 * g_gain) / (c + 10.0) for t, c in tok_cnt.items() if c >= 10}
        tok_h_eb = {t: (tok_hsum[t] + 10.0 * g_hit) / (c + 10.0) for t, c in tok_cnt.items() if c >= 10}

        g_means, g_maxs, h_means, h_maxs, m_cnts = [], [], [], [], []
        for av in df.loc[cur_idx, "attr_vals"].values:
            toks = tokenize_attr(av)
            if not toks:
                g_means.append(np.nan); g_maxs.append(np.nan)
                h_means.append(np.nan); h_maxs.append(np.nan); m_cnts.append(0.0)
                continue
            gv = [tok_g_eb[t] for t in sorted(set(toks)) if t in tok_g_eb]
            hv = [tok_h_eb[t] for t in sorted(set(toks)) if t in tok_h_eb]
            m_cnts.append(float(len(gv)))
            if gv:
                g_means.append(float(np.mean(gv))); g_maxs.append(float(np.max(gv)))
                h_means.append(float(np.mean(hv))); h_maxs.append(float(np.max(hv)))
            else:
                g_means.append(np.nan); g_maxs.append(np.nan)
                h_means.append(np.nan); h_maxs.append(np.nan)

        out.loc[cur_idx, "eb_attr_tok_gain_mean"] = g_means
        out.loc[cur_idx, "eb_attr_tok_gain_max"] = g_maxs
        out.loc[cur_idx, "eb_attr_tok_hit_mean"] = h_means
        out.loc[cur_idx, "eb_attr_tok_hit_max"] = h_maxs
        out.loc[cur_idx, "eb_attr_tok_matched_cnt"] = m_cnts

    return out


def prepare_dataset(data_dir: str):
    train, test, shop_hist, cat_trend = discover_tables(data_dir)
    n_train0, n_test0 = len(train), len(test)
    test_item_order = test["item_id"].astype(str).tolist()

    train = train.copy()
    test = test.copy()
    train["is_test"] = 0
    test["is_test"] = 1
    test["tier"] = np.nan

    df = pd.concat([train, test], ignore_index=True)
    if len(df) != n_train0 + n_test0:
        raise RuntimeError("Train/test concat row count mismatch")
    df["batch_num"] = df["listing_batch"].map(parse_batch_num)
    if df["batch_num"].isna().any():
        bad = sorted(df.loc[df["batch_num"].isna(), "listing_batch"].astype(str).unique().tolist())
        raise RuntimeError("Unrecognized listing_batch values: %s" % bad)
    df["y_cls"] = df["tier"].map(TIER2IDX)
    df["y_rel"] = df["tier"].map(TIER2REL)
    df["gain"] = df["tier"].map({t: g for t, g in zip(TIERS, GAIN_VEC)})
    df["is_sa"] = df["tier"].isin(["S", "A"]).astype(float)
    df.loc[df["tier"].isna(), "is_sa"] = np.nan
    df["is_d"] = (df["tier"] == "D").astype(float)
    df.loc[df["tier"].isna(), "is_d"] = np.nan

    df["shop_main_cate"] = df["shop_main_cate"].fillna("ALL").astype(str).str.strip().replace("", "ALL")
    df["shop_main_cate_key"] = df["shop_main_cate"].astype(str)
    df["supplier_region"] = df["supplier_region"].fillna("UNKNOWN").astype(str).str.strip()
    df["fulfillment_mode"] = df["fulfillment_mode"].fillna("未知").astype(str).str.strip()
    df["cate_group"] = df["cate_group"].fillna("CG-OTH").astype(str).str.strip()
    df["shop_level"] = df["shop_level"].fillna("未知").astype(str).str.strip()
    df["supplier_layer"] = df["supplier_layer"].fillna("SMB").astype(str).str.strip()

    df["is_complete_flag"] = (df["is_complete"] == 1).astype(float)
    for c in ["n_attr_rows", "n_attr_types", "is_old_shop", "is_fashion_shop", "is_mid_price_shop"]:
        df[f"{c}_clean"] = df[c].replace(-1, np.nan).astype(float)

    df["is_full_managed"] = (df["fulfillment_mode"] == "全托管").astype(float)
    df["is_semi_managed"] = (df["fulfillment_mode"] == "半托管").astype(float)
    df["is_self_operated"] = (df["fulfillment_mode"] == "自运营").astype(float)
    df["supplier_region_is_cn"] = (df["supplier_region"] == "CN").astype(float)
    df["supplier_layer_ord"] = df["supplier_layer"].map({"SMB": 0.0, "KA": 1.0, "SKA": 1.0})
    df["shop_level_ord"] = df["shop_level"].map({"尾部商家": 1.0, "腰部商家": 2.0, "头部商家": 3.0, "未知": np.nan})

    df["score_band_num"] = df["score_band"].map(parse_score_band)
    df["score_band_miss"] = df["score_band_num"].isna().astype(float)
    df["onsale_band_num"] = df["onsale_band"].map(parse_log2_band)
    df["follow_band_num"] = df["follow_band"].map(parse_log2_band)
    df["follow_minus_onsale"] = df["follow_band_num"] - df["onsale_band_num"]

    # Price features (strictly batch <= current_batch)
    df["log_price"] = np.log1p(df["price"].clip(lower=0))
    df["price_ratio_main_cate"] = np.nan
    df["price_pct_main_cate"] = np.nan
    df["price_ratio_cate_code"] = np.nan
    for b in sorted(df["batch_num"].dropna().unique()):
        cur_mask = df["batch_num"] == b
        pool = df.loc[(df["batch_num"] <= b) & df["price"].notna()]
        if len(pool) == 0:
            continue
        mc_med = pool.groupby("shop_main_cate")["price"].median().to_dict()
        g_med = float(pool["price"].median())
        cc_grp = pool.groupby("cate_code")["price"].agg(["count", "median"])
        cc_med = cc_grp.loc[cc_grp["count"] >= 5, "median"].to_dict()

        cur_p = df.loc[cur_mask, "price"]
        cur_mc_med = df.loc[cur_mask, "shop_main_cate"].map(mc_med).fillna(g_med)
        cur_cc_med = df.loc[cur_mask, "cate_code"].map(cc_med).fillna(cur_mc_med)

        df.loc[cur_mask, "price_ratio_main_cate"] = np.log((cur_p + 1e-3) / (cur_mc_med + 1e-3))
        df.loc[cur_mask, "price_ratio_cate_code"] = np.log((cur_p + 1e-3) / (cur_cc_med + 1e-3))
        df.loc[cur_mask, "price_pct_main_cate"] = df.loc[cur_mask].groupby("shop_main_cate")["price"].rank(pct=True)

    # attr_vals text structure + train-fit SVD + supervised strict-prior TF-IDF OOF
    df["attr_has_text"] = df["attr_vals"].notna().astype(float)
    df["attr_char_len"] = df["attr_vals"].fillna("").str.len().astype(float)
    df.loc[df["attr_vals"].isna(), "attr_char_len"] = np.nan
    tok_lists = [tokenize_attr(v) for v in df["attr_vals"].values]
    df["attr_token_cnt"] = [float(len(t)) if len(t) > 0 else np.nan for t in tok_lists]
    df["attr_avg_token_len"] = [float(np.mean([len(x) for x in t])) if len(t) > 0 else np.nan for t in tok_lists]
    df["attr_density"] = df["n_attr_rows_clean"] / df["n_attr_types_clean"].replace(0, np.nan)
    df["attr_has_english"] = [float(bool(re.search(r"[A-Za-z]", str(v)))) if pd.notna(v) else np.nan for v in df["attr_vals"].values]
    df["attr_has_digit"] = [float(bool(re.search(r"\d", str(v)))) if pd.notna(v) else np.nan for v in df["attr_vals"].values]
    df["attr_empty_placeholder_ratio"] = [
        float(sum(1 for x in t if x in ("无", "否", "无型号", "无次要材质", "其他", "不适用")) / len(t))
        if len(t) > 0 else np.nan
        for t in tok_lists
    ]

    svd_df = fit_transform_attr_svd(df["attr_vals"], fit_mask=(df["is_test"] == 0).values, n_components=8, min_df=10)
    tfidf_oof_df = compute_strict_prior_tfidf_oof(df, min_df=8)
    char_ridge_df = compute_strict_prior_char_tfidf_ridge_oof(df, min_df=10, alpha=10.0)
    df = pd.concat([df, svd_df, tfidf_oof_df, char_ridge_df], axis=1)

    # shop_hist_monthly join (with strict prior-batch shop dynamics)
    sh = shop_hist.copy()
    sh["_bn"] = sh["batch"].map(parse_batch_num)
    sh = sh.sort_values(["shop_id", "_bn"]).reset_index(drop=True)
    sh["hist_hit_rate_num"] = sh["hit_rate_band"].map(parse_hit_rate_band)
    sh["hist_has_history"] = (sh["cum_sku"] > 0).astype(float)
    sh["hist_log_cum_sku"] = np.log1p(sh["cum_sku"].clip(lower=0))
    sh["hist_gmv_band_clean"] = sh["gmv_band"].replace(0, np.nan).astype(float)
    sh_grp = sh.groupby("shop_id", sort=False)
    sh["hist_delta_sku_1b"] = sh["cum_sku"] - sh_grp["cum_sku"].shift(1)
    sh["hist_active_batches"] = sh_grp["cum_sku"].transform(lambda s: (s > 0).cumsum()).astype(float)
    sh["hist_sku_velocity"] = sh["cum_sku"] / np.maximum(sh["hist_active_batches"], 1.0)
    if sh.duplicated(["shop_id", "batch"]).any():
        raise RuntimeError("shop history is not unique on (shop_id, batch)")
    df = df.merge(
        sh[[
            "shop_id", "batch", "cum_sku", "hist_log_cum_sku", "hist_has_history",
            "hist_hit_rate_num", "hist_gmv_band_clean",
            "hist_delta_sku_1b", "hist_active_batches", "hist_sku_velocity",
        ]],
        left_on=["shop_id", "listing_batch"], right_on=["shop_id", "batch"], how="left",
        validate="many_to_one",
    ).drop(columns=["batch"]).rename(columns={"cum_sku": "hist_cum_sku"})
    if len(df) != n_train0 + n_test0:
        raise RuntimeError("Row count changed after shop_hist merge")

    # category_trend join
    ct_fe = build_category_trend_features(cat_trend)
    if ct_fe.duplicated(["cate_code", "batch"]).any():
        raise RuntimeError("category trend features are not unique on (cate_code, batch)")
    df = df.merge(
        ct_fe, left_on=["cate_code", "listing_batch"], right_on=["cate_code", "batch"],
        how="left", validate="many_to_one",
    ).drop(columns=["batch"])
    if len(df) != n_train0 + n_test0:
        raise RuntimeError("Row count changed after category_trend merge")

    # Batch-size-normalized listing shares & within-batch shop/category structure (zero label)
    batch_tot = df.groupby("listing_batch")["item_id"].transform("count").astype(float)
    shop_batch_cnt = df.groupby(["listing_batch", "shop_id"])["item_id"].transform("count").astype(float)
    shop_cate_batch_cnt = df.groupby(["listing_batch", "shop_id", "cate_code"])["item_id"].transform("count").astype(float)
    cate_batch_mean_attr = df.groupby(["listing_batch", "cate_code"])["n_attr_rows_clean"].transform("mean")
    batch_struct = pd.DataFrame({
        "shop_batch_sku_share": shop_batch_cnt / batch_tot,
        "supplier_batch_sku_share": df.groupby(["listing_batch", "supplier_id"])["item_id"].transform("count") / batch_tot,
        "cate_batch_sku_share": df.groupby(["listing_batch", "cate_code"])["item_id"].transform("count") / batch_tot,
        "shop_batch_log_sku_share": np.log1p((shop_batch_cnt / batch_tot) * 1000.0),
        "shop_batch_price_ref_rate": df.groupby(["listing_batch", "shop_id"])["has_price_ref"].transform("mean"),
        "shop_batch_n_cates": df.groupby(["listing_batch", "shop_id"])["cate_code"].transform("nunique").astype(float),
        "shop_batch_cate_focus": shop_cate_batch_cnt / np.maximum(shop_batch_cnt, 1.0),
        "shop_batch_mean_attr_rows": df.groupby(["listing_batch", "shop_id"])["n_attr_rows_clean"].transform("mean"),
        "shop_batch_burst_ratio": np.log1p(shop_batch_cnt) - np.log1p(df["hist_cum_sku"].fillna(0.0).clip(lower=0.0)),
        "cate_batch_cn_rate": df.groupby(["listing_batch", "cate_code"])["supplier_region_is_cn"].transform("mean"),
        "cate_batch_fm_rate": df.groupby(["listing_batch", "cate_code"])["is_full_managed"].transform("mean"),
        "cate_batch_mean_attr_rows": cate_batch_mean_attr,
        "cate_batch_n_shops": df.groupby(["listing_batch", "cate_code"])["shop_id"].transform("nunique").astype(float),
        "item_attr_vs_cate_batch": df["n_attr_rows_clean"] - cate_batch_mean_attr,
    }, index=df.index)

    # Strictly-prior EB features
    eb_df = compute_strict_prior_eb_features(df)
    df = pd.concat([df, batch_struct, eb_df], axis=1)

    cond_mu_hit = df["eb_cond_prior_hit"].fillna(0.20)
    h_obs = df["hist_hit_rate_num"].fillna(0.0) * df["hist_cum_sku"].fillna(0.0)
    n_obs = df["hist_cum_sku"].fillna(0.0)
    hist_eb_hit = (h_obs + 3.0 * cond_mu_hit) / (n_obs + 3.0)
    df = pd.concat([df, pd.DataFrame({"hist_eb_hit_cond_m3": hist_eb_hit}, index=df.index)], axis=1)

    # Within-(listing_batch, shop_main_cate) relative rank features
    grp_cols = ["listing_batch", "shop_main_cate"]
    grp_extra = {
        f"grp_pct_{col}": df.groupby(grp_cols)[col].rank(pct=True)
        for col in [
            "follow_minus_onsale", "follow_band_num", "onsale_band_num",
            "ct_log_supply", "eb_cond_prior_gain", "eb_shop_gain_cond_m3",
            "hist_eb_hit_cond_m3", "tfidf_exp_gain", "eb_cate_fm_gain",
        ]
    }
    grp_extra["grp_pct_n_attr_rows"] = df.groupby(grp_cols)["n_attr_rows_clean"].rank(pct=True)
    grp_extra["grp_pct_price_ratio_cc"] = df.groupby(grp_cols)["price_ratio_cate_code"].rank(pct=True)
    grp_extra["grp_diff_follow_minus_onsale"] = (
        df["follow_minus_onsale"] - df.groupby(grp_cols)["follow_minus_onsale"].transform("mean")
    )
    grp_extra["inter_full_x_cn"] = df["is_full_managed"] * df["supplier_region_is_cn"]
    grp_extra["inter_full_x_complete"] = df["is_full_managed"] * df["is_complete_flag"]
    grp_extra["inter_full_x_has_price"] = df["is_full_managed"] * df["has_price_ref"]
    df = pd.concat([df, pd.DataFrame(grp_extra, index=df.index)], axis=1)

    cat_features = list(CAT_FEATURES)
    missing_feats = [c for c in NUM_FEATURES if c not in df.columns]
    if missing_feats:
        raise RuntimeError("Missing whitelisted features: %s" % missing_feats)
    num_features = list(NUM_FEATURES)

    train_df = df[df["is_test"] == 0].reset_index(drop=True)
    test_df = df[df["is_test"] == 1].reset_index(drop=True)
    if len(train_df) != n_train0 or len(test_df) != n_test0:
        raise RuntimeError("Final split size mismatch")
    if test_df["item_id"].astype(str).tolist() != test_item_order:
        raise RuntimeError("Test item_id order changed during feature construction")

    for c in cat_features:
        cats = sorted(train_df[c].astype(str).unique().tolist())
        dtype = pd.CategoricalDtype(categories=cats)
        train_df[c] = train_df[c].astype(str).astype(dtype)
        test_df[c] = test_df[c].astype(str).astype(dtype)

    return train_df, test_df, num_features, cat_features


def fit_predict_scipy_multinomial(tr_sub: pd.DataFrame, te_sub: pd.DataFrame, num_features):
    X_tr_raw = tr_sub[num_features].values.astype(np.float64)
    X_te_raw = te_sub[num_features].values.astype(np.float64)
    y_tr = tr_sub["y_cls"].values.astype(int)

    has_valid = np.any(np.isfinite(X_tr_raw), axis=0)
    med = np.zeros(X_tr_raw.shape[1], dtype=np.float64)
    if np.any(has_valid):
        med[has_valid] = np.nanmedian(X_tr_raw[:, has_valid], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X_tr = np.where(np.isfinite(X_tr_raw), X_tr_raw, med)
    X_te = np.where(np.isfinite(X_te_raw), X_te_raw, med)

    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    X_tr = np.clip((X_tr - mu) / sd, -6.0, 6.0)
    X_te = np.clip((X_te - mu) / sd, -6.0, 6.0)

    X_tr = np.hstack([X_tr, np.ones((len(X_tr), 1))])
    X_te = np.hstack([X_te, np.ones((len(X_te), 1))])

    n, d = X_tr.shape
    K = 5
    Y_oh = np.eye(K, dtype=np.float64)[y_tr]
    reg = 25.0 / float(n)

    def loss_and_grad(w_flat):
        W = w_flat.reshape(d, K)
        Z = X_tr @ W
        Z -= Z.max(axis=1, keepdims=True)
        E = np.exp(Z)
        P = E / E.sum(axis=1, keepdims=True)
        nll = -np.mean(np.sum(Y_oh * np.log(np.clip(P, 1e-12, 1.0)), axis=1))
        reg_term = 0.5 * reg * np.sum(W[:-1, :] ** 2)
        grad = (X_tr.T @ (P - Y_oh)) / float(n)
        grad[:-1, :] += reg * W[:-1, :]
        return nll + reg_term, grad.ravel()

    w0 = np.zeros(d * K, dtype=np.float64)
    res = minimize(loss_and_grad, w0, jac=True, method="L-BFGS-B", options={"maxiter": 250, "ftol": 1e-9})
    W = res.x.reshape(d, K)
    Z_te = X_te @ W
    Z_te -= Z_te.max(axis=1, keepdims=True)
    E_te = np.exp(Z_te)
    return E_te / E_te.sum(axis=1, keepdims=True)


def quantile_match_by_group(source: np.ndarray, target_ref: np.ndarray, groups: np.ndarray, tie_break: np.ndarray) -> np.ndarray:
    """Map rank scores onto the probability-score distribution inside each NDCG group.

    Official NDCG is macro-averaged by shop_main_cate. A global quantile match
    would replace within-group gaps with gaps from other categories. Groups of
    size 1 have no within-group order, so they keep the probability score.
    """
    source = np.asarray(source, dtype=np.float64)
    target_ref = np.asarray(target_ref, dtype=np.float64)
    groups = np.asarray(groups)
    tie_break = np.asarray(tie_break)
    out = np.empty(len(source), dtype=np.float64)
    _, first_idx = np.unique(groups, return_index=True)
    for key in groups[np.sort(first_idx)]:
        idx = np.flatnonzero(groups == key)
        block_ref = target_ref[idx]
        n = len(idx)
        if n <= 1:
            out[idx] = block_ref
            continue
        order = np.lexsort((tie_break[idx], source[idx]))
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = np.linspace(0.0, 1.0, n)
        out[idx] = np.interp(ranks, np.linspace(0.0, 1.0, n), np.sort(block_ref))
    return out


def make_lgb_groups(df_part: pd.DataFrame):
    order = df_part.sort_values(["listing_batch", "shop_main_cate", "item_id"], kind="mergesort").index.values
    sorted_df = df_part.loc[order]
    groups = sorted_df.groupby(["listing_batch", "shop_main_cate"], sort=False, observed=True).size().values.tolist()
    return order, groups


def train_predict_ensemble(train_df, test_df, num_features, cat_features, c_allow, c_reject,
                           use_lambdamart: bool = False, rank_score_weight: float = 0.0):
    """三路互补融合（LambdaMART 经三折验证全折拖累 NDCG，默认关闭）：
      1) 全特征 LightGBM 5 分类（保留 B01，每种子独立 Dataset）
      2) 冷启动专家 LightGBM（剔除店铺/供应商历史列）
      3) SciPy L2 多分类线性（B02+）
    """
    min_b = train_df["batch_num"].min()
    max_b = train_df["batch_num"].max()

    # Linear model trains on B02+ (no B01 all-NaN eb_* contamination)
    tr_b02 = train_df[train_df["batch_num"] > min_b].reset_index(drop=True)
    if len(tr_b02) < 2000:
        tr_b02 = train_df.reset_index(drop=True)

    val_mask_all = (train_df["batch_num"] == max_b).values
    tr_mask_all = ~val_mask_all
    has_internal_val = (tr_mask_all.sum() >= 2000) and (val_mask_all.sum() >= 500)

    p_lin_test = fit_predict_scipy_multinomial(tr_b02, test_df, num_features)
    s_lin_test = np.clip((p_lin_test @ GAIN_VEC) / 15.0, 0.0, 1.0)

    try:
        import lightgbm as lgb
        has_lgb = True
    except ImportError:
        has_lgb = False

    if not has_lgb:
        return s_lin_test, p_lin_test, 0.0, "SciPy-Fallback"

    feat_cols = num_features + cat_features
    # Cold-start specialist drops shop/supplier history features to maximize static+text+supply signal
    hist_drop_prefixes = ("hist_", "eb_shop_", "eb_supplier_", "grp_pct_eb_shop_", "grp_pct_hist_")
    cold_num_features = [c for c in num_features if not c.startswith(hist_drop_prefixes)]
    cold_feat_cols = cold_num_features + cat_features

    y_all = train_df["y_cls"].values.astype(int)
    grp_cnt = train_df.groupby("shop_main_cate", observed=False)["item_id"].transform("count").values.astype(np.float64)
    w_all = np.power(np.clip(grp_cnt, 10.0, None), -0.20)
    w_all = w_all / np.mean(w_all)
    # Unweighted probabilities for global expected-cost Bayes-optimal decisions (lambda=0)
    w_dec = np.ones(len(train_df), dtype=np.float64)

    cls_params = {
        "objective": "multiclass",
        "num_class": 5,
        "metric": "multi_logloss",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 40,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.60,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "deterministic": True,
        "force_col_wise": True,
        "n_jobs": 1,
        "verbose": -1,
    }
    seeds = [42, 2026, 777]

    def _fit_lgb_multiclass(cols, weights, default_iter):
        if has_internal_val:
            p0 = dict(cls_params, seed=42, feature_fraction_seed=42, bagging_seed=42, data_random_seed=42)
            dtr = lgb.Dataset(train_df.loc[tr_mask_all, cols], label=y_all[tr_mask_all], weight=weights[tr_mask_all], categorical_feature=cat_features, params={"data_random_seed": 42})
            dva = lgb.Dataset(train_df.loc[val_mask_all, cols], label=y_all[val_mask_all], weight=weights[val_mask_all], categorical_feature=cat_features, reference=dtr, params={"data_random_seed": 42})
            mv = lgb.train(p0, dtr, num_boost_round=1500, valid_sets=[dva], callbacks=[lgb.early_stopping(80, verbose=False)])
            best_iter = max(int(round(mv.best_iteration * 1.12)), 100)
        else:
            best_iter = default_iter

        p_out = np.zeros((len(test_df), 5), dtype=np.float64)
        for sd in seeds:
            ps = dict(cls_params, seed=sd, feature_fraction_seed=sd, bagging_seed=sd, data_random_seed=sd)
            dfull = lgb.Dataset(train_df[cols], label=y_all, weight=weights, categorical_feature=cat_features, params={"data_random_seed": sd})
            m = lgb.train(ps, dfull, num_boost_round=best_iter)
            p_out += m.predict(test_df[cols]) / float(len(seeds))
        return p_out, best_iter

    # --- Ranking head (w_all=-0.20 aligned to macro shop_main_cate NDCG) ---
    p_full_test, full_best_iter = _fit_lgb_multiclass(feat_cols, w_all, 350)
    p_cold_test, cold_best_iter = _fit_lgb_multiclass(cold_feat_cols, w_all, 300)

    # --- Decision head (w_dec=ones aligned to global expected-cost minimization) ---
    p_full_dec, dec_full_iter = _fit_lgb_multiclass(feat_cols, w_dec, 350)
    p_cold_dec, dec_cold_iter = _fit_lgb_multiclass(cold_feat_cols, w_dec, 300)

    # Official cold pool: shop_id absent from the training rows.
    # Ranking head blends 50%/25% (unseen/seen); decision head blends 55%/18%.
    seen_shops = set(train_df["shop_id"].astype(str))
    is_cold_test = ~test_df["shop_id"].astype(str).isin(seen_shops).to_numpy()
    w_cold_rank = np.where(is_cold_test, 0.50, 0.25).astype(np.float64)[:, None]
    w_cold_dec = np.where(is_cold_test, 0.55, 0.18).astype(np.float64)[:, None]
    p_lgb_rank = (1.0 - w_cold_rank) * p_full_test + w_cold_rank * p_cold_test
    p_rank_blend = 0.95 * p_lgb_rank + 0.05 * p_lin_test

    log_dec = (1.0 - w_cold_dec) * np.log(np.clip(p_full_dec, 1e-12, 1.0)) + w_cold_dec * np.log(
        np.clip(p_cold_dec, 1e-12, 1.0)
    )
    log_dec -= np.max(log_dec, axis=1, keepdims=True)
    exp_dec = np.exp(log_dec)
    p_lgb_dec = exp_dec / np.sum(exp_dec, axis=1, keepdims=True)
    p_blend_test = 0.95 * p_lgb_dec + 0.05 * p_lin_test

    # Mirror the official 0.8 macro-category + 0.2 global cold-pool NDCG weighting
    p_score_blend = 0.80 * p_rank_blend + 0.20 * p_blend_test
    s_prob_test = np.clip((p_score_blend @ GAIN_VEC) / 15.0, 0.0, 1.0)

    # Three-fold rolling validation showed LambdaMART hurts NDCG on every fold
    # (B03 -0.0156, B04 -0.0022, B05 -0.0018); keep it disabled in production.
    rank_weight = 0.0
    if rank_weight <= 0.0:
        rank_best_iter = 0
        s_final_test = s_prob_test
        engine = "Full+Cold+Linear"
    else:
        s_final_test, rank_best_iter = _blend_lambdamart(
            train_df, test_df, feat_cols, cat_features, seeds,
            tr_mask_all, val_mask_all, has_internal_val, s_prob_test, rank_weight,
        )
        engine = "Full+Cold+QM-LambdaMART+Linear"

    best_lam = 0.0
    print(
        "[Ensemble] full_iter=%d cold_iter=%d rank_iter=%d rank_weight=%.2f decision_lambda=%+.3f"
        % (full_best_iter, cold_best_iter, rank_best_iter, rank_weight, best_lam)
    )
    return s_final_test, p_blend_test, best_lam, engine


def _blend_lambdamart(train_df, test_df, feat_cols, cat_features, seeds,
                      tr_mask_all, val_mask_all, has_internal_val, s_prob_test, rank_weight):
    """LambdaMART inside (listing_batch, shop_main_cate), then within-category score alignment."""
    import lightgbm as lgb

    rank_params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [100],
        "label_gain": [0, 1, 3, 7, 15],
        "lambdarank_truncation_level": 100,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 40,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.60,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "deterministic": True,
        "force_col_wise": True,
        "n_jobs": 1,
        "verbose": -1,
    }
    if has_internal_val:
        ord_tr, grp_tr = make_lgb_groups(train_df.loc[tr_mask_all])
        ord_va, grp_va = make_lgb_groups(train_df.loc[val_mask_all])
        rp0 = dict(rank_params, seed=42, feature_fraction_seed=42, bagging_seed=42, data_random_seed=42)
        dr_tr = lgb.Dataset(train_df.loc[ord_tr, feat_cols], label=train_df.loc[ord_tr, "y_rel"].values.astype(int), group=grp_tr, categorical_feature=cat_features, params={"data_random_seed": 42})
        dr_va = lgb.Dataset(train_df.loc[ord_va, feat_cols], label=train_df.loc[ord_va, "y_rel"].values.astype(int), group=grp_va, categorical_feature=cat_features, reference=dr_tr, params={"data_random_seed": 42})
        mr_val = lgb.train(rp0, dr_tr, num_boost_round=1200, valid_sets=[dr_va], callbacks=[lgb.early_stopping(80, verbose=False)])
        rank_best_iter = max(int(round(mr_val.best_iteration * 1.12)), 80)
    else:
        rank_best_iter = 220

    ord_all, grp_all = make_lgb_groups(train_df)
    r_lm_test = np.zeros(len(test_df), dtype=np.float64)
    for sd in seeds:
        rps = dict(rank_params, seed=sd, feature_fraction_seed=sd, bagging_seed=sd, data_random_seed=sd)
        dr_full = lgb.Dataset(train_df.loc[ord_all, feat_cols], label=train_df.loc[ord_all, "y_rel"].values.astype(int), group=grp_all, categorical_feature=cat_features, params={"data_random_seed": sd})
        mr = lgb.train(rps, dr_full, num_boost_round=rank_best_iter)
        r_lm_test += mr.predict(test_df[feat_cols]) / float(len(seeds))

    s_lm_aligned = quantile_match_by_group(
        r_lm_test,
        s_prob_test,
        test_df["shop_main_cate_key"].astype(str).to_numpy(),
        test_df["item_id"].astype(str).to_numpy(),
    )
    s_final_test = np.clip((1.0 - rank_weight) * s_prob_test + rank_weight * s_lm_aligned, 0.0, 1.0)
    return s_final_test, rank_best_iter


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--out", default="submission.csv")
    a = ap.parse_args()

    c_allow, c_reject = load_cost_vectors(a.data_dir)
    train_df, test_df, num_features, cat_features = prepare_dataset(a.data_dir)

    scores, probs, best_lam, engine = train_predict_ensemble(
        train_df, test_df, num_features, cat_features, c_allow, c_reject
    )

    margin = probs @ (c_reject - c_allow)
    decisions = np.where(margin >= best_lam, "放行", "驳回")

    out_dir = os.path.dirname(os.path.abspath(a.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "score", "decision"])
        for iid, sc, dec in zip(test_df["item_id"].values, scores, decisions):
            w.writerow([iid, f"{float(sc):.6f}", dec])

    n_allow = int(np.sum(decisions == "放行"))
    print(f"[{engine}] 已写入 {a.out}（{len(test_df)} 行，放行 {n_allow} / 驳回 {len(test_df)-n_allow}，耗时 {time.time()-t0:.1f}s）")


if __name__ == "__main__":
    main()
