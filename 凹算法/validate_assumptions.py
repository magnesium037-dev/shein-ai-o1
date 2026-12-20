#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate ranking hypotheses from data without external access."""

import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr


SEED = 20241205
TIER_VALUE = {"S": 4, "A": 3, "B": 2, "C": 1, "D": 0}


def read_csv(path):
    if os.path.exists(path):
        return pd.read_csv(path, encoding="utf-8-sig")
    return None


def batch_number(value):
    try:
        return int(str(value)[1:])
    except (ValueError, TypeError):
        return -1


def discover(data_dir):
    # Always discover by header schema; never trust local filename remaps.
    frames = {}
    for name in os.listdir(data_dir):
        path = os.path.join(data_dir, name)
        if not os.path.isfile(path) or not name.lower().endswith((".csv", ".py", ".txt", ".tsv")):
            continue
        if name.startswith(("ml_ready_", "assumption_", "submission", "b05_", "rolling_")):
            continue
        try:
            frame = read_csv(path)
        except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
            print("[WARN] skipping non-table %s: %s" % (name, exc))
            continue
        if frame is not None and not frame.empty:
            frames[name] = frame

    train = next((f for f in frames.values()
                  if {"item_id", "listing_batch", "tier", "shop_id", "cate_code"}.issubset(f.columns)), None)
    test = next((f for f in frames.values()
                 if {"item_id", "listing_batch", "shop_id", "cate_code"}.issubset(f.columns)
                 and "tier" not in f.columns
                 and "cum_sku" not in f.columns
                 and "demand_index" not in f.columns), None)
    history = next((f for f in frames.values()
                    if {"shop_id", "batch", "cum_sku", "hit_rate_band", "gmv_band"}
                    .issubset(f.columns)), None)
    trend = next((f for f in frames.values()
                  if {"cate_code", "batch", "demand_index", "supply_count"}
                  .issubset(f.columns)), None)
    shop = next((f for f in frames.values()
                 if {"shop_id", "register_batch"}.issubset(f.columns)
                 and ("main_category" in f.columns or "fulfillment_mode" in f.columns)
                 and "cum_sku" not in f.columns), None)
    shop_master = shop
    if train is None or test is None:
        raise RuntimeError("Could not discover ML train/test tables by header")
    return train, test, history, trend, shop_master


def validate_source_data(train, test, history, trend):
    required = {
        "train": {"item_id", "tier", "listing_batch", "shop_id", "cate_code"},
        "test": {"item_id", "listing_batch", "shop_id", "cate_code"},
        "history": {"shop_id", "batch", "cum_sku", "hit_rate_band", "gmv_band"},
        "trend": {"cate_code", "batch", "demand_index", "supply_count"},
    }
    tables = {"train": train, "test": test, "history": history, "trend": trend}
    for name, columns in required.items():
        if tables[name] is None or not columns.issubset(tables[name].columns):
            raise ValueError("%s table is missing required columns" % name)
    if train["item_id"].isna().any() or test["item_id"].isna().any():
        raise ValueError("item_id cannot be null")
    if train["item_id"].astype(str).duplicated().any():
        raise ValueError("duplicate training item_id")
    if test["item_id"].astype(str).duplicated().any():
        raise ValueError("duplicate test item_id")
    if set(train["item_id"].astype(str)) & set(test["item_id"].astype(str)):
        raise ValueError("train/test item_id overlap")
    if not set(train["tier"].dropna()).issubset(TIER_VALUE):
        raise ValueError("unknown tier label")
    if history.duplicated(["shop_id", "batch"]).any():
        raise ValueError("duplicate shop snapshot key")
    if trend.duplicated(["cate_code", "batch"]).any():
        raise ValueError("duplicate category trend key")

    price_missing_mismatch = int((
        train["price"].isna().astype(int)
        != (1 - pd.to_numeric(train["has_price_ref"], errors="coerce").fillna(0))
    ).sum())
    attr_missing_mismatch = int((
        train["attr_vals"].isna()
        != (pd.to_numeric(train["n_attr_rows"], errors="coerce") == -1)
    ).sum())
    return {
        "train_item_duplicates": 0,
        "test_item_duplicates": 0,
        "train_test_overlap": 0,
        "history_key_duplicates": 0,
        "trend_key_duplicates": 0,
        "price_missing_flag_mismatches": price_missing_mismatch,
        "attr_missing_flag_mismatches": attr_missing_mismatch,
        "is_similar_values": train["is_similar"].value_counts(dropna=False).to_dict(),
    }


def auc_spearman(values, positive, tier_values):
    values = pd.to_numeric(pd.Series(np.asarray(values).reshape(-1)), errors="coerce")
    positive = pd.Series(np.asarray(positive).reshape(-1))
    tier_values = pd.Series(np.asarray(tier_values).reshape(-1))
    valid = values.notna() & np.isfinite(values)
    result = {}
    if valid.sum() > 20 and positive[valid].nunique() == 2:
        result["auc"] = float(roc_auc_score(positive[valid], values[valid]))
    else:
        result["auc"] = np.nan
    if valid.sum() > 20:
        if values[valid].nunique() > 1 and tier_values[valid].nunique() > 1:
            result["spearman"] = float(
                spearmanr(values[valid], tier_values[valid]).statistic
            )
        else:
            result["spearman"] = np.nan
    else:
        result["spearman"] = np.nan
    return result


def parse_hit_rate(value):
    if not isinstance(value, str) or "无历史" in value:
        return np.nan
    try:
        return float(str(value).split("-")[0]) / 100.0
    except ValueError:
        return np.nan


def parse_band(value):
    if not isinstance(value, str) or value in ("", "miss", "无历史"):
        return np.nan
    try:
        return float(str(value).lstrip("b"))
    except ValueError:
        return np.nan


def target_encode_asof(train, query, key, target, alpha, min_count=1):
    """Batch-as-of smoothed target encoding shared by train and inference."""
    source = train.copy()
    source["_batch_num"] = source["listing_batch"].map(batch_number)
    source["_target"] = target
    source[key] = source[key].fillna("UNKNOWN").astype(str)
    result = np.full(len(query), np.nan, dtype=float)
    query_batch = query["listing_batch"].map(batch_number).to_numpy()
    query_keys = query[key].fillna("UNKNOWN").astype(str).to_numpy()
    global_prior = float(source["_target"].mean())

    for batch in np.unique(query_batch):
        indexes = np.flatnonzero(query_batch == batch)
        prior = source[source["_batch_num"] < batch]
        if prior.empty:
            result[indexes] = global_prior
            continue
        prior_mean = float(prior["_target"].mean())
        stats = prior.groupby(key, dropna=False)["_target"].agg(["sum", "count"])
        sums = stats["sum"].to_dict()
        counts = stats["count"].to_dict()
        for idx in indexes:
            value = query_keys[idx]
            count = int(counts.get(value, 0))
            if count < min_count:
                result[idx] = prior_mean
            else:
                result[idx] = (
                    float(sums[value]) + alpha * prior_mean
                ) / (count + alpha)
    return result


def category_target_encoding(train, query=None, key="cate_code"):
    positive = train["tier"].isin(["S", "A"]).astype(float).to_numpy()
    relevance = train["tier"].map(TIER_VALUE).astype(float).to_numpy()
    query = train if query is None else query
    return (
        target_encode_asof(train, query, key, positive, alpha=10.0, min_count=5),
        target_encode_asof(train, query, key, relevance, alpha=10.0, min_count=5),
    )


def shop_target_encoding(train, query=None):
    positive = train["tier"].isin(["S", "A"]).astype(float).to_numpy()
    query = train if query is None else query
    return target_encode_asof(
        train, query, "shop_id", positive, alpha=20.0, min_count=1
    )


def build_ml_ready(frame, train_frame, history, trend):
    ml = frame.copy()
    ml["_row_id"] = np.arange(len(ml))
    ml["price"] = pd.to_numeric(ml["price"], errors="coerce")
    ml["attr_vals"] = ml["attr_vals"].fillna("").astype(str)
    ml["attr_text_len"] = ml["attr_vals"].str.len().clip(upper=120)
    ml["attr_fill"] = ml["attr_vals"].fillna("").astype(str).str.strip().ne("").astype("int8")
    ml["has_attr"] = ml["attr_fill"]
    ml["attr_len"] = ml["attr_text_len"]
    ml["price_log"] = np.log1p(ml["price"].clip(lower=0))
    for column in (
        "has_price_ref", "is_complete", "is_old_shop", "is_fashion_shop",
        "is_quality_shop", "is_potential_shop", "is_kol_shop",
        "is_mid_price_shop",
    ):
        ml[column] = pd.to_numeric(ml[column], errors="coerce").fillna(-1)
    ml["onsale_band_num"] = ml["onsale_band"].astype(str).map(parse_band)
    ml["follow_band_num"] = ml["follow_band"].astype(str).map(parse_band)
    ml["n_attr_rows"] = pd.to_numeric(ml["n_attr_rows"], errors="coerce").fillna(-1)
    ml["n_attr_types"] = pd.to_numeric(ml["n_attr_types"], errors="coerce").fillna(-1)
    ml["batch_num"] = ml["listing_batch"].map(batch_number)
    source = train_frame.copy()
    source["price"] = pd.to_numeric(source["price"], errors="coerce")
    source["batch_num"] = source["listing_batch"].map(batch_number)
    cate_price_median = pd.Series(np.nan, index=ml.index, dtype=float)
    cate_price_fallback = pd.Series(False, index=ml.index)
    global_price_median = source["price"].median()
    for batch in sorted(ml["batch_num"].unique()):
        prior = source[source["batch_num"] < batch]
        if prior.empty:
            local = pd.Series(dtype=float)
            global_median = global_price_median
        else:
            local = prior.groupby("cate_code")["price"].median()
            global_median = prior["price"].median()
        mask = ml["batch_num"] == batch
        local_median = ml.loc[mask, "cate_code"].map(local)
        cate_price_fallback.loc[mask] = local_median.isna()
        cate_price_median.loc[mask] = local_median.fillna(global_median)
    ml["cate_price_median"] = cate_price_median
    ml["cate_price_median_fallback"] = cate_price_fallback.astype("int8")
    ml["price_missing"] = ml["price"].isna().astype("int8")
    ml["price_vs_cate_median"] = (
        ml["price"] / ml["cate_price_median"].replace(0, np.nan) - 1.0
    )
    shop_first_batch = source.groupby("shop_id")["batch_num"].min()
    ml["shop_first_batch"] = ml["shop_id"].map(shop_first_batch)
    ml["is_new_shop"] = (
        ml["shop_first_batch"].isna()
        | (ml["shop_first_batch"] >= ml["batch_num"])
    ).astype("int8")

    if history is not None:
        h = history.copy()
        h["history_batch"] = h["batch"].map(batch_number)
        h["cum_sku"] = pd.to_numeric(h["cum_sku"], errors="coerce")
        h["hit_rate_num"] = h["hit_rate_band"].map(parse_hit_rate)
        h["gmv_num"] = pd.to_numeric(h["gmv_band"], errors="coerce")
        snap = h.drop_duplicates(["shop_id", "history_batch"], keep="last")
        ml = ml.merge(
            snap[["shop_id", "history_batch", "cum_sku", "hit_rate_num", "gmv_num"]],
            left_on=["shop_id", "batch_num"],
            right_on=["shop_id", "history_batch"],
            how="left",
        ).drop(columns=["history_batch"])
    else:
        ml["cum_sku"] = np.nan
        ml["hit_rate_num"] = np.nan
        ml["gmv_num"] = np.nan

    if trend is not None:
        t = trend.copy()
        t["history_batch"] = t["batch"].map(batch_number)
        t["demand_index"] = pd.to_numeric(t["demand_index"], errors="coerce")
        t["supply_count"] = pd.to_numeric(
            t["supply_count"], errors="coerce"
        ).fillna(0)
        t = t.sort_values(
            ["cate_code", "history_batch"], kind="stable"
        ).reset_index(drop=True)
        t["demand_pct_in_batch"] = t.groupby("batch")[
            "demand_index"
        ].rank(pct=True)
        t["supply_pct_in_batch"] = t.groupby("batch")[
            "supply_count"
        ].rank(pct=True)
        t["_supply_log"] = np.log1p(t["supply_count"].clip(lower=0))
        t["supply_log_change"] = t.groupby("cate_code")["_supply_log"].diff()
        t["supply_demand_balance"] = np.log1p(
            t["demand_index"].clip(lower=0)
        ) - t["_supply_log"]
        snap = t.drop_duplicates(["cate_code", "history_batch"], keep="last")
        ml = ml.merge(
            snap[[
                "cate_code", "history_batch", "demand_index", "supply_count",
                "demand_pct_in_batch", "supply_pct_in_batch",
                "supply_log_change", "supply_demand_balance",
            ]],
            left_on=["cate_code", "batch_num"],
            right_on=["cate_code", "history_batch"],
            how="left",
        ).drop(columns=["history_batch"])
    else:
        ml["demand_index"] = np.nan
        ml["supply_count"] = np.nan

    for column in (
        "cum_sku", "hit_rate_num", "gmv_num", "demand_index", "supply_count",
        "demand_pct_in_batch", "supply_pct_in_batch", "supply_log_change",
        "supply_demand_balance",
    ):
        if column not in ml:
            ml[column] = np.nan
    ml["cum_sku_missing"] = ml["cum_sku"].isna().astype("int8")
    ml["hit_rate_missing"] = ml["hit_rate_num"].isna().astype("int8")
    ml["gmv_missing"] = ml["gmv_num"].isna().astype("int8")
    ml["supply_count"] = np.log1p(ml["supply_count"].clip(lower=0))

    ml["demand_missing"] = ml["demand_index"].isna().astype("int8")
    ml["follow_minus_onsale"] = ml["follow_band_num"] - ml["onsale_band_num"]
    batch_sizes = ml.groupby("batch_num")["item_id"].transform("size")
    ml["shop_batch_sku_share"] = (
        ml.groupby(["batch_num", "shop_id"])["item_id"].transform("size")
        / batch_sizes
    )
    ml["category_batch_sku_share"] = (
        ml.groupby(["batch_num", "cate_code"])["item_id"].transform("size")
        / batch_sizes
    )
    ml["_shop_main_cate_group"] = (
        ml["shop_main_cate"].fillna("ALL").astype(str).str.strip().replace("", "ALL")
    )
    groups = ["batch_num", "_shop_main_cate_group"]
    ml["group_follow_rank"] = ml.groupby(groups)["follow_band_num"].rank(pct=True)
    ml["group_follow_gap_rank"] = ml.groupby(groups)[
        "follow_minus_onsale"
    ].rank(pct=True)

    ml["category_target_positive"], ml["category_target_relevance"] = category_target_encoding(
        train_frame, ml
    )
    ml["shop_target_positive"] = shop_target_encoding(train_frame, ml)
    ml = ml.sort_values("_row_id", kind="stable").drop(columns="_row_id").reset_index(drop=True)
    if len(ml) != len(frame) or not np.array_equal(
        ml["item_id"].astype(str).to_numpy(), frame["item_id"].astype(str).to_numpy()
    ):
        raise RuntimeError("Feature assembly changed row count or item order")
    return ml


TIER_SCORE = TIER_VALUE


def adversarial_auc(train, test):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    columns = [
        "cate_code", "cate_group", "shop_id", "supplier_id", "supplier_region",
        "fulfillment_mode", "price", "has_price_ref", "n_attr_rows",
        "n_attr_types", "is_complete", "is_similar", "listing_batch",
        "score_band", "onsale_band", "follow_band", "is_old_shop",
        "is_fashion_shop", "is_quality_shop", "is_potential_shop",
        "is_kol_shop", "is_mid_price_shop", "shop_level",
        "shop_main_cate", "supplier_layer",
    ]
    frame = pd.concat([
        train[columns].assign(_domain=0),
        test[columns].assign(_domain=1),
    ], ignore_index=True)
    y = frame.pop("_domain").to_numpy()
    X = frame.copy()
    for column in X:
        if X[column].dtype == "object":
            X[column] = X[column].fillna("UNKNOWN").astype("category").cat.codes
        else:
            X[column] = pd.to_numeric(X[column], errors="coerce").fillna(-1)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    model = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.05,
        random_state=SEED,
    )
    probabilities = cross_val_predict(
        model, X, y, cv=cv, method="predict_proba", n_jobs=1
    )[:, 1]
    return float(roc_auc_score(y, probabilities))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.normpath(os.path.join(here, "data"))
    art_dir = os.path.normpath(os.path.join(here, "artifacts"))
    os.makedirs(art_dir, exist_ok=True)
    train, test, history, trend, shop_master = discover(data_dir)
    data_quality = validate_source_data(train, test, history, trend)

    train["tier_value"] = train["tier"].map(TIER_SCORE)
    positive = train["tier"].isin(["S", "A"]).to_numpy()
    tier_values = train["tier_value"].to_numpy()

    cate_median = train.groupby("cate_code")["price"].apply(
        lambda value: pd.to_numeric(value, errors="coerce").median()
    )
    train["price"] = pd.to_numeric(train["price"], errors="coerce")
    train["cate_median"] = train["cate_code"].map(cate_median)
    train["price_vs_cate"] = (
        train["price"] / train["cate_median"].replace(0, np.nan) - 1.0
    ).fillna(0)

    train["batch_num"] = train["listing_batch"].map(batch_number)
    shop_first_batch = train.groupby("shop_id")["batch_num"].min()
    train["is_new_shop"] = (
        train["shop_id"].map(shop_first_batch) >= train["batch_num"]
    ).astype(int)
    test["is_new_shop"] = (~test["shop_id"].isin(set(train["shop_id"]))).astype(int)
    cold = train["is_new_shop"].eq(1)

    train["attr_vals"] = train["attr_vals"].fillna("").astype(str)
    train["attr_fill"] = train["attr_vals"].str.strip().ne("").astype(int)
    train["attr_len"] = train["attr_vals"].str.len()

    ml_train = build_ml_ready(train, train, history, trend)
    ml_test = build_ml_ready(test, train, history, trend)
    ml_feature_columns = [
        "price", "price_log", "cate_price_median", "price_missing",
        "price_vs_cate_median", "cate_price_median_fallback", "n_attr_rows",
        "n_attr_types", "has_attr", "attr_len", "has_price_ref", "is_complete",
        "is_old_shop", "is_fashion_shop", "is_quality_shop",
        "is_potential_shop", "is_kol_shop", "is_mid_price_shop", "batch_num",
        "cum_sku", "cum_sku_missing", "hit_rate_num", "hit_rate_missing",
        "gmv_num", "gmv_missing", "demand_index", "demand_missing",
        "supply_count", "demand_pct_in_batch", "supply_pct_in_batch",
        "supply_log_change", "supply_demand_balance",
        "shop_batch_sku_share", "category_batch_sku_share",
        "group_follow_rank", "group_follow_gap_rank", "follow_minus_onsale",
        "category_target_positive", "category_target_relevance",
        "shop_target_positive", "onsale_band_num", "follow_band_num",
        "attr_fill", "attr_text_len", "cate_code", "cate_group",
        "shop_main_cate", "supplier_region", "fulfillment_mode", "shop_level",
        "supplier_layer", "score_band", "onsale_band", "follow_band",
    ]
    ml_train_output = ml_train[["item_id", "tier"] + ml_feature_columns].copy()
    ml_test_output = ml_test[["item_id"] + ml_feature_columns].copy()
    ml_train_output.to_csv(
        os.path.join(art_dir, "ml_ready_train.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    ml_test_output.to_csv(
        os.path.join(art_dir, "ml_ready_test.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    report = []
    candidates = {
        column: ml_train[column]
        for column in (
            "price_vs_cate_median", "price_missing", "attr_fill", "attr_text_len",
            "n_attr_rows", "n_attr_types", "cum_sku", "hit_rate_num",
            "category_target_positive", "category_target_relevance",
            "shop_target_positive", "demand_index", "supply_count",
            "is_new_shop",
        )
    }

    for name, values in candidates.items():
        values = np.asarray(values)
        valid = np.isfinite(values)
        if valid.sum() < 20:
            continue
        metrics = auc_spearman(values, positive, tier_values)
        old_values = values[~cold.to_numpy()]
        old_positive = positive[~cold.to_numpy()]
        cold_values = values[cold.to_numpy()]
        cold_positive = positive[cold.to_numpy()]
        old_metrics = auc_spearman(old_values, old_positive, tier_values[~cold.to_numpy()])
        cold_metrics = auc_spearman(cold_values, cold_positive, tier_values[cold.to_numpy()])
        report.append({
            "feature": name,
            "all_auc": metrics["auc"],
            "all_spearman": metrics["spearman"],
            "old_shop_auc": old_metrics["auc"],
            "cold_shop_auc": cold_metrics["auc"],
            "cold_rows": int(cold.sum()),
        })

    report_frame = pd.DataFrame(report).sort_values(
        "all_auc", ascending=False, na_position="last"
    )
    report_frame.to_csv(
        os.path.join(art_dir, "assumption_feature_report.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    # B01–B04 → last labeled batch. Decision threshold is fixed at 0.
    batches = sorted(train["listing_batch"].unique(), key=batch_number)
    hold_batch = batches[-1]
    validation_metrics = None
    if len(batches) >= 4:
        try:
            import tempfile
            import predict as predictor

            benchmark_full = train.copy()
            with tempfile.TemporaryDirectory(prefix="o1_b05_") as temp_dir:
                train_b05 = benchmark_full[
                    benchmark_full["listing_batch"].isin(
                        ["B01", "B02", "B03", "B04"]
                    )
                ].copy()
                test_b05 = benchmark_full[
                    benchmark_full["listing_batch"].eq("B05")
                ].drop(columns=["tier"]).copy()
                train_b05.to_csv(
                    os.path.join(temp_dir, "train.csv"),
                    index=False,
                    encoding="utf-8-sig",
                )
                test_b05.to_csv(
                    os.path.join(temp_dir, "test.csv"),
                    index=False,
                    encoding="utf-8-sig",
                )
                history.to_csv(
                    os.path.join(temp_dir, "shop_hist_monthly.csv"),
                    index=False,
                    encoding="utf-8-sig",
                )
                trend.to_csv(
                    os.path.join(temp_dir, "category_trend.csv"),
                    index=False,
                    encoding="utf-8-sig",
                )

                model_train, model_test, numeric, categorical = (
                    predictor.prepare_dataset(temp_dir)
                )
                cost_allow, cost_reject = predictor.load_cost_vectors(temp_dir)
                _, probabilities, _returned_lambda, engine = (
                    predictor.train_predict_ensemble(
                        model_train,
                        model_test,
                        numeric,
                        categorical,
                        cost_allow,
                        cost_reject,
                    )
                )
                if _returned_lambda != 0.0:
                    raise RuntimeError("decision lambda must stay 0, got %s" % _returned_lambda)
                margins = probabilities @ (cost_reject - cost_allow)
                decisions = np.where(margins >= 0.0, "放行", "驳回")

            b05_truth = benchmark_full[
                benchmark_full["listing_batch"].eq("B05")
            ].copy()
            predicted_b05 = pd.DataFrame({
                "item_id": test_b05["item_id"].astype(str),
                "decision": decisions,
            })
            b05_rows = b05_truth.merge(
                predicted_b05,
                on="item_id",
                how="inner",
                validate="one_to_one",
            )
            if len(b05_rows) != len(b05_truth):
                raise RuntimeError("B05 predictions lost item_id coverage")
            b05_tiers = b05_rows["tier"].tolist()
            b05_decisions = b05_rows["decision"].tolist()
            costs = {
                "S": {"放行": 0.0, "驳回": 12.0},
                "A": {"放行": 0.0, "驳回": 8.0},
                "B": {"放行": 2.0, "驳回": 2.0},
                "C": {"放行": 3.0, "驳回": 0.0},
                "D": {"放行": 4.0, "驳回": 0.0},
            }
            model_loss = float(np.mean([
                costs[tier][decision]
                for tier, decision in zip(b05_tiers, b05_decisions)
            ]))
            all_allow_loss = float(np.mean([
                costs[tier]["放行"] for tier in b05_tiers
            ]))
            all_reject_loss = float(np.mean([
                costs[tier]["驳回"] for tier in b05_tiers
            ]))
            floor_decisions = np.where(
                b05_rows["fulfillment_mode"].astype(str) == "全托管",
                "放行",
                "驳回",
            )
            fulfillment_baseline_loss = float(np.mean([
                costs[tier][decision]
                for tier, decision in zip(b05_tiers, floor_decisions)
            ]))
            validation_metrics = {
                "rows": len(b05_rows),
                "engine": engine,
                "decision_lambda": 0.0,
                "model_mean_cost": model_loss,
                "all_allow_mean_cost": all_allow_loss,
                "all_reject_mean_cost": all_reject_loss,
                "fulfillment_baseline_mean_cost": fulfillment_baseline_loss,
                "best_constant_baseline_mean_cost": min(
                    all_allow_loss, all_reject_loss
                ),
                "beats_best_constant_baseline": model_loss
                < min(all_allow_loss, all_reject_loss),
                "beats_fulfillment_baseline": model_loss
                < fulfillment_baseline_loss,
                "allow_rate": float(np.mean(
                    np.asarray(b05_decisions) == "放行"
                )),
                "tier_counts": b05_rows["tier"].value_counts().to_dict(),
            }
        except Exception as exc:
            raise RuntimeError("Temporal multiclass validation failed") from exc

    adversarial = adversarial_auc(train, test)
    summary = {
        "hold_batch": hold_batch,
        "decision_lambda": 0.0,
        "protocol": "train all labeled batches before the last one; lambda fixed at 0",
        "b05_expected_cost_validation": validation_metrics,
        "adversarial_train_test_auc": adversarial,
        "train_rows": len(train),
        "test_rows": len(test),
        "test_cold_shop_rows": int(test["is_new_shop"].sum()),
        "data_quality": data_quality,
    }
    pd.Series(summary).to_json(
        os.path.join(art_dir, "assumption_validation_summary.json"),
        force_ascii=False,
        indent=2,
    )

    print(report_frame.to_string(index=False))
    print("SUMMARY")
    print(pd.Series(summary).to_string())


if __name__ == "__main__":
    main()
