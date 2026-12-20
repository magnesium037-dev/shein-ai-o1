#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rolling temporal validation for the current predict.py ensemble.

Folds use every labeled batch before the holdout. B06 has no tier, so it is not a fold.
Decision lambda stays 0. The two variants are the production rank blend and the same model with LambdaMART removed.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import predict as predictor

GAIN = {"S": 15.0, "A": 7.0, "B": 3.0, "C": 1.0, "D": 0.0}
COST = {
    "S": {"放行": 0.0, "驳回": 12.0},
    "A": {"放行": 0.0, "驳回": 8.0},
    "B": {"放行": 2.0, "驳回": 2.0},
    "C": {"放行": 3.0, "驳回": 0.0},
    "D": {"放行": 4.0, "驳回": 0.0},
}


def batch_number(value) -> int:
    return int(predictor.parse_batch_num(value))


def dcg_at_k(gains: np.ndarray, k: int = 100) -> float:
    g = gains[:k]
    if len(g) == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, len(g) + 2))
    return float(np.dot(g, discounts))


def expected_random_ndcg(gains: np.ndarray, k: int = 100) -> float:
    """Exact position-linear expectation of NDCG@k under uniform random ranking."""
    n = len(gains)
    if n == 0:
        return 0.0
    ideal = dcg_at_k(np.sort(gains)[::-1], k)
    if ideal <= 1e-12:
        return 0.0
    m = min(k, n)
    discounts = 1.0 / np.log2(np.arange(2, m + 2))
    mean_gain = float(np.mean(gains))
    return float(mean_gain * discounts.sum() / ideal)


def adjusted_ndcg(df: pd.DataFrame, score_col: str = "score", k: int = 100) -> float:
    gains = df["gain"].to_numpy(dtype=np.float64)
    if len(np.unique(gains)) <= 1:
        return np.nan
    order = np.lexsort((df["item_id"].astype(str).to_numpy(), -df[score_col].to_numpy()))
    ranked = gains[order]
    ideal = dcg_at_k(np.sort(gains)[::-1], k)
    if ideal <= 1e-12:
        return np.nan
    ndcg = dcg_at_k(ranked, k) / ideal
    exp = expected_random_ndcg(gains, k)
    denom = 1.0 - exp
    if abs(denom) < 1e-12:
        return np.nan
    return float((ndcg - exp) / denom)


def score_submission(truth: pd.DataFrame, pred: pd.DataFrame, train_shop_ids) -> Dict[str, float]:
    rows = truth.merge(pred, on="item_id", how="inner", validate="one_to_one")
    if len(rows) != len(truth):
        raise RuntimeError("prediction coverage mismatch: %d vs %d" % (len(rows), len(truth)))

    rows = rows.copy()
    rows["shop_main_cate"] = rows["shop_main_cate"].fillna("ALL").astype(str).str.strip().replace("", "ALL")
    rows["gain"] = rows["tier"].map(GAIN).astype(float)
    rows["is_cold"] = ~rows["shop_id"].isin(train_shop_ids)

    mean_cost = float(np.mean([
        COST[t][d] for t, d in zip(rows["tier"].tolist(), rows["decision"].tolist())
    ]))
    all_allow = float(np.mean([COST[t]["放行"] for t in rows["tier"].tolist()]))
    all_reject = float(np.mean([COST[t]["驳回"] for t in rows["tier"].tolist()]))
    floor_dec = np.where(rows["fulfillment_mode"].astype(str) == "全托管", "放行", "驳回")
    floor_loss = float(np.mean([
        COST[t][d] for t, d in zip(rows["tier"].tolist(), floor_dec.tolist())
    ]))
    perfect = float(np.mean([
        min(COST[t]["放行"], COST[t]["驳回"]) for t in rows["tier"].tolist()
    ]))
    decision_component = max(0.0, (floor_loss - mean_cost) / (floor_loss - perfect)) if floor_loss > perfect else 0.0

    group_scores = []
    for _, g in rows.groupby("shop_main_cate", sort=False):
        val = adjusted_ndcg(g)
        if np.isfinite(val):
            group_scores.append(val)
    macro_ndcg = float(np.mean(group_scores)) if group_scores else 0.0
    cold = rows[rows["is_cold"]]
    cold_ndcg = adjusted_ndcg(cold) if len(cold) else 0.0
    if not np.isfinite(cold_ndcg):
        cold_ndcg = 0.0
    ndcg_component = 0.8 * macro_ndcg + 0.2 * cold_ndcg
    objective = 0.6 * ndcg_component + 0.4 * decision_component

    return {
        "rows": int(len(rows)),
        "mean_cost": mean_cost,
        "allow_rate": float(np.mean(rows["decision"].to_numpy() == "放行")),
        "all_allow_mean_cost": all_allow,
        "all_reject_mean_cost": all_reject,
        "fulfillment_floor_mean_cost": floor_loss,
        "perfect_mean_cost": perfect,
        "main_category_adjusted_ndcg_macro": macro_ndcg,
        "cold_pool_adjusted_ndcg": float(cold_ndcg),
        "ndcg_component": float(ndcg_component),
        "decision_component": float(decision_component),
        "calculated_objective": float(objective),
        "cold_shop_rows": int(rows["is_cold"].sum()),
    }


def write_fold_datadir(full_train: pd.DataFrame, history: pd.DataFrame, trend: pd.DataFrame,
                       train_batches: List[str], hold_batch: str, temp_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_part = full_train[full_train["listing_batch"].isin(train_batches)].copy()
    hold_part = full_train[full_train["listing_batch"].eq(hold_batch)].copy()
    test_part = hold_part.drop(columns=["tier"])
    train_part.to_csv(os.path.join(temp_dir, "train.csv"), index=False, encoding="utf-8-sig")
    test_part.to_csv(os.path.join(temp_dir, "test.csv"), index=False, encoding="utf-8-sig")
    history.to_csv(os.path.join(temp_dir, "shop_hist_monthly.csv"), index=False, encoding="utf-8-sig")
    trend.to_csv(os.path.join(temp_dir, "category_trend.csv"), index=False, encoding="utf-8-sig")
    return train_part, hold_part


def run_variant(temp_dir: str, hold_truth: pd.DataFrame, train_part: pd.DataFrame,
                use_lambdamart: bool, rank_weight: float) -> Dict:
    t0 = time.time()
    model_train, model_test, numeric, categorical = predictor.prepare_dataset(temp_dir)
    c_allow, c_reject = predictor.load_cost_vectors(temp_dir)
    scores, probs, best_lam, engine = predictor.train_predict_ensemble(
        model_train,
        model_test,
        numeric,
        categorical,
        c_allow,
        c_reject,
        use_lambdamart=use_lambdamart,
        rank_score_weight=rank_weight,
    )
    # Production decision rule: fixed Bayes lambda=0.
    lam_used = 0.0
    margins = probs @ (c_reject - c_allow)
    decisions = np.where(margins >= lam_used, "放行", "驳回")
    pred = pd.DataFrame({
        "item_id": model_test["item_id"].astype(str),
        "score": scores.astype(float),
        "decision": decisions,
    })
    metrics = score_submission(hold_truth, pred, set(train_part["shop_id"].astype(str)))
    metrics.update({
        "engine": engine,
        "use_lambdamart": use_lambdamart,
        "rank_score_weight": rank_weight,
        "best_lambda": float(best_lam),
        "lambda_used": float(lam_used),
        "elapsed_sec": round(time.time() - t0, 2),
    })
    return metrics


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.normpath(os.path.join(here, "data"))
    art_dir = os.path.normpath(os.path.join(here, "artifacts"))
    os.makedirs(art_dir, exist_ok=True)
    full_train, _test, history, trend = predictor.discover_tables(data_dir)
    batches = sorted(full_train["listing_batch"].unique(), key=batch_number)
    print("[Rolling] labeled batches:", batches)

    folds = []
    # B01–B02 → B03, B01–B03 → B04, B01–B04 → B05
    for hold in ("B03", "B04", "B05"):
        if hold not in batches:
            continue
        hold_n = batch_number(hold)
        train_batches = [b for b in batches if batch_number(b) < hold_n]
        if len(train_batches) < 2:
            continue
        folds.append((train_batches, hold))

    variants = [
        {"name": "production_rank020_within_cate", "use_lambdamart": True, "rank_weight": 0.20},
        {"name": "ablation_no_rank", "use_lambdamart": False, "rank_weight": 0.0},
    ]

    results = {
        "cost_matrix": COST,
        "gain": GAIN,
        "decision_lambda": 0.0,
        "cold_shop": "shop_id absent from the fold training rows",
        "quantile_match": "within shop_main_cate; singleton groups keep the probability score",
        "rank_group": ["listing_batch", "shop_main_cate"],
        "folds": [],
    }
    for train_batches, hold in folds:
        print("=" * 72)
        print("[Fold] train=%s hold=%s" % (train_batches, hold))
        fold_entry = {
            "train_batches": train_batches,
            "hold_batch": hold,
            "variants": {},
        }
        with tempfile.TemporaryDirectory(prefix="o1_roll_") as temp_dir:
            train_part, hold_part = write_fold_datadir(
                full_train, history, trend, train_batches, hold, temp_dir
            )
            fold_entry["train_rows"] = int(len(train_part))
            fold_entry["hold_rows"] = int(len(hold_part))
            for variant in variants:
                print("-" * 40, variant["name"])
                metrics = run_variant(
                    temp_dir,
                    hold_part,
                    train_part,
                    use_lambdamart=variant["use_lambdamart"],
                    rank_weight=variant["rank_weight"],
                )
                fold_entry["variants"][variant["name"]] = metrics
                print(
                    "[Result] obj=%.5f cost=%.4f ndcg=%.4f dec=%.4f allow=%.3f"
                    % (
                        metrics["calculated_objective"],
                        metrics["mean_cost"],
                        metrics["ndcg_component"],
                        metrics["decision_component"],
                        metrics["allow_rate"],
                    )
                )
        results["folds"].append(fold_entry)

    out_path = os.path.join(art_dir, "rolling_validation_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("[Wrote]", out_path)


if __name__ == "__main__":
    main()
