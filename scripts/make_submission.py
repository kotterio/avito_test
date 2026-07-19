"""
Строит 226 признаков (базовые и из событий, без weekday/is_weekend).
Обучает 5 LightGBM + 3 CatBoost. Читает предсказания TabICL из precomputed и смешивает три версии (9:5:3).
Переводит всё в ранги внутри дня и смешивает степенным средним (p=3)
с весами, зависящими от источника лида (CRM,Model,Perf).Записывает submission.csv.
Все сиды зафиксированы
"""

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import TARGET, feature_columns, load_data, time_split
from src.features import add_event_features, build_event_features
from src.model import (
    CATBOOST_PARAMS,
    LGBM_PARAMS,
    categorical_columns,
    catboost_frame,
    fit_catboost,
    fit_lightgbm,
)

ROOT = Path(__file__).resolve().parents[1]
LGB_SEEDS = [42, 7, 2026, 555, 1313]
CB_SEEDS = [42, 7, 2026]
TABICL_FILES = {
    "v1": ROOT / "precomputed" / "tabicl_v1_scores.csv",
    "v2": ROOT / "precomputed" / "tabicl_v2_scores.csv",
    "fb": ROOT / "precomputed" / "tabicl_fb_scores.csv",
}
TABICL_POOL_WEIGHTS = {"v1": 9, "v2": 5, "fb": 3}
BLEND_WEIGHTS_BY_SOURCE = {
    "CRM": (0.25, 0.20, 0.55),
    "Model": (0.10, 0.10, 0.80),
    "Perf": (0.15, 0.15, 0.70),
}
POWER = 3


def day_rank(df: pd.DataFrame, scores) -> pd.Series:
    return pd.Series(scores, index=df.index).groupby(df["assignment_date"]).rank(pct=True)


def tabicl_version_rank(test_ext: pd.DataFrame, path: Path, variant: int | None = None) -> pd.Series:
    scores = pd.read_csv(path)
    scores = scores[scores["window"] == "test"]
    if variant is not None:
        scores = scores[scores["variant"] == variant]
    mean_scores = scores.groupby("lead_id")["score"].mean().reset_index()
    merged = test_ext[["lead_id"]].merge(mean_scores, on="lead_id", how="left")
    assert merged["score"].notna().all(), f"не все тестовые лиды получили скоры из {path.name}"
    return day_rank(test_ext, merged["score"].values)


def main() -> None:
    train, test, events = load_data(ROOT / "data")
    all_leads = pd.concat([train[["lead_id", "assignment_ts"]], test[["lead_id", "assignment_ts"]]])
    event_feats = build_event_features(all_leads, events)
    train_ext = add_event_features(train, event_feats)
    test_ext = add_event_features(test, event_feats)

    features = feature_columns(train_ext, test_ext)
    features = [f for f in features if f not in ("assignment_weekday", "is_weekend")]
    cat_cols = categorical_columns(train_ext, features)
    print(f"признаков: {len(features)}")

    x_full = train_ext[features].copy()
    x_test_lgb = test_ext[features].copy()
    for c in cat_cols:
        x_full[c] = x_full[c].astype("category")
        x_test_lgb[c] = x_test_lgb[c].astype(x_full[c].dtype)
    x_full_cb = catboost_frame(train_ext, features, cat_cols)
    x_test_cb = catboost_frame(test_ext, features, cat_cols)
    train_part, valid = time_split(train_ext, n_valid_days=5)

    lgb_test = []
    for seed in LGB_SEEDS:
        tuned, _ = fit_lightgbm(train_part, valid, features, cat_cols, random_state=seed)
        final = lgb.LGBMClassifier(random_state=seed, **{**LGBM_PARAMS, "n_estimators": tuned.best_iteration_})
        final.fit(x_full, train_ext[TARGET])
        lgb_test.append(final.predict_proba(x_test_lgb)[:, 1])
    print(f"lightgbm: {len(LGB_SEEDS)} сидов обучено")

    cb_test = []
    for seed in CB_SEEDS:
        tuned, _ = fit_catboost(train_part, valid, features, cat_cols, random_seed=seed)
        params = {**CATBOOST_PARAMS, "iterations": max(tuned.get_best_iteration(), 1)}
        params.pop("early_stopping_rounds")
        final = CatBoostClassifier(random_seed=seed, cat_features=cat_cols, **params)
        final.fit(x_full_cb, train_ext[TARGET])
        cb_test.append(final.predict_proba(x_test_cb)[:, 1])
    print(f"catboost: {len(CB_SEEDS)} сидов обучено")

    w = TABICL_POOL_WEIGHTS
    icl_pool = (
        w["v1"] * tabicl_version_rank(test_ext, TABICL_FILES["v1"])
        + w["v2"] * tabicl_version_rank(test_ext, TABICL_FILES["v2"])
        + w["fb"] * tabicl_version_rank(test_ext, TABICL_FILES["fb"], variant=0)
    ) / sum(w.values())

    ranks = {
        "lgb": day_rank(test_ext, np.mean(lgb_test, axis=0)),
        "cb": day_rank(test_ext, np.mean(cb_test, axis=0)),
        "icl": icl_pool,
    }
    assert (test_ext["lead_source"].isin(BLEND_WEIGHTS_BY_SOURCE)).all(), "неизвестный lead_source в тесте"
    blend_test = pd.Series(0.0, index=test_ext.index)
    for source, (wl, wc, wt) in BLEND_WEIGHTS_BY_SOURCE.items():
        mask = test_ext["lead_source"] == source
        power_sum = wl * ranks["lgb"] ** POWER + wc * ranks["cb"] ** POWER + wt * ranks["icl"] ** POWER
        blend_test[mask] = (power_sum ** (1 / POWER))[mask]

    submission = pd.DataFrame({
        "lead_id": test_ext["lead_id"].astype(str),
        "score": blend_test.values,
    })

    sample = pd.read_csv(ROOT / "sample_submission.csv")
    assert list(submission.columns) == ["lead_id", "score"]
    assert len(submission) == len(test)
    assert submission["lead_id"].is_unique
    assert set(submission["lead_id"]) == set(sample["lead_id"])
    assert submission["score"].between(0, 1).all()

    out_path = ROOT / "submission.csv"
    submission.to_csv(out_path, index=False)
    print(f"записан {out_path}: {len(submission)} строк, score в [{submission['score'].min():.4f}, {submission['score'].max():.4f}]")


if __name__ == "__main__":
    main()
