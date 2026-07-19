"""
Проверка качества на двух временных окнах.
Окно A: обучение 07-17.04, проверка 18-22.04.
Окно B: обучение 07-12.04, проверка 13-17.04.
Обучает бустинги на каждом окне, берёт предсказания TabICL из precomputed/,
печатает Daily AP каждого семейства и финальной модели.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import TARGET, feature_columns, load_data
from src.features import add_event_features, build_event_features
from src.metrics import daily_average_precision
from src.model import categorical_columns, fit_catboost, fit_lightgbm

ROOT = Path(__file__).resolve().parents[1]
LGB_SEEDS = [42, 7, 2026, 555, 1313]
CB_SEEDS = [42, 7, 2026]
TABICL_POOL_WEIGHTS = {"v1": 9, "v2": 5, "fb": 3}
BLEND_WEIGHTS_BY_SOURCE = {
    "CRM": (0.25, 0.20, 0.55),
    "Model": (0.10, 0.10, 0.80),
    "Perf": (0.15, 0.15, 0.70),
}
POWER = 3


def day_rank(dates, scores) -> np.ndarray:
    return pd.Series(np.asarray(scores)).groupby(np.asarray(dates)).rank(pct=True).values


def tabicl_rank(valid: pd.DataFrame, window: str, path: Path, variant: int | None = None) -> np.ndarray:
    scores = pd.read_csv(path)
    scores = scores[scores["window"] == window]
    if variant is not None:
        scores = scores[scores["variant"] == variant]
    mean_scores = scores.groupby("lead_id")["score"].mean().reset_index()
    merged = valid[["lead_id"]].merge(mean_scores, on="lead_id", how="left")
    assert merged["score"].notna().all(), f"нет скоров {path.name} для окна {window}"
    return day_rank(valid["assignment_date"], merged["score"].values)


def main() -> None:
    train, test, events = load_data(ROOT / "data")
    all_leads = pd.concat([train[["lead_id", "assignment_ts"]], test[["lead_id", "assignment_ts"]]])
    event_feats = build_event_features(all_leads, events)
    train_ext = add_event_features(train, event_feats)
    test_ext = add_event_features(test, event_feats)

    features = [f for f in feature_columns(train_ext, test_ext) if f not in ("assignment_weekday", "is_weekend")]
    cat_cols = categorical_columns(train_ext, features)

    dates = sorted(train_ext["assignment_date"].unique())
    windows = {"A": (dates[:11], dates[11:]), "B": (dates[:6], dates[6:11])}

    for w, (train_dates, valid_dates) in windows.items():
        tr = train_ext[train_ext["assignment_date"].isin(train_dates)]
        va = train_ext[train_ext["assignment_date"].isin(valid_dates)].reset_index(drop=True)
        dap = lambda s: daily_average_precision(va["assignment_date"], va[TARGET], s)

        lgb_scores = np.mean(
            [fit_lightgbm(tr, va, features, cat_cols, random_state=s)[1] for s in LGB_SEEDS], axis=0)
        cb_scores = np.mean(
            [fit_catboost(tr, va, features, cat_cols, random_seed=s)[1] for s in CB_SEEDS], axis=0)

        pw = TABICL_POOL_WEIGHTS
        icl_pool = (
            pw["v1"] * tabicl_rank(va, w, ROOT / "precomputed" / "tabicl_v1_scores.csv")
            + pw["v2"] * tabicl_rank(va, w, ROOT / "precomputed" / "tabicl_v2_scores.csv")
            + pw["fb"] * tabicl_rank(va, w, ROOT / "precomputed" / "tabicl_fb_scores.csv", variant=0)
        ) / sum(pw.values())

        ranks = {
            "lgb": day_rank(va["assignment_date"], lgb_scores),
            "cb": day_rank(va["assignment_date"], cb_scores),
            "icl": icl_pool,
        }
        blend = np.zeros(len(va))
        for source, (wl, wc, wt) in BLEND_WEIGHTS_BY_SOURCE.items():
            mask = (va["lead_source"] == source).values
            power_sum = wl * ranks["lgb"] ** POWER + wc * ranks["cb"] ** POWER + wt * ranks["icl"] ** POWER
            blend[mask] = (power_sum ** (1 / POWER))[mask]

        print(f"окно {w}: lightgbm={dap(lgb_scores):.4f}  catboost={dap(cb_scores):.4f}  "
              f"tabicl-пул={dap(icl_pool):.4f}  БЛЕНД={dap(blend):.4f}")


if __name__ == "__main__":
    main()
