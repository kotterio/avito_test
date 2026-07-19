'''
Предсказания трансформера TabICL (запускала на Colab).
TabICL не дообучается на наших данных,а получает train как контекст и предсказывает за один проход
Считает 9 прогонов: v1 (все признаки, 3 сида), v2 (без дня недели, 5 сидов),
fb (случайные 75% признаков). Каждый прогон — для окон A, B и теста
'''

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import OrdinalEncoder
from tabicl import TabICLClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import TARGET, feature_columns, load_data
from src.features import add_event_features, build_event_features
from src.model import categorical_columns

ROOT = Path(__file__).resolve().parents[1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def run_jobs(train_ext, test_ext, features, cat_cols, seeds, label):
    dates = sorted(train_ext["assignment_date"].unique())
    jobs = {"A": (dates[:11], dates[11:]), "B": (dates[:6], dates[6:11]), "test": (dates, None)}
    out = []
    for seed in seeds:
        for name, (train_dates, valid_dates) in jobs.items():
            tr = train_ext[train_ext["assignment_date"].isin(train_dates)]
            pr = test_ext if name == "test" else train_ext[train_ext["assignment_date"].isin(valid_dates)]
            enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)

            def prep(df, fit=False):
                x = df[features].copy()
                cats = x[cat_cols].astype(str)
                x[cat_cols] = enc.fit_transform(cats) if fit else enc.transform(cats)
                return x.astype(np.float32).values

            clf = TabICLClassifier(device=DEVICE, random_state=seed)
            clf.fit(prep(tr, fit=True), tr[TARGET].values)
            scores = clf.predict_proba(prep(pr))[:, 1]
            out.append(pd.DataFrame({"lead_id": pr["lead_id"].values, "window": name,
                                     "seed": seed, "score": scores}))
            print(f"{label} seed {seed}, {name}: готово", flush=True)
    return pd.concat(out, ignore_index=True)


def main() -> None:
    train, test, events = load_data(ROOT / "data")
    all_leads = pd.concat([train[["lead_id", "assignment_ts"]], test[["lead_id", "assignment_ts"]]])
    event_feats = build_event_features(all_leads, events)
    train_ext = add_event_features(train, event_feats)
    test_ext = add_event_features(test, event_feats)

    features_v1 = feature_columns(train_ext, test_ext)
    features_v2 = [f for f in features_v1 if f not in ("assignment_weekday", "is_weekend")]
    out_dir = ROOT / "precomputed"
    out_dir.mkdir(exist_ok=True)
    print(f"устройство: {DEVICE}; признаков v1={len(features_v1)}, v2={len(features_v2)}")

    v1 = run_jobs(train_ext, test_ext, features_v1, categorical_columns(train_ext, features_v1),
                  seeds=[42, 7, 2026], label="v1")
    v1.to_csv(out_dir / "tabicl_v1_scores.csv", index=False)

    v2 = run_jobs(train_ext, test_ext, features_v2, categorical_columns(train_ext, features_v2),
                  seeds=[42, 7, 2026, 555, 1313], label="v2")
    v2.to_csv(out_dir / "tabicl_v2_scores.csv", index=False)
    rng = np.random.default_rng(123)
    perm = rng.permutation(len(features_v2))
    quarters = np.array_split(perm, 4)
    fb_parts = []
    for vi, quarter in enumerate(quarters):
        feats = [features_v2[i] for i in perm if i not in set(quarter)]
        part = run_jobs(train_ext, test_ext, feats, categorical_columns(train_ext, feats),
                        seeds=[42], label=f"fb{vi}")
        fb_parts.append(part.drop(columns=["seed"]).assign(variant=vi))
    pd.concat(fb_parts, ignore_index=True).to_csv(out_dir / "tabicl_fb_scores.csv", index=False)


if __name__ == "__main__":
    main()
