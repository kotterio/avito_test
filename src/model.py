"""
Конфигурации и обучение двух бустингов.
"""


import lightgbm as lgb
import pandas as pd
from catboost import CatBoostClassifier

from src.data import TARGET

LGBM_PARAMS = dict(
    n_estimators=3000,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=40,
    colsample_bytree=0.8,
    subsample=0.9,
    subsample_freq=1,
    reg_lambda=1.0,
    verbose=-1,
)


def categorical_columns(df: pd.DataFrame, features: list[str]) -> list[str]:
    return [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]


def fit_lightgbm(train_part, valid, features, cat_cols, random_state=42):
    x_train = train_part[features].copy()
    x_valid = valid[features].copy()
    for c in cat_cols:
        x_train[c] = x_train[c].astype("category")
        x_valid[c] = x_valid[c].astype(x_train[c].dtype)

    model = lgb.LGBMClassifier(random_state=random_state, **LGBM_PARAMS)
    model.fit(
        x_train, train_part[TARGET],
        eval_set=[(x_valid, valid[TARGET])],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(200, verbose=False)],
    )
    return model, model.predict_proba(x_valid)[:, 1]


CATBOOST_PARAMS = dict(
    iterations=3000,
    learning_rate=0.03,
    depth=6,
    l2_leaf_reg=5,
    eval_metric="PRAUC",
    early_stopping_rounds=200,
    verbose=0,
)


def catboost_frame(df: pd.DataFrame, features: list[str], cat_cols: list[str]) -> pd.DataFrame:
    x = df[features].copy()
    for c in cat_cols:
        x[c] = x[c].fillna("nan").astype(str)
    return x


def fit_catboost(train_part, valid, features, cat_cols, random_seed=42):
    x_train = catboost_frame(train_part, features, cat_cols)
    x_valid = catboost_frame(valid, features, cat_cols)
    model = CatBoostClassifier(random_seed=random_seed, cat_features=cat_cols, **CATBOOST_PARAMS)
    model.fit(x_train, train_part[TARGET], eval_set=(x_valid, valid[TARGET]))
    return model, model.predict_proba(x_valid)[:, 1]
