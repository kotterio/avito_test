'''
Задаются списки служебных колонок (id, времена, target)
load_data — читает train.csv, test.csv, events.csv
time_split — делит train, последние 5 дней на валидацию (использую для ранней остановки бустингов), остальное на обучение.
feature_columns — возвращает список колонок-признаков
'''


from pathlib import Path

import pandas as pd

TARGET = "target"
ID_COLUMNS = {"lead_id", "user_id"}
TIME_COLUMNS = {"assignment_ts", "assignment_date"}
NON_FEATURE_COLUMNS = ID_COLUMNS | TIME_COLUMNS | {TARGET}


def load_data(data_dir: str | Path):
    data_dir = Path(data_dir)
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    events = pd.read_csv(data_dir / "events.csv", parse_dates=["event_ts"])
    for df in (train, test):
        df["assignment_ts"] = pd.to_datetime(df["assignment_ts"])
    return train, test, events


def time_split(train: pd.DataFrame, n_valid_days: int = 5):
    dates = sorted(train["assignment_date"].unique())
    valid_dates = set(dates[-n_valid_days:])
    is_valid = train["assignment_date"].isin(valid_dates)
    return train[~is_valid].copy(), train[is_valid].copy()


def feature_columns(train: pd.DataFrame, test: pd.DataFrame) -> list[str]:
    return [c for c in train.columns if c not in NON_FEATURE_COLUMNS and c in test.columns]
