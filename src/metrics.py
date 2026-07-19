'''
Вычисление метрики
'''


import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def daily_average_precision(dates, y_true, scores) -> float:
    df = pd.DataFrame({"date": np.asarray(dates), "y": np.asarray(y_true), "s": np.asarray(scores)})
    daily_ap = [
        average_precision_score(day["y"], day["s"])
        for _, day in df.groupby("date")
        if day["y"].sum() > 0
    ]
    return float(np.mean(daily_ap))
