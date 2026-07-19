"""
Добавление признаков из лога событий (подробно какие в readme)
"""

import numpy as np
import pandas as pd

EVENT_TYPES = ["item_view", "search", "favorite", "chat_open", "call_click"]
HOT_TYPES = ["call_click", "chat_open"]

RECENT_WINDOWS_HOURS = {"1d": 24, "3d": 72, "7d": 168}


def build_event_features(leads: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    ev = events.merge(leads[["lead_id", "assignment_ts"]], on="lead_id", how="inner")
    ev = ev[ev["event_ts"] < ev["assignment_ts"]].copy()
    leak = ev.groupby("lead_id").agg(last_ev=("event_ts", "max"), ats=("assignment_ts", "first"))
    assert (leak["last_ev"] < leak["ats"]).all(), "в признаки попали события после назначения"

    ev["hours_before"] = (ev["assignment_ts"] - ev["event_ts"]).dt.total_seconds() / 3600
    ev["event_date"] = ev["event_ts"].dt.date
    ev["is_hot"] = ev["event_type"].isin(HOT_TYPES)
    ev = ev.sort_values("event_ts")

    g = ev.groupby("lead_id")
    feats = pd.DataFrame(index=g.size().index)

    feats["ev_total_cnt"] = g.size()
    feats["ev_days_active"] = g["event_date"].nunique()
    feats["ev_history_hours"] = g["hours_before"].max()
    feats["ev_per_day"] = feats["ev_total_cnt"] / (feats["ev_history_hours"] / 24).clip(lower=1)

    cnt_by_type = ev.groupby(["lead_id", "event_type"]).size().unstack(fill_value=0)
    for t in EVENT_TYPES:
        feats[f"ev_{t}_cnt"] = cnt_by_type.get(t, 0)
    feats["ev_hours_since_any"] = g["hours_before"].min()
    since_by_type = ev.groupby(["lead_id", "event_type"])["hours_before"].min().unstack()
    for t in EVENT_TYPES:
        feats[f"ev_hours_since_{t}"] = since_by_type.get(t, np.nan)

    for name, hours in RECENT_WINDOWS_HOURS.items():
        recent = ev[ev["hours_before"] <= hours]
        feats[f"ev_cnt_{name}"] = recent.groupby("lead_id").size()
    feats[["ev_cnt_1d", "ev_cnt_3d", "ev_cnt_7d"]] = feats[["ev_cnt_1d", "ev_cnt_3d", "ev_cnt_7d"]].fillna(0)
    feats["ev_share_7d"] = feats["ev_cnt_7d"] / feats["ev_total_cnt"]

    feats["ev_hot_share"] = g["is_hot"].mean()
    feats["ev_hot_cnt_7d"] = ev[ev["hours_before"] <= 168].groupby("lead_id")["is_hot"].sum()
    feats["ev_hot_cnt_7d"] = feats["ev_hot_cnt_7d"].fillna(0)
    feats["ev_price_mean"] = g["item_price_log"].mean()
    feats["ev_price_std"] = g["item_price_log"].std()
    feats["ev_price_range"] = g["item_price_log"].max() - g["item_price_log"].min()
    feats["ev_price_last"] = g["item_price_log"].last()
    feats["ev_last_event_type"] = g["event_type"].last()
    feats["ev_src_slot_nunique"] = g["src_slot"].nunique()
    feats["ev_ctx_seq_nunique"] = g["ctx_seq"].nunique()
    feats["ev_last_ctx_seq"] = g["ctx_seq"].last()
    ev["decay_w"] = np.power(0.5, ev["hours_before"] / 72)
    feats["ev_decay_total"] = ev.groupby("lead_id")["decay_w"].sum()
    decay_by_type = ev.groupby(["lead_id", "event_type"])["decay_w"].sum().unstack()
    for t in EVENT_TYPES:
        feats[f"ev_decay_{t}"] = decay_by_type.get(t, np.nan)
    feats["ev_decay_hot"] = ev[ev["is_hot"]].groupby("lead_id")["decay_w"].sum()
    gaps = ev.groupby("lead_id")["event_ts"].diff().dt.total_seconds() / 3600
    ev["gap_h"] = gaps
    feats["ev_gap_mean"] = ev.groupby("lead_id")["gap_h"].mean()
    feats["ev_gap_min"] = ev.groupby("lead_id")["gap_h"].min()
    feats["ev_gap_last"] = ev.groupby("lead_id")["gap_h"].last()
    feats["ev_trend_1d_7d"] = feats["ev_cnt_1d"] / (feats["ev_cnt_7d"] + 1)
    feats["ev_trend_3d_7d"] = feats["ev_cnt_3d"] / (feats["ev_cnt_7d"] + 1)
    feats["ev_recency_ratio"] = feats["ev_hours_since_any"] / feats["ev_history_hours"].clip(lower=1)
    feats["ev_last_hour"] = g["event_ts"].last().dt.hour
    feats["ev_night_share"] = ev.assign(night=ev["event_ts"].dt.hour < 7).groupby("lead_id")["night"].mean()
    cnt_by_ctx = ev.groupby(["lead_id", "ctx_seq"]).size().unstack(fill_value=0)
    for ctx in sorted(ev["ctx_seq"].dropna().unique()):
        feats[f"ev_ctx_{ctx}_cnt"] = cnt_by_ctx.get(ctx, 0)
    since_by_ctx = ev.groupby(["lead_id", "ctx_seq"])["hours_before"].min().unstack()
    for ctx in ["c03", "c05", "c07"]:
        feats[f"ev_hours_since_ctx_{ctx}"] = since_by_ctx.get(ctx, np.nan)
    token = ev["event_type"] + "_" + ev["ctx_seq"].fillna("na")
    cnt_by_token = ev.assign(token=token).groupby(["lead_id", "token"]).size().unstack(fill_value=0)
    for t in cnt_by_token.columns:
        feats[f"ev_x_{t}_cnt"] = cnt_by_token[t]
    last_two = g["event_type"].apply(lambda s: "|".join(s.iloc[-2:]) if len(s) >= 2 else s.iloc[-1])
    feats["ev_last_two_types"] = last_two
    type_share = cnt_by_type.div(cnt_by_type.sum(axis=1), axis=0)
    feats["ev_type_entropy"] = -(type_share * np.log(type_share.replace(0, np.nan))).sum(axis=1)

    feats["ev_src_slot_mean"] = g["src_slot"].mean()
    feats["ev_src_slot_last"] = g["src_slot"].last()
    feats["ev_cnt_6h"] = ev[ev["hours_before"] <= 6].groupby("lead_id").size()
    feats["ev_cnt_6h"] = feats["ev_cnt_6h"].fillna(0)
    return feats.reset_index()


def add_event_features(df: pd.DataFrame, event_feats: pd.DataFrame) -> pd.DataFrame:
    out = df.merge(event_feats, on="lead_id", how="left")
    count_cols = [c for c in event_feats.columns if "_cnt" in c or c in ("ev_days_active",)]
    out[count_cols] = out[count_cols].fillna(0)
    out["ev_price_diff_item"] = out["item_price_log"] - out["ev_price_mean"]
    out["ev_price_diff_abs"] = out["ev_price_diff_item"].abs()
    for w in ("7d", "30d"):
        views = out[f"item_views_{w}"] + 1
        out[f"ratio_calls_views_{w}"] = out[f"call_clicks_{w}"] / views
        out[f"ratio_chats_views_{w}"] = out[f"chat_opens_{w}"] / views
        out[f"ratio_contacts_views_{w}"] = out[f"user_contacts_{w}"] / views
        out[f"ratio_favs_views_{w}"] = out[f"item_favorites_{w}"] / views

    for w in ("30d", "90d"):
        assigned = out[f"leadgen_prev_assigned_{w}"] + 1
        out[f"ratio_prev_positive_{w}"] = out[f"leadgen_prev_positive_{w}"] / assigned
        out[f"ratio_prev_answered_{w}"] = out[f"leadgen_prev_answered_{w}"] / assigned

    return out.copy()
