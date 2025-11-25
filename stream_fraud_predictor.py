#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# stream_fraud_predictor_ohe.py
# Matches train_fraud_detector.py (OHE + MLP)

import os, json, time, math, threading
from datetime import datetime, timedelta, date
from queue import Empty, Queue
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import urllib3
import torch
from torch import nn
import plotly.express as px
import plotly.graph_objects as go
from pandas.errors import EmptyDataError, ParserError

try:
    from sseclient import SSEClient
except Exception:
    SSEClient = None

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ========= Config via env =========
ARTIFACTS_DIR = os.environ.get("ARTIFACTS_DIR", "artifacts")
BUNDLE_PATH   = os.path.join(ARTIFACTS_DIR, "fraud_model.pth")
META_PATH     = os.path.join(ARTIFACTS_DIR, "metadata.json")

API_KEY     = os.environ.get("API_KEY", "34863628c42b6f674f5e663651b0f179726d2924bdbacf219fe03af77a5bfc5d")
STREAM_URL  = os.environ.get("STREAM_URL", "https://95.217.75.14:8443/stream")
FLAG_URL    = os.environ.get("FLAG_URL",   "https://95.217.75.14:8443/api/flag")
OUTPUT_FILE = os.environ.get("OUTPUT_FILE", "realtime_predictions.csv")
OUTPUT_HTML = os.environ.get("OUTPUT_HTML", "realtime_fraud_geo_map.html")

headers = {"X-API-Key": API_KEY}

# ========= Plot configuration =========
AGE_BINS = [0, 18, 30, 45, 60, float("inf")]
AGE_LABELS = ["<18", "18-29", "30-44", "45-59", "60+"]
RECENT_WINDOW = timedelta(hours=2)
MAX_PATTERN_COUNT = 5
PATTERN_EXCLUDED_COLUMNS = {"fraud_pred", "fraud_score"}

fraud_history: list[dict[str, Any]] = []
fraud_lock = threading.Lock()
plot_lock = threading.Lock()
update_queue: "Queue[tuple[dict[str, Any], int]]" = Queue()
stream_stop_event = threading.Event()


def reset_environment() -> None:
    """Remove prior run artifacts so the dashboard starts clean."""

    for path in (OUTPUT_FILE, OUTPUT_HTML):
        try:
            if os.path.exists(path):
                os.remove(path)
                print(f"🧹 Reset: removed '{path}'")
        except Exception as exc:
            print(f"⚠️ Could not remove '{path}': {exc}")


reset_environment()

# ========= Model (same as trainer) =========
class MLP(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 128), nn.ReLU(),
            nn.BatchNorm1d(128), nn.Dropout(0.30),
            nn.Linear(128, 64), nn.ReLU(),
            nn.BatchNorm1d(64), nn.Dropout(0.20),
            nn.Linear(64, 1)
        )
    def forward(self, x): return self.net(x)

# ========= Helpers (feature parity) =========
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1 = np.radians(lat1); phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1); dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi/2.0)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlambda/2.0)**2
    return R * 2 * np.arcsin(np.sqrt(a))

def sigmoid_stable(x):  # avoids overflow
    return float(0.5 * (1.0 + math.tanh(0.5 * float(x))))

def rebuild_fitted_ohe(ohe_state, ohe_categories):
    """
    Build and FIT a OneHotEncoder from saved categories so .transform works at inference.
    """
    if not ohe_state or not ohe_categories:
        return None
    try:
        # version-compat
        from sklearn.preprocessing import OneHotEncoder
        try:
            ohe = OneHotEncoder(categories=ohe_state, sparse_output=False, handle_unknown='ignore')
        except TypeError:
            ohe = OneHotEncoder(categories=ohe_state, sparse=False, handle_unknown='ignore')

        # Fit on synthetic rows that cover all categories once
        max_len = max(len(cats) for cats in ohe_state)
        data = {}
        for col, cats in zip(ohe_categories, ohe_state):
            reps = (max_len + len(cats) - 1) // len(cats)
            vals = (list(cats) * reps)[:max_len]
            data[col] = vals
        df_fit = pd.DataFrame(data, columns=ohe_categories)
        ohe.fit(df_fit)
        return ohe
    except Exception as e:
        print(f"⚠️ Failed to rebuild fitted OneHotEncoder: {e}")
        return None

# ========= Load artifacts =========
with open(META_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)

THRESHOLD = float(os.environ.get("THRESHOLD", metadata.get("tuned_threshold", metadata.get("threshold", 0.5))))

# PyTorch >=2.6 safe loading
from torch.serialization import add_safe_globals
try:
    from sklearn.preprocessing import StandardScaler, OneHotEncoder  # noqa: F401
    add_safe_globals([StandardScaler, OneHotEncoder])
except Exception:
    pass

bundle = torch.load(BUNDLE_PATH, map_location="cpu", weights_only=False)

state_dict      = bundle["model_state_dict"]
scaler          = bundle["scaler"]
ohe_categories  = bundle.get("ohe_categories", [])
ohe_state       = bundle.get("ohe_state", [])         # list of arrays
num_features    = bundle.get("num_features", ['amt','amt_log','user_age','distance_km','hour','is_weekend'])
feature_names   = bundle.get("feature_names", None)   # full final feature names (preferred)

# Rebuild a FITTED OHE
ohe = rebuild_fitted_ohe(ohe_state, ohe_categories)
ohe_dim = (len(ohe.get_feature_names_out(ohe_categories)) if ohe is not None and ohe_categories else 0)

# Determine input dim
if feature_names is not None:
    d_in = len(feature_names)
else:
    d_in = len(num_features) + ohe_dim

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MLP(d_in).to(device)
model.load_state_dict(state_dict)
model.eval()

print("✅ OHE+MLP model loaded")
print(f"   num_features = {num_features}")
print(f"   ohe_categories = {ohe_categories}")
print(f"   ohe_dim = {ohe_dim}")
print(f"   tuned threshold = {THRESHOLD:.4f}")
print(f"   input_dim = {d_in}")

# ========= Preprocess one transaction =========
def tx_to_features(tx: dict) -> np.ndarray:
    df = pd.DataFrame([tx])

    # dt, hour, weekend (mirror trainer)
    if {'trans_date','trans_time'}.issubset(df.columns):
        try:
            df['dt'] = pd.to_datetime(df['trans_date'] + ' ' + df['trans_time'], errors="coerce")
        except Exception:
            df['dt'] = pd.to_datetime(df.get('unix_time', pd.Series([0])), unit='s', errors="coerce")
    elif 'unix_time' in df.columns:
        df['dt'] = pd.to_datetime(df['unix_time'], unit='s', errors="coerce")
    else:
        df['dt'] = pd.NaT

    df['hour'] = df['dt'].dt.hour.fillna(0).astype(int)
    df['dayofweek'] = df['dt'].dt.dayofweek.fillna(0).astype(int)
    df['is_weekend'] = df['dayofweek'].isin([5,6]).astype(int)

    # user_age
    if 'dob' in df.columns:
        df['dob'] = pd.to_datetime(df['dob'], errors='coerce')
        df['user_age'] = ((df['dt'] - df['dob']).dt.days / 365.25).fillna(0).clip(lower=0)
    else:
        df['user_age'] = 0.0

    # amount
    df['amt'] = pd.to_numeric(df.get('amt', 0.0), errors='coerce').fillna(0.0)
    df['amt_log'] = np.log1p(df['amt'].clip(lower=0))

    # distance
    for c in ['lat','long','merch_lat','merch_long']:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df['distance_km'] = haversine_km(df['lat'].fillna(0), df['long'].fillna(0),
                                     df['merch_lat'].fillna(0), df['merch_long'].fillna(0))

    # numeric block (exact order)
    num_block = df[num_features].fillna(0.0).astype(float).values
    if scaler is not None:
        try:
            num_block = scaler.transform(num_block)
        except Exception as e:
            print(f"⚠️ scaler.transform failed: {e}. Using unscaled numerics.")

    # OHE block
    if ohe is not None and ohe_categories:
        for c in ohe_categories:
            if c not in df.columns:
                df[c] = 'NA'
            df[c] = df[c].astype(str).fillna('NA')
        try:
            cat_block = ohe.transform(df[ohe_categories])
        except Exception as e:
            print(f"⚠️ ohe.transform failed ({e}); using zeros.")
            cat_block = np.zeros((1, ohe_dim), dtype=np.float32)
    else:
        cat_block = np.zeros((1, 0), dtype=np.float32)

    X = np.hstack([num_block, cat_block]).astype(np.float32)
    return X

def predict_prob(tx: dict) -> float:
    X = tx_to_features(tx)
    xb = torch.tensor(X, dtype=torch.float32, device=device)
    with torch.no_grad():
        logit = model(xb).cpu().numpy().ravel()[0]
        prob = sigmoid_stable(logit)
    print(f"   ↳ logit={logit:.3f} prob={prob:.6f}")
    return prob

# ========= Flag + log =========
def flag_transaction(trans_num, flag_value):
    try:
        payload = {"trans_num": trans_num, "flag_value": int(flag_value)}
        resp = requests.post(FLAG_URL, headers=headers, json=payload, verify=False, timeout=15)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"Error flagging transaction {trans_num}: {e}")
        return None

def log_transaction(tx, prob, is_fraud):
    row = {
        "timestamp": datetime.utcnow().isoformat(),
        "trans_num": tx.get("trans_num"),
        "amount": tx.get("amt"),
        "category": tx.get("category"),
        "state": tx.get("state"),
        "gender": tx.get("gender"),
        "fraud_score": round(prob, 6),
        "fraud_pred": int(is_fraud),
        "threshold": THRESHOLD,
    }
    header = not os.path.exists(OUTPUT_FILE)
    pd.DataFrame([row]).to_csv(OUTPUT_FILE, mode="a", index=False, header=header)


def generate_geo_map_realtime() -> None:
    """Render or refresh the interactive fraud density map as HTML."""

    try:
        if not os.path.exists(OUTPUT_FILE) or os.path.getsize(OUTPUT_FILE) == 0:
            fraud_df = pd.DataFrame({"state": [], "total_alerts": [], "avg_score": []})
        else:
            try:
                raw_df = pd.read_csv(OUTPUT_FILE)
            except (EmptyDataError, ParserError):
                raw_df = pd.DataFrame()

            if raw_df.empty or "fraud_pred" not in raw_df.columns:
                fraud_df = pd.DataFrame({"state": [], "total_alerts": [], "avg_score": []})
            else:
                fraud_records = raw_df[raw_df["fraud_pred"] == 1].copy()
                if fraud_records.empty or "state" not in fraud_records.columns:
                    fraud_df = pd.DataFrame({"state": [], "total_alerts": [], "avg_score": []})
                else:
                    fraud_df = (
                        fraud_records.groupby("state")
                        .agg(total_alerts=("fraud_pred", "sum"), avg_score=("fraud_score", "mean"))
                        .reset_index()
                    )

        if fraud_df.empty:
            fig = go.Figure()
            fig.add_annotation(
                text="Waiting for fraud alerts...",
                font=dict(size=24, color="gray"),
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
            )
            fig.update_layout(
                title=(
                    "🚨 Fraud Alert Density ("
                    f"Last update: {datetime.now().strftime('%H:%M:%S')}"
                    ")"
                ),
                template="plotly_white",
                margin=dict(t=60, b=0, l=0, r=0),
            )
        else:
            fig = px.choropleth(
                fraud_df,
                locations="state",
                color="total_alerts",
                locationmode="USA-states",
                scope="usa",
                hover_name="state",
                hover_data={"total_alerts": True, "avg_score": ":.3f"},
                color_continuous_scale=px.colors.sequential.Bluered,
                title=(
                    "🚨 Fraud Alert Density at POS ("
                    f"Last update: {datetime.now().strftime('%H:%M:%S')}"
                    ")"
                ),
                labels={"total_alerts": "Alerts"},
            )
            fig.update_layout(
                margin={"r": 0, "t": 60, "l": 0, "b": 0},
                coloraxis_colorbar=dict(title="Alerts", ticksuffix=" 🧾"),
            )

        fig.write_html(
            OUTPUT_HTML,
            auto_open=False,
            include_plotlyjs="cdn",
            full_html=True,
            post_script="setTimeout(() => { window.location.reload(); }, 2000);",
        )
        print(f"🌍 Updated fraud map: {OUTPUT_HTML}")
    except Exception as exc:
        print(f"❌ Failed to update fraud map: {exc}")

# ========= Plotting dashboard =========
def build_recent_counts(dataframe: pd.DataFrame) -> pd.Series:
    if dataframe.empty or any(col not in dataframe.columns for col in ("trans_date", "trans_time")):
        return pd.Series({"2": 0})

    timestamps = pd.to_datetime(
        dataframe["trans_date"].astype(str) + " " + dataframe["trans_time"].astype(str),
        errors="coerce",
    ).dropna()

    if timestamps.empty:
        return pd.Series({"2": 0})

    latest_ts = timestamps.max()
    window_start = latest_ts - RECENT_WINDOW
    mask = (timestamps >= window_start) & (timestamps <= latest_ts)
    return pd.Series({"2": int(mask.sum())})


def build_pattern_counts(dataframe: pd.DataFrame, max_patterns: int = MAX_PATTERN_COUNT) -> pd.Series:
    if dataframe.empty:
        return pd.Series(dtype="int64")

    pattern_counts: list[tuple[str, int]] = []
    for column in dataframe.columns:
        if column in PATTERN_EXCLUDED_COLUMNS:
            continue

        series = dataframe[column].dropna()
        if series.empty:
            continue

        counts = series.astype(str).value_counts()
        for value, count in counts.items():
            pattern_counts.append((f"{column}={value}", int(count)))

    if not pattern_counts:
        return pd.Series(dtype="int64")

    pattern_counts.sort(key=lambda item: (-item[1], item[0]))
    labels, counts = zip(*pattern_counts[:max_patterns])
    return pd.Series(counts, index=labels, dtype="int64")


def build_age_counts(dataframe: pd.DataFrame) -> pd.Series:
    if dataframe.empty or "dob" not in dataframe.columns:
        return pd.Series(dtype="int64")

    dob_series = pd.to_datetime(dataframe["dob"], errors="coerce").dropna()
    if dob_series.empty:
        return pd.Series(dtype="int64")

    today = date.today()

    def _age_in_years(dob: pd.Timestamp) -> Optional[int]:
        years = today.year - dob.year
        if (today.month, today.day) < (dob.month, dob.day):
            years -= 1
        return max(years, 0)

    ages = dob_series.apply(_age_in_years)
    if ages.empty:
        return pd.Series(dtype="int64")

    binned = pd.cut(ages, bins=AGE_BINS, labels=AGE_LABELS, right=False, include_lowest=True)
    return binned.value_counts().reindex(AGE_LABELS, fill_value=0)


def plot_counts(
    recent_counts: Optional[pd.Series] = None,
    pattern_counts: Optional[pd.Series] = None,
    age_counts: Optional[pd.Series] = None,
    fraud_rate: Optional[tuple[int, int]] = None,
    show_empty: bool = True,
) -> None:
    def _ensure_series(series: Optional[pd.Series]) -> pd.Series:
        return series if series is not None else pd.Series(dtype="int64")

    recent_counts = _ensure_series(recent_counts)
    pattern_counts = _ensure_series(pattern_counts)
    age_counts = _ensure_series(age_counts)
    fraud_rate = fraud_rate if fraud_rate is not None else (0, 0)

    fig = plt.figure("Fraud Dashboard", figsize=(12, 8))
    fig.clf()
    axes = fig.subplots(2, 2).ravel()

    def _safe_plot(ax, series: pd.Series, title: str, xlabel: str, color: str, rotate: int = 0) -> None:
        ax.clear()
        if series.empty:
            if show_empty:
                ax.set_title(f"{title}")
                ax.set_xlabel(xlabel)
                ax.set_ylabel("Count")
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                ax.axis("off")
            return

        labels = [str(label) for label in series.index]
        values = series.values.astype(np.float64)
        ax.bar(labels, values, color=color)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Count")
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=rotate)

    _safe_plot(axes[0], recent_counts, "Fraudulent Transactions", "Past x hours", "#1f77b4")
    _safe_plot(axes[1], pattern_counts, "Common Attribute Patterns", "Attribute=Value", "#ff7f0e", rotate=45)
    _safe_plot(axes[2], age_counts, "Fraudulent Transactions by Age", "Age Bucket", "#2ca02c")

    fraud_ax = axes[3]
    fraud_ax.clear()
    fraud_ax.set_title("Fraud Percentage")
    fraud_ax.set_xlabel("Percentage (%)")
    fraud_ax.set_xlim(0, 100)

    fraud_count, total_count = fraud_rate
    if total_count == 0:
        fraud_ax.barh(["Fraud Rate"], [0], color="#d62728")
        fraud_ax.set_yticks([0])
        fraud_ax.set_yticklabels(["Fraud Rate"])
    else:
        percentage = (fraud_count / total_count) * 100
        fraud_ax.barh(["Fraud Rate"], [percentage], color="#d62728")
        fraud_ax.set_yticks([0])
        fraud_ax.set_yticklabels(["Fraud Rate"])
        text_x = percentage * 0.5 if percentage > 0 else 1
        fraud_ax.text(
            min(text_x, 100),
            0,
            f"{percentage:.2f}%",
            va="center",
            ha="center",
            color="white" if percentage > 15 else "black",
            fontweight="bold",
        )

    fig.tight_layout()


def update_fraud_history(transaction: dict[str, Any], is_fraud: int) -> None:
    record = dict(transaction)
    record["fraud_pred"] = int(is_fraud)

    with fraud_lock:
        fraud_history.append(record)
        if len(fraud_history) > 50000:
            del fraud_history[: len(fraud_history) - 50000]


def update_plots() -> None:
    with fraud_lock:
        dataframe = pd.DataFrame(fraud_history) if fraud_history else pd.DataFrame()

    if dataframe.empty or "fraud_pred" not in dataframe.columns:
        fraud_df = pd.DataFrame()
    else:
        fraud_df = dataframe[dataframe["fraud_pred"] == 1].copy()

    recent_counts = build_recent_counts(fraud_df)
    pattern_counts = build_pattern_counts(fraud_df)
    age_counts = build_age_counts(fraud_df)

    if dataframe.empty or "fraud_pred" not in dataframe.columns:
        fraud_rate = (0, 0)
    else:
        fraud_total = len(dataframe)
        fraud_positive = int(dataframe["fraud_pred"].sum())
        fraud_rate = (fraud_positive, fraud_total)

    with plot_lock:
        plot_counts(recent_counts, pattern_counts, age_counts, fraud_rate, show_empty=True)


def enqueue_plot_update(transaction: dict[str, Any], is_fraud: int) -> None:
    update_queue.put((dict(transaction), int(is_fraud)))


def drain_plot_updates(timeout: float = 0.1) -> bool:
    processed = False

    try:
        transaction, is_fraud = update_queue.get(timeout=timeout)
    except Empty:
        return False

    update_fraud_history(transaction, is_fraud)
    processed = True

    while True:
        try:
            transaction, is_fraud = update_queue.get_nowait()
        except Empty:
            break
        update_fraud_history(transaction, is_fraud)

    return processed


# ========= Streaming =========
def handle_tx(tx: dict):
    try:
        trans_num = tx.get('trans_num')
        amount = float(tx.get('amt', 0))
        category = tx.get('category')
        merchant = tx.get('merchant')  # ignored by this model

        print(f"\n🟢 TX {trans_num} | ${amount:.2f} | {category} | {merchant}")
        prob = predict_prob(tx)
        is_fraud = int(prob >= THRESHOLD)
        print(f"🔎 Prob: {prob:.6f} (thr={THRESHOLD:.4f}) → {'🚨 FRAUD' if is_fraud else '✅ LEGIT'}")

        enqueue_plot_update(tx, is_fraud)
        resp = flag_transaction(trans_num, is_fraud)
        print(f"Flag response: {resp}")
        log_transaction(tx, prob, is_fraud)
        if is_fraud:
            threading.Thread(target=generate_geo_map_realtime, daemon=True).start()
    except Exception as e:
        print(f"Error processing transaction: {e}")

def handle_line(line: str):
    line = line.strip()
    if not line:
        return
    if line.startswith("data:"):
        line = line[len("data:"):].strip()
    try:
        tx = json.loads(line)
    except json.JSONDecodeError:
        return
    threading.Thread(target=handle_tx, args=(tx,), daemon=True).start()

def _stream_worker() -> None:
    backoff = 1.0
    while not stream_stop_event.is_set():
        print("Connecting to stream...")
        if SSEClient is not None:
            try:
                client = SSEClient(STREAM_URL, headers=headers, verify=False)
                print("✅ Connected (SSE). Waiting for events...\n")
                iterator = client.events() if hasattr(client, "events") else client
                for event in iterator:
                    if stream_stop_event.is_set():
                        break
                    if event and getattr(event, 'data', None):
                        handle_line(event.data)
                if stream_stop_event.is_set():
                    break
                print("SSE ended, reconnecting...")
                backoff = 1.0
                continue
            except Exception as e:
                if stream_stop_event.is_set():
                    break
                print(f" SSE error ({e}). Falling back to line streaming.")

        try:
            with requests.get(STREAM_URL, headers=headers, stream=True, verify=False, timeout=None) as resp:
                resp.raise_for_status()
                print("✅ Connected (line streaming). Waiting for lines...\n")
                for line in resp.iter_lines(decode_unicode=True, chunk_size=1):
                    if stream_stop_event.is_set():
                        break
                    if line is None:
                        continue
                    handle_line(line)
            if stream_stop_event.is_set():
                break
            print("Line stream ended, reconnecting...")
            backoff = 1.0
        except Exception as e:
            if stream_stop_event.is_set():
                break
            print(f"Connection error (fallback): {e}")

        if stream_stop_event.is_set():
            break
        time.sleep(backoff)
        backoff = min(backoff * 2.0, 30.0)


def stream_loop():
    print(f"Using tuned threshold: {THRESHOLD:.4f}")
    if API_KEY == "REPLACE_ME":
        print("⚠️ Set API_KEY before running.")

    stream_stop_event.clear()
    plt.ion()
    update_plots()
    generate_geo_map_realtime()

    worker = threading.Thread(target=_stream_worker, name="fraud-stream-worker", daemon=True)
    worker.start()

    try:
        while worker.is_alive() or not update_queue.empty():
            timeout = 0.5 if worker.is_alive() else 0.1
            refreshed = drain_plot_updates(timeout=timeout)
            if refreshed:
                update_plots()
            plt.pause(0.1)
    except KeyboardInterrupt:
        print("\n🛑 Stopped by user.")
        stream_stop_event.set()
    finally:
        stream_stop_event.set()
        worker.join(timeout=5)

        # Flush any remaining updates before exiting
        while drain_plot_updates(timeout=0.05):
            update_plots()
            plt.pause(0.05)
        plt.ioff()

if __name__ == "__main__":
    stream_loop()
