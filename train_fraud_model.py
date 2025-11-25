#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# train_fraud_detector.py
# Requirements: pandas numpy scikit-learn torch

import os
import re
import json
import math
import argparse
import numpy as np
import pandas as pd
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
)

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler


# ---------------------------
# Helpers
# ---------------------------
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1 = np.radians(lat1); phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1); dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi/2.0)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlambda/2.0)**2
    return R * 2 * np.arcsin(np.sqrt(a))

def parse_datetime(row):
    # Try date + time; fallback to unix_time if present
    try:
        return datetime.strptime(row['trans_date'] + ' ' + row['trans_time'], '%Y-%m-%d %H:%M:%S')
    except Exception:
        try:
            return datetime.utcfromtimestamp(int(row.get('unix_time')))
        except Exception:
            return pd.NaT

class TabDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.float32)).unsqueeze(1)
    def __len__(self): return self.X.shape[0]
    def __getitem__(self, i): return self.X[i], self.y[i]

class MLP(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 128), nn.ReLU(),
            nn.BatchNorm1d(128), nn.Dropout(0.30),
            nn.Linear(128, 64), nn.ReLU(),
            nn.BatchNorm1d(64), nn.Dropout(0.20),
            nn.Linear(64, 1)  # logits
        )
    def forward(self, x): return self.net(x)


# ---------------------------
# Main
# ---------------------------
def main():
    parser = argparse.ArgumentParser(description="Train a fraud detection model from a pipe-delimited CSV.")
    parser.add_argument("--csv", required=True, help="Path to input CSV (pipe-delimited).")
    parser.add_argument("--artifacts_dir", default="artifacts", help="Where to save model + metadata.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--sep", default="|", help="CSV delimiter (default: |)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)
    torch.manual_seed(args.seed)

    # ---------------------------
    # Load
    # ---------------------------
    df = pd.read_csv(args.csv, sep=args.sep, dtype=str)

    if 'is_fraud' not in df.columns:
        raise ValueError("Column 'is_fraud' not found in the CSV.")

    # ---------------------------
    # Strict leakage removal
    # ---------------------------
    cols_to_drop = []
    if 'merchant' in df.columns:
        cols_to_drop.append('merchant')  # always drop merchant (can leak via 'fraud_' prefixes)

    leak_cols = []
    for c in df.columns:
        if c == 'is_fraud':
            continue
        if re.search(r'fraud', c, flags=re.I):     # column name contains 'fraud'
            leak_cols.append(c); continue
        if df[c].astype(str).str.contains(r'\bfraud\b', case=False, na=False).any():  # value contains token 'fraud'
            leak_cols.append(c)
    cols_to_drop += leak_cols

    if cols_to_drop:
        print(f"Dropping potential leakage columns: {cols_to_drop}")
        df = df.drop(columns=cols_to_drop)

    # ---------------------------
    # Basic typing
    # ---------------------------
    num_cols_safe = ['amt','lat','long','merch_lat','merch_long','unix_time']
    for c in num_cols_safe:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')

    if 'dob' in df.columns:
        df['dob'] = pd.to_datetime(df['dob'], errors='coerce')

    df['is_fraud'] = pd.to_numeric(df['is_fraud'], errors='coerce').fillna(0).astype(int)

    # ---------------------------
    # Feature engineering
    # ---------------------------
    # datetime
    if {'trans_date','trans_time'}.issubset(df.columns):
        df['dt'] = df.apply(parse_datetime, axis=1)
    elif 'unix_time' in df.columns:
        df['dt'] = pd.to_datetime(df['unix_time'], unit='s', errors='coerce')
    else:
        df['dt'] = pd.NaT

    df['hour'] = df['dt'].dt.hour.fillna(0).astype(int)
    df['dayofweek'] = df['dt'].dt.dayofweek.fillna(0).astype(int)
    df['is_weekend'] = df['dayofweek'].isin([5,6]).astype(int)

    # age
    if 'dob' in df.columns:
        df['user_age'] = ((df['dt'] - df['dob']).dt.days / 365.25).fillna(0).clip(lower=0)
    else:
        df['user_age'] = 0.0

    # distance
    for c in ['lat','long','merch_lat','merch_long']:
        if c not in df.columns:
            df[c] = np.nan
    df['distance_km'] = haversine_km(df['lat'].fillna(0), df['long'].fillna(0),
                                     df['merch_lat'].fillna(0), df['merch_long'].fillna(0))

    # amount transforms
    if 'amt' not in df.columns:
        df['amt'] = 0.0
    df['amt'] = pd.to_numeric(df['amt'], errors='coerce').fillna(0.0)
    df['amt_log'] = np.log1p(df['amt'].clip(lower=0))

    # numeric features
    num_features = ['amt','amt_log','user_age','distance_km','hour','is_weekend']

    # categoricals (small cardinality)
    cat_cols = [c for c in ['category','state','gender'] if c in df.columns]
    for c in cat_cols:
        df[c] = df[c].fillna('NA').astype(str)

    # ---------------------------
    # Build X and y (IMPORTANT: y is not part of X)
    # ---------------------------
    y = df['is_fraud'].astype(np.float32).values

    # OneHotEncoder version-compat (sparse_output for >=1.2, sparse for older)
    if cat_cols:
        try:
            ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        except TypeError:
            ohe = OneHotEncoder(sparse=False, handle_unknown='ignore')
        cat_ohe = ohe.fit_transform(df[cat_cols])
        cat_names = list(ohe.get_feature_names_out(cat_cols))
    else:
        ohe = None
        cat_ohe = np.zeros((len(df), 0), dtype=np.float32)
        cat_names = []

    num_mat = df[num_features].fillna(0.0).astype(float).values
    X = np.hstack([num_mat, cat_ohe]).astype(np.float32)
    feature_names = num_features + cat_names

    # ---------------------------
    # Split & scale
    # ---------------------------
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=args.seed
    )

    scaler = StandardScaler()
    X_train[:, :len(num_features)] = scaler.fit_transform(X_train[:, :len(num_features)])
    X_val[:, :len(num_features)] = scaler.transform(X_val[:, :len(num_features)])

    # ---------------------------
    # Torch datasets & loaders (balanced sampler)
    # ---------------------------
    train_ds = TabDataset(X_train, y_train)
    val_ds   = TabDataset(X_val,   y_val)

    class_counts = np.bincount(y_train.astype(int), minlength=2)
    neg, pos = int(class_counts[0]), int(class_counts[1])
    pos_weight_val = (neg / (pos + 1e-8)) if pos > 0 else 1.0  # avoid div-by-zero

    sample_weights = np.where(y_train == 1, pos_weight_val, 1.0).astype(np.float32)
    sampler = WeightedRandomSampler(weights=torch.from_numpy(sample_weights),
                                    num_samples=len(sample_weights),
                                    replacement=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, drop_last=False)
    val_loader   = DataLoader(val_ds,   batch_size=1024, shuffle=False)

    # ---------------------------
    # Model, loss, optimizer
    # ---------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLP(X_train.shape[1]).to(device)

    pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # ---------------------------
    # Training / evaluation
    # ---------------------------
    def evaluate_probs_and_metrics():
        """Return (probs, y_true, roc_auc, pr_auc) on the validation set."""
        model.eval()
        all_probs, all_y = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                logits = model(xb)
                probs = torch.sigmoid(logits).cpu().numpy().ravel()
                all_probs.append(probs)
                all_y.append(yb.numpy().ravel())
        probs = np.concatenate(all_probs) if all_probs else np.array([])
        y_true = np.concatenate(all_y) if all_y else np.array([])
        if probs.size == 0 or len(np.unique(y_true)) < 2:
            return probs, y_true, float('nan'), float('nan')
        roc = roc_auc_score(y_true, probs)
        pr  = average_precision_score(y_true, probs)
        return probs, y_true, roc, pr

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * xb.size(0)
        train_loss = total / len(train_ds)
        _, _, roc, pr = evaluate_probs_and_metrics()
        print(f"Epoch {epoch:02d} | loss={train_loss:.4f} | val ROC-AUC={roc:.4f} | val PR-AUC={pr:.4f}")

    # ---------------------------
    # Compute tuned threshold (F1-based) on validation set
    # ---------------------------
    print("\nEvaluating validation set for threshold tuning...")
    y_pred_val, y_val_true, roc, pr = evaluate_probs_and_metrics()
    if y_pred_val.size == 0:
        print("Warning: empty validation predictions; defaulting threshold to 0.5")
        tuned_threshold = 0.5
    else:
        prec, rec, thr = precision_recall_curve(y_val_true, y_pred_val)
        f1 = 2 * prec * rec / (prec + rec + 1e-9)
        best_idx = np.nanargmax(f1)
        tuned_threshold = float(thr[max(0, min(best_idx, len(thr)-1))])
    print(f"Tuned decision threshold (best F1): {tuned_threshold:.4f}")

    # ---------------------------
    # Save artifacts
    # ---------------------------
    os.makedirs(args.artifacts_dir, exist_ok=True)

    # Model bundle (weights + preprocessors)  ⚠️ Note: this is a pickle bundle.
    # If you use PyTorch 2.6+ at inference, prefer loading weights only, and save scaler/OHE separately with joblib.
    torch.save({
        "model_state_dict": model.state_dict(),
        "scaler": scaler,
        "ohe_categories": cat_cols,
        "ohe_state": (ohe.categories_ if ohe is not None else []),
        "num_features": num_features,
        "feature_names": feature_names,
        "sep": args.sep,
        "tuned_threshold": tuned_threshold,
    }, os.path.join(args.artifacts_dir, "fraud_model.pth"))

    # Metadata JSON (used by your streaming predictor)
    train_counts = {
        "non_fraud_train": int((y_train == 0).sum()),
        "fraud_train": int((y_train == 1).sum())
    }
    val_counts = {
        "non_fraud_val": int((y_val == 0).sum()),
        "fraud_val": int((y_val == 1).sum())
    }
    metadata = {
        "model_type": "PyTorch MLP (tabular)",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "class_distribution_train": train_counts,
        "class_distribution_val": val_counts,
        "pos_weight_used": float(pos_weight.detach().cpu().numpy()[0]),
        "features_numeric": num_features,
        "features_categorical": cat_cols,
        "feature_names_final": feature_names,
        "leakage_columns_dropped": cols_to_drop,
        "csv_separator": args.sep,
        "random_seed": args.seed,
        # Save threshold under both names so inference can read either:
        "tuned_threshold": tuned_threshold,
        "threshold": tuned_threshold,
        "metrics": {
            "val_roc_auc": float(roc) if not math.isnan(roc) else None,
            "val_pr_auc": float(pr) if not math.isnan(pr) else None
        },
        "notes": [
            "is_fraud is used ONLY as the label (not an input feature).",
            "Merchant column and any field containing token 'fraud' are dropped to avoid leakage.",
            "Balanced training via WeightedRandomSampler and BCEWithLogits pos_weight.",
            "Threshold tuned on validation PR curve (best F1)."
        ]
    }

    with open(os.path.join(args.artifacts_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"✅ Saved artifacts to {args.artifacts_dir}")
    print(f"   → Tuned threshold (best F1): {tuned_threshold:.4f}")

if __name__ == "__main__":
    main()
