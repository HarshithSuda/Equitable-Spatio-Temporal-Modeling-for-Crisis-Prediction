# src/train.py
import os
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from model import CNNLSTM, equitable_loss
from utils import SpatioTemporalDataset, compute_crisis_threshold, collate_fn
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

def train_loop(model, optimizer, device, loader, threshold, lambda_fair, tau):
    model.train()
    total = 0
    stats = {"mse":0.0, "fair":0.0}
    for x_dyn, x_static, y, groups in loader:
        x_dyn = x_dyn.to(device)
        x_static = x_static.to(device)
        y = y.to(device)
        groups = groups.to(device)
        preds = model(x_dyn, x_static)
        loss, comps = equitable_loss(preds, y, groups, threshold, lambda_fair, tau=tau)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += 1
        stats['mse'] += comps['mse']
        stats['fair'] += comps['fairness_penalty']
    stats = {k: v/total for k,v in stats.items()}
    return stats

def eval_loop(model, device, loader, threshold):
    model.eval()
    import torch
    mse_list = []
    preds_all = []
    y_all = []
    groups_all = []
    with torch.no_grad():
        for x_dyn, x_static, y, groups in loader:
            x_dyn = x_dyn.to(device)
            x_static = x_static.to(device)
            y = y.to(device)
            g = groups.to(device)
            p = model(x_dyn, x_static)
            mse_list.append(((p - y)**2).mean().item())
            preds_all.append(p.cpu().numpy())
            y_all.append(y.cpu().numpy())
            groups_all.append(g.cpu().numpy())
    preds_all = np.concatenate(preds_all)
    y_all = np.concatenate(y_all)
    groups_all = np.concatenate(groups_all)
    mse = np.mean(mse_list)
    # compute group FNR (hard) for reporting
    y_binary = (y_all >= threshold).astype(int)
    preds_binary = (preds_all >= threshold).astype(int)
    # compute FNR per group:
    from collections import defaultdict
    group_fnr = {}
    for g in np.unique(groups_all):
        idx = groups_all == g
        yg = y_binary[idx]
        yg_pred = preds_binary[idx]
        tp = ((yg==1) & (yg_pred==1)).sum()
        fn = ((yg==1) & (yg_pred==0)).sum()
        total_pos = tp + fn
        fnr = fn / total_pos if total_pos>0 else np.nan
        group_fnr[int(g)] = fnr
    return {"mse":mse, "group_fnr":group_fnr}

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # load prebuilt panel
    panel = pd.read_parquet(args.panel)
    # columns/hard-coded choices:
    dynamic_cols = ['NO2','O3','PM25']
    static_cols = [c for c in panel.columns if c not in ['tract_id','date'] + dynamic_cols + ['admissions_count']]

    # build sequences
    from data_prep import make_sequences
    X_dyn, X_static, y, meta = make_sequences(panel, seq_len=args.seq_len, static_cols=static_cols, dynamic_cols=dynamic_cols, target_col='admissions_count')
    # derive group ids by tract (meta contains tract)
    tract_ids = [m[0] for m in meta]
    unique_tracts = list(sorted(set(tract_ids)))
    tract_to_gid = {t:i for i,t in enumerate(unique_tracts)}
    group_ids = np.array([tract_to_gid[t] for t in tract_ids], dtype=np.int64)

    # scale static features
    scaler_static = StandardScaler()
    X_static_scaled = scaler_static.fit_transform(X_static)
    joblib.dump(scaler_static, args.scaler_out)

    # train-test split by time: we'll use last 180 days as test
    # meta contains (tract, date)
    dates = np.array([m[1] for m in meta], dtype='datetime64')
    cutoff_test = np.percentile(dates.astype('datetime64[D]').astype(int), 95)  # last 5% as test
    # create indices
    train_idx = dates.astype('datetime64[D]').astype(int) <= cutoff_test
    # For simplicity split randomly
    n = len(y)
    idxs = np.arange(n)
    # shuffle
    rng = np.random.RandomState(42)
    rng.shuffle(idxs)
    split = int(0.8 * n)
    tr_idx = idxs[:split]
    val_idx = idxs[split:split + int(0.1*n)]
    te_idx = idxs[split + int(0.1*n):]

    from utils import SpatioTemporalDataset
    train_ds = SpatioTemporalDataset(X_dyn[tr_idx], X_static_scaled[tr_idx], y[tr_idx], group_ids[tr_idx])
    val_ds = SpatioTemporalDataset(X_dyn[val_idx], X_static_scaled[val_idx], y[val_idx], group_ids[val_idx])
    test_ds = SpatioTemporalDataset(X_dyn[te_idx], X_static_scaled[te_idx], y[te_idx], group_ids[te_idx])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    # compute crisis threshold on training targets
    thresh = compute_crisis_threshold(y[tr_idx], method='percentile', percentile=args.crisis_percentile)
    print("Crisis threshold (training):", thresh)

    model = CNNLSTM(dyn_features=len(dynamic_cols), static_features=X_static_scaled.shape[1],
                    cnn_channels=args.cnn_channels, lstm_hidden=args.lstm_hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val = float('inf')
    for epoch in range(1, args.epochs+1):
        train_stats = train_loop(model, optimizer, device, train_loader, thresh, args.lambda_fair, args.tau)
        val_stats = eval_loop(model, device, val_loader, thresh)
        print(f"Epoch {epoch} train_mse={train_stats['mse']:.4f} fair_pen={train_stats['fair']:.6f} | val_mse={val_stats['mse']:.4f}")
        # save best
        if val_stats['mse'] < best_val:
            best_val = val_stats['mse']
            torch.save(model.state_dict(), args.checkpoint)
            print("Saved best checkpoint")

    # Evaluate on test
    model.load_state_dict(torch.load(args.checkpoint))
    test_stats = eval_loop(model, device, test_loader, thresh)
    print("Test MSE:", test_stats['mse'])
    print("Test group FNRs:", test_stats['group_fnr'])
    # save predictions for analysis
    # you can extend to compute true/fpr etc.
    return

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", required=True)
    parser.add_argument("--seq_len", type=int, default=14)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--checkpoint", default="checkpoint.pt")
    parser.add_argument("--scaler_out", default="scaler_static.pkl")
    parser.add_argument("--cnn_channels", type=int, default=32)
    parser.add_argument("--lstm_hidden", type=int, default=64)
    parser.add_argument("--lambda_fair", type=float, default=10.0)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--crisis_percentile", type=float, default=90.0)
    args = parser.parse_args()
    main(args)
