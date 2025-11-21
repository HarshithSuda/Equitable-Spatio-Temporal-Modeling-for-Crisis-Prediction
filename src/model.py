# src/model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class CNNLSTM(nn.Module):
    def __init__(self, dyn_features=3, static_features=10, cnn_channels=32, lstm_hidden=64, lstm_layers=1, dropout=0.2):
        super().__init__()
        # CNN over time: input (B, F, T)
        self.conv1 = nn.Conv1d(in_channels=dyn_features, out_channels=cnn_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(cnn_channels)
        self.pool = nn.AdaptiveAvgPool1d(1)  # compress time
        # but we'll also feed conv outputs across time to LSTM: we'll instead not pool to 1
        # Alternative: conv -> relu -> transpose -> LSTM
        self.conv2 = nn.Conv1d(in_channels=cnn_channels, out_channels=cnn_channels, kernel_size=3, padding=1)
        self.lstm = nn.LSTM(input_size=cnn_channels, hidden_size=lstm_hidden, num_layers=lstm_layers, batch_first=True)
        self.fc_static = nn.Linear(static_features, 32)
        self.fc = nn.Linear(lstm_hidden + 32, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_dyn, x_static):
        # x_dyn: (B, seq_len, dyn_features)
        # transpose to (B, dyn_features, seq_len) for conv1d
        x = x_dyn.permute(0,2,1)  # (B, F, T)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.conv2(x))  # (B, C, T)
        # transpose to (B, T, C)
        x = x.permute(0,2,1)
        # pass through LSTM
        out, _ = self.lstm(x)  # out: (B, T, hidden)
        # take last time step
        last = out[:, -1, :]  # (B, hidden)
        s = F.relu(self.fc_static(x_static))
        h = torch.cat([last, s], dim=1)
        h = self.dropout(h)
        out = self.fc(h).squeeze(1)
        # Ensure positivity (admissions counts >= 0)
        out = F.relu(out)
        return out

def soft_fnr(true, pred, threshold, tau=1.0, eps=1e-6):
    """
    Approximates the False Negative Rate using soft indicator via sigmoid.
    true: tensor (B,) binary (1=crisis present, 0=not)
    pred: tensor (B,) continuous predicted counts
    threshold: float threshold for crisis detection (constant)
    returns soft FNR scalar per group if aggregated externally
    """
    # probability predicted negative ≈ sigmoid((threshold - pred) / tau)
    p_neg = torch.sigmoid((threshold - pred) / tau)
    # soft false negatives = true_positive * p_neg
    soft_fn = (true * p_neg).sum()
    # soft positives true positives = true * (1 - p_neg)
    soft_pos = (true * (1 - p_neg)).sum()
    # soft FNR = soft_fn / (soft_fn + soft_pos) but to avoid zero division:
    denom = soft_fn + soft_pos + eps
    return soft_fn / denom

def equitable_loss(preds, targets, group_ids, threshold, lambda_fair=10.0, tau=1.0):
    """
    preds: (B,) predicted counts
    targets: (B,) true counts
    group_ids: (B,) group labels (e.g., 0/1 or integers)
    threshold: threshold to deem crisis (on the true counts)
    Returns: combined_loss (scalar), dict with components
    """
    # Standard MSE
    mse = F.mse_loss(preds, targets)

    # Build binary crisis labels
    y_true = (targets >= threshold).float()

    # compute soft-FNR per group
    unique_groups = torch.unique(group_ids)
    fnr_list = []
    for g in unique_groups:
        mask = (group_ids == g)
        if mask.sum() == 0:
            continue
        y_g = y_true[mask]
        p_g = preds[mask]
        # if no crisis in group (sum y_g==0), skip (or include with 0 to avoid degenerate)
        if y_g.sum() < 1.0:
            # small penalty if group has no positive true cases, skip to avoid dividing by zero
            continue
        fnr_g = soft_fnr(y_g, p_g, threshold, tau=tau)
        fnr_list.append(fnr_g)

    if len(fnr_list) <= 1:
        fairness_penalty = torch.tensor(0.0, device=preds.device)
    else:
        stack = torch.stack(fnr_list)
        fairness_penalty = torch.var(stack)  # variance across group FNRs

    total_loss = mse + lambda_fair * fairness_penalty
    return total_loss, {"mse":mse.item(), "fairness_penalty":fairness_penalty.item(), "total":total_loss.item()}
