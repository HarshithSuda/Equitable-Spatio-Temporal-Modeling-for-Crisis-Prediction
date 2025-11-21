# src/utils.py
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd

class SpatioTemporalDataset(Dataset):
    def __init__(self, X_dyn, X_static, y, group_ids=None, transform=None):
        self.X_dyn = X_dyn.astype(np.float32)
        self.X_static = X_static.astype(np.float32)
        self.y = y.astype(np.float32)
        if group_ids is None:
            # default: use tract index as group
            self.group_ids = np.zeros(len(y), dtype=np.int64)
        else:
            self.group_ids = np.array(group_ids)
        self.transform = transform

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return {
            'x_dyn': torch.from_numpy(self.X_dyn[idx]),
            'x_static': torch.from_numpy(self.X_static[idx]),
            'y': torch.tensor(self.y[idx], dtype=torch.float32),
            'group': torch.tensor(self.group_ids[idx], dtype=torch.int64)
        }

def compute_crisis_threshold(y_values, method='percentile', percentile=90):
    if method == 'percentile':
        return np.percentile(y_values, percentile)
    elif method == 'mean_std':
        m = np.mean(y_values)
        s = np.std(y_values)
        return m + 2*s
    else:
        raise ValueError("unknown method")

def collate_fn(batch):
    x_dyn = torch.stack([b['x_dyn'] for b in batch])
    x_static = torch.stack([b['x_static'] for b in batch])
    y = torch.stack([b['y'] for b in batch])
    groups = torch.stack([b['group'] for b in batch])
    return x_dyn, x_static, y, groups
