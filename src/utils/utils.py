import torch
import os
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import date
import json


def save_config(args, save_path):
    with open(save_path / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2, sort_keys=True)

def build_save_path(args, base_save_path):
    return (
        Path(base_save_path)
        / args.function
        / args.af
        / f"threshold={args.threshold}_seed={args.seed}_run={date.today().isoformat()}"
    )

def af_specific_suffix(args):
    if args.af == "UCB":
        return f"beta={args.ucb_beta}"
    if args.af == "MRSBO":
        return (
            f"ls={args.mrsbo_level_set_base_samples}_"
            f"max={args.mrsbo_max_value_samples}_"
            f"basis={args.mrsbo_n_basis}"
        )
    return None

def prepare_data(file_path, feature_labels, target_labels, return_std=True):
    df = pd.read_excel(file_path)
    train_x = df[feature_labels]
    train_y = df[target_labels]
    train_x = torch.tensor(train_x.values).float()
    train_y = torch.tensor(train_y.values).float()

    if return_std:
        standardize_outputs = StandardizeOutputs(train_y)
        normalize_inputs = NormalizeInputs(train_x)
        
        train_x_std = normalize_inputs.normalize_inputs(train_x)
        train_y_std = standardize_outputs.standardize_outputs(train_y)

        return train_x, train_y, train_x_std, train_y_std, normalize_inputs, standardize_outputs
    
    else:
        return train_x, train_y

def save_model(model, save_path):
    torch.save(model.state_dict(), save_path)

def load_model(model, load_path):
    model.load_state_dict(torch.load(load_path))
    model.eval()
    return model

class NormalizeInputs:
    def __init__(self, x, include_dims=None):
        if include_dims is None:
            include_dims = list(range(x.shape[1]))
        
        self.include_dims = include_dims
        self.input_shape = x.shape[1]
        
        # Get min and max for the included dimensions only
        self.min_, _ = x[:, include_dims].min(dim=0)
        self.max_, _ = x[:, include_dims].max(dim=0)
        self.diff = self.max_ - self.min_
        
        # Handle case where max == min (no variation in data)
        self.diff = torch.where(self.diff == 0, torch.ones_like(self.diff), self.diff)
    
    def normalize_inputs(self, x):
        # Create a copy to avoid modifying the original
        x_norm = x.clone()
        
        # Only normalize the specified dimensions
        x_norm[:, self.include_dims] = (x[:, self.include_dims] - self.min_) / self.diff
        
        return x_norm
    
    def unnormalize_inputs(self, x):
        if isinstance(x, torch.Tensor) and x.dtype == torch.float:
            x = x.double()
        if x.ndim == 1:
            x = x.reshape(1, -1)
        x_unnorm = x.clone()
        
        # Only unnormalize the specified dimensions
        if x.ndim == 3:
            x_unnorm[:, :, self.include_dims] = x[:, :, self.include_dims] * self.diff + self.min_
        else:
            x_unnorm[:, self.include_dims] = x[:, self.include_dims] * self.diff + self.min_
        
        return x_unnorm


class StandardizeOutputs:
    def __init__(self, y, log_transform=False):
        self.log_transform = log_transform
        if log_transform:
            y = torch.log(y)
        self.mean = torch.mean(y, dim=0)
        self.std = torch.std(y, dim=0)
    
    def standardize_outputs(self, y):
        if self.log_transform:
            y = torch.log(y)
        y_std = (y - self.mean) / self.std
        return y_std
    
    def unstandardize_outputs(self, y_std):
        y = y_std * self.std + self.mean
        if self.log_transform:
            y = torch.exp(y)
        return y
    
def create_save_path_os(save_path):
    """Create directory using os.makedirs() - works with nested paths"""
    os.makedirs(save_path, exist_ok=True)