import json
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

class SmellCropDataset(Dataset):
    """
    Dataset that loads 15-channel smell sensor readings, normalizes them, 
    and generates 10 random crops per sample (2 global, 8 local).
    """
    
    CHANNEL_COLS = [f"ch{i}_avg" for i in range(1, 16)]
    
    def __init__(self, csv_path, noise_std=0.01, norm_stats_path="norm_stats.json", is_train=True):
        df = pd.read_csv(csv_path, usecols=self.CHANNEL_COLS)
        self.data = df[self.CHANNEL_COLS].to_numpy(dtype=np.float32)
        self.noise_std = noise_std
        self.num_channels = 15
        
        # Normalization logic
        if is_train:
            if os.path.exists(norm_stats_path):
                # Reuse existing normalization stats
                with open(norm_stats_path, 'r') as f:
                    stats = json.load(f)
                    self.mean = np.array(stats['mean'], dtype=np.float32)
                    self.std = np.array(stats['std'], dtype=np.float32)
            else:
                # Compute and save normalization stats
                self.mean = np.mean(self.data, axis=0)
                self.std = np.std(self.data, axis=0)
                self.std[self.std == 0] = 1e-6 # Prevent division by zero
                
                with open(norm_stats_path, 'w') as f:
                    json.dump({'mean': self.mean.tolist(), 'std': self.std.tolist()}, f)
        else:
            if not os.path.exists(norm_stats_path):
                raise FileNotFoundError(f"Normalization stats not found at {norm_stats_path}")
            with open(norm_stats_path, 'r') as f:
                stats = json.load(f)
                self.mean = np.array(stats['mean'], dtype=np.float32)
                self.std = np.array(stats['std'], dtype=np.float32)
                
        # Apply standard scaling
        self.data = (self.data - self.mean) / self.std
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data[idx].copy()
        
        if self.noise_std > 0:
            noise = np.random.randn(self.num_channels).astype(np.float32) * self.noise_std
            row = row + noise
        
        global_views = []
        for _ in range(2):
            k = np.random.randint(10, 16)
            perm = np.random.permutation(self.num_channels)
            indices = perm[:k]
            values = row[indices]
            global_views.append((
                torch.from_numpy(values).float(),
                torch.from_numpy(indices).long()
            ))
        
        local_views = []
        for _ in range(8):
            k = np.random.randint(3, 11)
            perm = np.random.permutation(self.num_channels)
            indices = perm[:k]
            values = row[indices]
            local_views.append((
                torch.from_numpy(values).float(),
                torch.from_numpy(indices).long()
            ))
        
        return {'global_views': global_views, 'local_views': local_views}

def collate_crops(batch):
    # (Unchanged from your original code)
    B = len(batch)
    global_views = []
    for g in range(2):
        values_list = [batch[i]['global_views'][g][0] for i in range(B)]
        indices_list = [batch[i]['global_views'][g][1] for i in range(B)]
        global_views.append((values_list, indices_list))
    
    local_views = []
    for l in range(8):
        values_list = [batch[i]['local_views'][l][0] for i in range(B)]
        indices_list = [batch[i]['local_views'][l][1] for i in range(B)]
        local_views.append((values_list, indices_list))
    
    return {'global_views': global_views, 'local_views': local_views}