"""
Task and Data Loading Module
"""
import torch
from torch.utils.data import Dataset, DataLoader
import neurogym as ngym
import numpy as np


class NeuroGymDataset(Dataset):
    """Wrap NeuroGym environment as PyTorch Dataset"""
    
    def __init__(self, env_name: str, num_trials: int, seq_len: int = 100, **env_kwargs):
        self.env = ngym.make(env_name, **env_kwargs)
        self.num_trials = num_trials
        self.seq_len = seq_len
        self.data = self.generate_data()
    
    def generate_data(self):
        inputs, targets, masks = [], [], []
        
        for _ in range(self.num_trials):
            self.env.reset()
            obs_list, target_list = [], []
            
            for _ in range(self.seq_len):
                action = 0
                obs, reward, done, truncated, info = self.env.step(action)
                obs_list.append(obs)
                target_list.append(info.get('gt', 0))
                if done:
                    break
            
            # Pad to fixed length
            while len(obs_list) < self.seq_len:
                obs_list.append(np.zeros_like(obs_list[0]))
                target_list.append(0)
            
            inputs.append(np.array(obs_list[:self.seq_len]))
            targets.append(np.array(target_list[:self.seq_len]))
            
            # mask: positions with non-zero targets need loss computation
            mask = (np.array(target_list[:self.seq_len]) > 0).astype(np.float32)
            masks.append(mask)
        
        return {
            'inputs': torch.FloatTensor(np.array(inputs)),
            'targets': torch.LongTensor(np.array(targets)),
            'masks': torch.FloatTensor(np.array(masks))
        }
    
    def __len__(self):
        return self.num_trials
    
    def __getitem__(self, idx):
        return (self.data['inputs'][idx], 
                self.data['targets'][idx], 
                self.data['masks'][idx])


def create_dataloaders(env_name: str, n_train: int = 3000, n_val: int = 500,
                       batch_size: int = 64, seq_len: int = 100, **env_kwargs):
    """Create training and validation dataloaders"""
    train_ds = NeuroGymDataset(env_name, n_train, seq_len, **env_kwargs)
    val_ds = NeuroGymDataset(env_name, n_val, seq_len, **env_kwargs)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    
    # Get input/output dimensions
    sample_obs = train_ds.env.observation_space.shape[0]
    sample_act = train_ds.env.action_space.n
    
    info = {
        'input_size': sample_obs,
        'output_size': sample_act,
        'env_name': env_name
    }
    
    return train_loader, val_loader, info
