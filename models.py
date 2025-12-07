"""
Neural Network Model Definitions
Contains: LeakyRNN, DaleRNN, SparseRNN, NeuromodulatedRNN
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class LeakyRNN(nn.Module):
    """
    Basic LeakyRNN (baseline for all experiments)
    """
    def __init__(self, input_size: int, hidden_size: int, output_size: int,
                 alpha: float = 0.2, noise_std: float = 0.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.alpha = alpha
        self.noise_std = noise_std
        
        self.W_in = nn.Linear(input_size, hidden_size)
        self.W_rec = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_out = nn.Linear(hidden_size, output_size)
        
        # Initialization
        nn.init.orthogonal_(self.W_rec.weight, gain=0.9)
    
    def forward(self, x, h=None):
        batch_size, seq_len, _ = x.shape
        if h is None:
            h = torch.zeros(batch_size, self.hidden_size, device=x.device)
        
        outputs = []
        for t in range(seq_len):
            inp = self.W_in(x[:, t])
            rec = self.W_rec(h)
            
            if self.training and self.noise_std > 0:
                noise = torch.randn_like(h) * self.noise_std
                h = (1 - self.alpha) * h + self.alpha * torch.tanh(inp + rec + noise)
            else:
                h = (1 - self.alpha) * h + self.alpha * torch.tanh(inp + rec)
            
            outputs.append(self.W_out(h))
        
        return torch.stack(outputs, dim=1), h


class DaleRNN(nn.Module):
    """
    Dale-constrained RNN (each neuron is either excitatory or inhibitory)
    Key implementation:
        W_eff = ReLU(W_raw) * dale_mask
        dale_mask: +1 (excitatory) or -1 (inhibitory)
    """
    def __init__(self, input_size: int, hidden_size: int, output_size: int,
                 alpha: float = 0.2, exc_ratio: float = 0.8):
        super().__init__()
        self.hidden_size = hidden_size
        self.alpha = alpha
        
        self.W_in = nn.Linear(input_size, hidden_size)
        self.W_raw = nn.Parameter(torch.randn(hidden_size, hidden_size) * 0.1)
        self.W_out = nn.Linear(hidden_size, output_size)
        
        # Dale mask: 80% excitatory(+1), 20% inhibitory(-1)
        n_exc = int(hidden_size * exc_ratio)
        dale_mask = torch.ones(hidden_size)
        dale_mask[n_exc:] = -1
        self.register_buffer('dale_mask', dale_mask)
    
    def forward(self, x, h=None):
        batch_size, seq_len, _ = x.shape
        if h is None:
            h = torch.zeros(batch_size, self.hidden_size, device=x.device)
        
        # Apply Dale constraint: ReLU ensures non-negative, dale_mask determines sign
        W_eff = F.relu(self.W_raw) * self.dale_mask.unsqueeze(0)
        
        outputs = []
        for t in range(seq_len):
            inp = self.W_in(x[:, t])
            rec = F.linear(h, W_eff)
            h = (1 - self.alpha) * h + self.alpha * torch.tanh(inp + rec)
            outputs.append(self.W_out(h))
        
        return torch.stack(outputs, dim=1), h


class SparseRNN(nn.Module):
    """
    Sparse connectivity RNN (simulates ~10% connectivity in the brain)
    Key implementation:
        W_sparse = W * binary_mask
        mask is generated at initialization and fixed during training
    """
    def __init__(self, input_size: int, hidden_size: int, output_size: int,
                 alpha: float = 0.2, sparsity: float = 0.9):
        super().__init__()
        self.hidden_size = hidden_size
        self.alpha = alpha
        
        self.W_in = nn.Linear(input_size, hidden_size)
        self.W_rec = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_out = nn.Linear(hidden_size, output_size)
        
        # Sparse mask: 90% of connections are pruned
        mask = (torch.rand(hidden_size, hidden_size) > sparsity).float()
        self.register_buffer('sparse_mask', mask)
        
        nn.init.orthogonal_(self.W_rec.weight, gain=0.9)
    
    def forward(self, x, h=None):
        batch_size, seq_len, _ = x.shape
        if h is None:
            h = torch.zeros(batch_size, self.hidden_size, device=x.device)
        
        # Apply sparse mask
        W_sparse = self.W_rec.weight * self.sparse_mask
        
        outputs = []
        for t in range(seq_len):
            inp = self.W_in(x[:, t])
            rec = F.linear(h, W_sparse)
            h = (1 - self.alpha) * h + self.alpha * torch.tanh(inp + rec)
            outputs.append(self.W_out(h))
        
        return torch.stack(outputs, dim=1), h


class NeuromodulatedRNN(nn.Module):
    """
    Neuromodulated RNN (modulates neural gain based on reward prediction error (RPE))
    Key implementation:
        value_head predicts expected reward
        RPE = actual_reward - predicted_reward
        gain = 1 + α * tanh(RPE)
        h = h_raw * gain
    """
    def __init__(self, input_size: int, hidden_size: int, output_size: int,
                 alpha: float = 0.2, neuromod_strength: float = 0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.alpha = alpha
        self.neuromod_strength = neuromod_strength
        
        self.W_in = nn.Linear(input_size, hidden_size)
        self.W_rec = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_out = nn.Linear(hidden_size, output_size)
        self.value_head = nn.Linear(hidden_size, 1)  # Predict expected reward
        
        nn.init.orthogonal_(self.W_rec.weight, gain=0.9)
    
    def forward(self, x, h=None, reward=None):
        batch_size, seq_len, _ = x.shape
        if h is None:
            h = torch.zeros(batch_size, self.hidden_size, device=x.device)
        
        outputs, rpes, values = [], [], []
        
        for t in range(seq_len):
            # Predict expected reward
            value = self.value_head(h).squeeze(-1)
            values.append(value)
            
            # Compute RPE
            if reward is not None:
                rpe = reward[:, t] - value
            else:
                rpe = torch.zeros(batch_size, device=x.device)
            rpes.append(rpe)
            
            # Compute gain modulation based on RPE
            gain = 1 + self.neuromod_strength * torch.tanh(rpe)
            
            # RNN update
            inp = self.W_in(x[:, t])
            rec = self.W_rec(h)
            h_raw = (1 - self.alpha) * h + self.alpha * torch.tanh(inp + rec)
            
            # Apply gain modulation
            h = h_raw * gain.unsqueeze(-1)
            outputs.append(self.W_out(h))
        
        return {
            "outputs": torch.stack(outputs, dim=1),
            "hidden": h,
            "rpes": torch.stack(rpes, dim=1),
            "values": torch.stack(values, dim=1)
        }


class MultiTimescaleNeuromodRNN(nn.Module):
    """
    Multi-timescale neuromodulation RNN (fast RPE + slow tonic signal)
    """
    def __init__(self, input_size: int, hidden_size: int, output_size: int,
                 alpha: float = 0.2, neuromod_strength: float = 0.3,
                 tonic_tau: float = 0.02):
        super().__init__()
        self.hidden_size = hidden_size
        self.alpha = alpha
        self.neuromod_strength = neuromod_strength
        self.tonic_tau = tonic_tau
        
        self.W_in = nn.Linear(input_size, hidden_size)
        self.W_rec = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_out = nn.Linear(hidden_size, output_size)
        self.value_head = nn.Linear(hidden_size, 1)
        
        nn.init.orthogonal_(self.W_rec.weight, gain=0.9)
    
    def forward(self, x, h=None, reward=None):
        batch_size, seq_len, _ = x.shape
        if h is None:
            h = torch.zeros(batch_size, self.hidden_size, device=x.device)
        
        tonic = torch.zeros(batch_size, device=x.device)
        outputs, rpes = [], []
        
        for t in range(seq_len):
            value = self.value_head(h).squeeze(-1)
            
            if reward is not None:
                rpe = reward[:, t] - value
            else:
                rpe = torch.zeros(batch_size, device=x.device)
            rpes.append(rpe)
            
            # Update slow tonic signal
            tonic = (1 - self.tonic_tau) * tonic + self.tonic_tau * rpe
            
            # Combine fast and slow signals
            combined = rpe + 0.5 * tonic
            gain = 1 + self.neuromod_strength * torch.tanh(combined)
            
            inp = self.W_in(x[:, t])
            rec = self.W_rec(h)
            h_raw = (1 - self.alpha) * h + self.alpha * torch.tanh(inp + rec)
            h = h_raw * gain.unsqueeze(-1)
            outputs.append(self.W_out(h))
        
        return {
            "outputs": torch.stack(outputs, dim=1),
            "hidden": h,
            "rpes": torch.stack(rpes, dim=1)
        }
