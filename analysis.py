"""
Analysis Tools Module (PCA , robustness tests)
"""
import torch
import torch.nn as nn
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple


class HiddenStateAnalyzer:
    def __init__(self, model: nn.Module, device: str = "cpu"):
        self.model = model
        self.device = device
        self.hidden_states = []
        self.conditions = []
    
    @torch.no_grad()
    def collect_hidden_states(self, dataloader, max_batches: int = 10):
        self.model.eval()
        self.hidden_states = []
        self.conditions = []
        
        for i, (inputs, targets, masks) in enumerate(dataloader):
            if i >= max_batches:
                break
            
            inputs = inputs.to(self.device)
            batch_size, seq_len, _ = inputs.shape
            h = None
            
            batch_hidden = []
            for t in range(seq_len):
                result = self.model(inputs[:, t:t+1], h)
                if isinstance(result, dict):
                    h = result["hidden"]
                else:
                    _, h = result
                batch_hidden.append(h.cpu().numpy())
            
            # [batch, time, hidden]
            batch_hidden = np.stack(batch_hidden, axis=1)
            self.hidden_states.append(batch_hidden)
            self.conditions.append(targets.numpy())
        
        self.hidden_states = np.concatenate(self.hidden_states, axis=0)
        self.conditions = np.concatenate(self.conditions, axis=0)
    
    def compute_pca(self, n_components: int = 3) -> Tuple[np.ndarray, PCA]:
        """Perform PCA dimensionality reduction on hidden states"""
        # Flatten to [samples, hidden]
        flat = self.hidden_states.reshape(-1, self.hidden_states.shape[-1])
        
        pca = PCA(n_components=n_components)
        transformed = pca.fit_transform(flat)
        
        # Reshape to [batch, time, components]
        transformed = transformed.reshape(
            self.hidden_states.shape[0], 
            self.hidden_states.shape[1], 
            n_components
        )
        
        return transformed, pca
    
    def compute_participation_ratio(self) -> float:
        flat = self.hidden_states.reshape(-1, self.hidden_states.shape[-1])
        
        # Compute eigenvalues of covariance matrix
        cov = np.cov(flat.T)
        eigenvalues = np.linalg.eigvalsh(cov)
        eigenvalues = np.maximum(eigenvalues, 0)  # Ensure non-negative
        
        # Participation ratio = (sum(λ))² / sum(λ²)
        sum_eig = np.sum(eigenvalues)
        sum_eig_sq = np.sum(eigenvalues ** 2)
        
        if sum_eig_sq > 0:
            return (sum_eig ** 2) / sum_eig_sq
        return 0.0


def test_dropout_robustness(model: nn.Module, dataloader, device: str,
                            dropout_rates: List[float] = [0, 0.1, 0.2, 0.3, 0.4, 0.5]) -> Dict:
    model.eval()
    results = {"dropout_rates": dropout_rates, "accuracies": []}
    
    for rate in dropout_rates:
        correct, total = 0, 0
        
        for inputs, targets, masks in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            masks = masks.to(device)
            
            with torch.no_grad():
                result = model(inputs)
                if isinstance(result, dict):
                    logits = result["outputs"]
                else:
                    logits, _ = result
                
                # Apply dropout to output
                if rate > 0:
                    drop_mask = (torch.rand_like(logits[:,:,0]) > rate).float()
                    logits = logits * drop_mask.unsqueeze(-1)
                
                preds = logits.argmax(dim=-1)
                decision_mask = (targets > 0) & (masks > 0)
                
                if decision_mask.sum() > 0:
                    correct += (preds[decision_mask] == targets[decision_mask]).sum().item()
                    total += decision_mask.sum().item()
        
        acc = correct / total if total > 0 else 0
        results["accuracies"].append(acc)
    
    return results


def test_noise_robustness(model: nn.Module, dataloader, device: str,
                          noise_levels: List[float] = [0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]) -> Dict:
    model.eval()
    results = {"noise_levels": noise_levels, "accuracies": []}
    
    for noise_std in noise_levels:
        correct, total = 0, 0
        
        for inputs, targets, masks in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            masks = masks.to(device)
            
            # Add noise
            if noise_std > 0:
                noise = torch.randn_like(inputs) * noise_std
                inputs = inputs + noise
            
            with torch.no_grad():
                result = model(inputs)
                if isinstance(result, dict):
                    logits = result["outputs"]
                else:
                    logits, _ = result
                
                preds = logits.argmax(dim=-1)
                decision_mask = (targets > 0) & (masks > 0)
                
                if decision_mask.sum() > 0:
                    correct += (preds[decision_mask] == targets[decision_mask]).sum().item()
                    total += decision_mask.sum().item()
        
        acc = correct / total if total > 0 else 0
        results["accuracies"].append(acc)
    
    return results
