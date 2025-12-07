"""
Training Utilities Module
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict
from dataclasses import dataclass


@dataclass
class TrainingConfig:
    hidden_size: int = 64
    epochs: int = 100
    lr: float = 0.001
    batch_size: int = 64
    seq_len: int = 100
    grad_clip: float = 1.0


class Trainer:
    """General purpose trainer"""
    def __init__(self, model: nn.Module, device: str = "cuda",
                 lr: float = 1e-3, grad_clip: float = 1.0):
        self.model = model.to(device)
        self.device = device
        self.grad_clip = grad_clip
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    def masked_ce_loss(self, logits, targets, masks):
        """Compute masked cross-entropy loss"""
        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(-1, C), targets.view(-1), reduction='none')
        loss = loss.view(B, T)
        loss = (loss * masks).sum() / masks.sum().clamp(min=1)
        return loss
    
    def train_epoch(self, dataloader) -> Dict[str, float]:
        self.model.train()
        total_loss, total_correct, total_samples = 0.0, 0, 0
        
        for inputs, targets, masks in dataloader:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            masks = masks.to(self.device)
            
            self.optimizer.zero_grad()
            
            result = self.model(inputs)
            if isinstance(result, dict):
                logits = result["outputs"]
            else:
                logits, _ = result
            
            loss = self.masked_ce_loss(logits, targets, masks)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
            
            # Compute accuracy
            preds = logits.argmax(dim=-1)
            decision_mask = (targets > 0) & (masks > 0)
            if decision_mask.sum() > 0:
                total_correct += (preds[decision_mask] == targets[decision_mask]).sum().item()
                total_samples += decision_mask.sum().item()
            
            total_loss += loss.item()
        
        return {
            "loss": total_loss / len(dataloader),
            "acc": total_correct / total_samples if total_samples > 0 else 0
        }
    
    @torch.no_grad()
    def evaluate(self, dataloader) -> Dict[str, float]:
        """Evaluate model"""
        self.model.eval()
        total_correct, total_samples = 0, 0
        
        for inputs, targets, masks in dataloader:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            masks = masks.to(self.device)
            
            result = self.model(inputs)
            if isinstance(result, dict):
                logits = result["outputs"]
            else:
                logits, _ = result
            
            preds = logits.argmax(dim=-1)
            decision_mask = (targets > 0) & (masks > 0)
            
            if decision_mask.sum() > 0:
                total_correct += (preds[decision_mask] == targets[decision_mask]).sum().item()
                total_samples += decision_mask.sum().item()
        
        return {"acc": total_correct / total_samples if total_samples > 0 else 0}
