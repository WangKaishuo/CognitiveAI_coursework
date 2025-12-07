"""
Experiment 3: Neuromodulation and Rule Switching (Innovation)
Test NeuromodRNN's adaptation ability on contingency reversal task
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
from typing import Dict

from models import LeakyRNN, NeuromodulatedRNN, MultiTimescaleNeuromodRNN
from tasks import create_dataloaders
from utils import TrainingConfig


class ReversedTargetDataLoader:
    """DataLoader wrapper that reverses targets (for contingency reversal)"""
    
    def __init__(self, dataloader, n_classes: int):
        self.dataloader = dataloader
        self.n_classes = n_classes
        self.cached_data = None
    
    def cache_data(self):
        if self.cached_data is None:
            self.cached_data = []
            for inputs, targets, masks in self.dataloader:
                reversed_targets = targets.clone()
                non_fixation = targets > 0
                reversed_targets[non_fixation] = self.n_classes - targets[non_fixation]
                self.cached_data.append((inputs, reversed_targets, masks))
    
    def __iter__(self):
        self.cache_data()
        for batch in self.cached_data:
            yield batch
    
    def __len__(self):
        return len(self.dataloader)


class AdaptiveTrainer:
    """Trainer with neuromodulation tracking support"""
    
    def __init__(self, model: nn.Module, device: str, lr: float = 1e-3, grad_clip: float = 1.0):
        self.model = model.to(device)
        self.device = device
        self.grad_clip = grad_clip
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    def train_epoch(self, dataloader) -> Dict:
        self.model.train()
        total_loss, total_correct, total_samples = 0.0, 0, 0
        
        for inputs, targets, masks in dataloader:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            masks = masks.to(self.device)
            
            self.optimizer.zero_grad()
            result = self.model(inputs)
            logits = result["outputs"] if isinstance(result, dict) else result[0]
            
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(-1, C), targets.view(-1), reduction='none')
            loss = (loss.view(B, T) * masks).sum() / masks.sum().clamp(min=1)
            
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
            
            preds = logits.argmax(dim=-1)
            decision_mask = (targets > 0) & (masks > 0)
            if decision_mask.sum() > 0:
                total_correct += (preds[decision_mask] == targets[decision_mask]).sum().item()
                total_samples += decision_mask.sum().item()
            total_loss += loss.item()
        
        return {"loss": total_loss / len(dataloader), 
                "acc": total_correct / total_samples if total_samples > 0 else 0}
    
    @torch.no_grad()
    def evaluate(self, dataloader) -> Dict:
        self.model.eval()
        total_correct, total_samples = 0, 0
        
        for inputs, targets, masks in dataloader:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            masks = masks.to(self.device)
            
            result = self.model(inputs)
            logits = result["outputs"] if isinstance(result, dict) else result[0]
            preds = logits.argmax(dim=-1)
            decision_mask = (targets > 0) & (masks > 0)
            if decision_mask.sum() > 0:
                total_correct += (preds[decision_mask] == targets[decision_mask]).sum().item()
                total_samples += decision_mask.sum().item()
        
        return {"acc": total_correct / total_samples if total_samples > 0 else 0}
    
    @torch.no_grad()
    def compute_rpe_gain(self, dataloader) -> Dict:
        """Compute RPE and Gain for mechanism verification"""
        self.model.eval()
        all_rpes, all_gains = [], []
        
        for inputs, targets, masks in dataloader:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            
            result = self.model(inputs)
            logits = result["outputs"] if isinstance(result, dict) else result[0]
            preds = logits.argmax(dim=-1)
            correct = (preds == targets).float()
            reward = 2 * correct - 1
            
            if hasattr(self.model, 'value_head'):
                result = self.model(inputs, reward=reward)
                if "rpes" in result:
                    rpe = result["rpes"].mean().item()
                    gain = 1 + self.model.neuromod_strength * np.tanh(rpe)
                    all_rpes.append(rpe)
                    all_gains.append(gain)
        
        return {"rpe": np.mean(all_rpes) if all_rpes else 0,
                "gain": np.mean(all_gains) if all_gains else 1}


def run_switching_experiment(model, name, device, config, phase1_epochs=50, phase2_epochs=50):
    """Run rule switching experiment for a single model"""
    results = {"phase1_acc": [], "phase2_acc": [], "switch_point": phase1_epochs}
    trainer = AdaptiveTrainer(model, device, lr=config.lr, grad_clip=config.grad_clip)
    
    # Normal training
    train_loader, val_loader, info = create_dataloaders(
        "AntiReach-v0", n_train=3000, n_val=500,
        batch_size=config.batch_size, seq_len=config.seq_len)
    
    for epoch in range(phase1_epochs):
        trainer.train_epoch(train_loader)
        val_metrics = trainer.evaluate(val_loader)
        results["phase1_acc"].append(val_metrics["acc"])
    
    # Reversed rules
    train_loader2, val_loader2, info2 = create_dataloaders(
        "AntiReach-v0", n_train=3000, n_val=500,
        batch_size=config.batch_size, seq_len=config.seq_len)
    train_reversed = ReversedTargetDataLoader(train_loader2, info2["output_size"])
    val_reversed = ReversedTargetDataLoader(val_loader2, info2["output_size"])
    
    for epoch in range(phase2_epochs):
        trainer.train_epoch(train_reversed)
        val_metrics = trainer.evaluate(val_reversed)
        results["phase2_acc"].append(val_metrics["acc"])
    
    # Compute adaptation metrics
    phase2_accs = np.array(results["phase2_acc"])
    final_perf = phase2_accs[-1]
    threshold = 0.8 * final_perf
    epochs_to_80 = np.argmax(phase2_accs >= threshold) + 1 if np.any(phase2_accs >= threshold) else phase2_epochs
    
    results["epochs_to_80pct"] = int(epochs_to_80)
    results["adaptation_auc"] = float(np.trapz(phase2_accs) / phase2_epochs)
    results["final_phase1_acc"] = float(results["phase1_acc"][-1])
    results["final_phase2_acc"] = float(results["phase2_acc"][-1])
    return results


def track_rpe_gain_dynamics(model, device, config, epochs_before=10, epochs_after=10):
    """Track RPE and Gain dynamics around the rule switch"""
    results = {"epochs": list(range(-epochs_before, epochs_after + 1)), "rpe": [], "gain": [], "accuracy": []}
    trainer = AdaptiveTrainer(model, device, lr=config.lr, grad_clip=config.grad_clip)
    
    # Phase 1 data
    train_loader1, val_loader1, _ = create_dataloaders(
        "AntiReach-v0", n_train=3000, n_val=500,
        batch_size=config.batch_size, seq_len=config.seq_len)
    
    # Phase 2 data (reversed)
    train_loader2, val_loader2, info2 = create_dataloaders(
        "AntiReach-v0", n_train=3000, n_val=500,
        batch_size=config.batch_size, seq_len=config.seq_len)
    train_reversed = ReversedTargetDataLoader(train_loader2, info2["output_size"])
    val_reversed = ReversedTargetDataLoader(val_loader2, info2["output_size"])
    
    # Phase 1: Train and track last few epochs
    total_phase1 = 40 + epochs_before
    for epoch in range(total_phase1):
        trainer.train_epoch(train_loader1)
        if epoch >= total_phase1 - epochs_before:
            val_metrics = trainer.evaluate(val_loader1)
            rpe_gain = trainer.compute_rpe_gain(val_loader1)
            results["rpe"].append(rpe_gain["rpe"])
            results["gain"].append(rpe_gain["gain"])
            results["accuracy"].append(val_metrics["acc"])
    
    # Switch point
    rpe_gain_switch = trainer.compute_rpe_gain(val_reversed)
    val_switch = trainer.evaluate(val_reversed)
    results["rpe"].append(rpe_gain_switch["rpe"])
    results["gain"].append(rpe_gain_switch["gain"])
    results["accuracy"].append(val_switch["acc"])
    
    # Phase 2: Track first few epochs
    for epoch in range(epochs_after):
        trainer.train_epoch(train_reversed)
        val_metrics = trainer.evaluate(val_reversed)
        rpe_gain = trainer.compute_rpe_gain(val_reversed)
        results["rpe"].append(rpe_gain["rpe"])
        results["gain"].append(rpe_gain["gain"])
        results["accuracy"].append(val_metrics["acc"])
    
    return results


def run_experiment(config: TrainingConfig, output_dir: Path, device: str = "cuda"):
    output_dir.mkdir(parents=True, exist_ok=True)
    print("Experiment 3: Neuromodulation and Rule Switching")
    
    # Get input/output dimensions
    _, _, info = create_dataloaders("AntiReach-v0", n_train=100, n_val=100,
                                     batch_size=32, seq_len=config.seq_len)
    input_size, output_size = info["input_size"], info["output_size"]
    
    all_results = {}

    models_to_train = [
        ("LeakyRNN", LeakyRNN(input_size, config.hidden_size, output_size)),
        ("NeuromodRNN", NeuromodulatedRNN(input_size, config.hidden_size, output_size)),
        ("MultiTimescaleNeuromod", MultiTimescaleNeuromodRNN(input_size, config.hidden_size, output_size))
    ]
    
    for name, model in models_to_train:
        print(f"\nTraining {name}...")
        results = run_switching_experiment(model, name, device, config)
        all_results[name] = results
        print(f"  Phase 1 acc: {results['final_phase1_acc']:.4f}")
        print(f"  Phase 2 acc: {results['final_phase2_acc']:.4f}")
        print(f"  Epochs to 80%: {results['epochs_to_80pct']}")
    
    # RPE/Gain dynamics tracking
    print("\nTracking RPE/Gain dynamics...")
    model_for_tracking = NeuromodulatedRNN(input_size, config.hidden_size, output_size)
    rpe_gain_results = track_rpe_gain_dynamics(model_for_tracking, device, config)

    plot_results(all_results, rpe_gain_results, output_dir)
    
    # Save results
    summary = {
        "results": {name: {k: v for k, v in r.items() if k not in ["phase1_acc", "phase2_acc"]} 
                   for name, r in all_results.items()},
        "rpe_gain_dynamics": {
            "rpe_at_switch": rpe_gain_results["rpe"][10] if len(rpe_gain_results["rpe"]) > 10 else None,
            "gain_at_switch": rpe_gain_results["gain"][10] if len(rpe_gain_results["gain"]) > 10 else None
        }
    }
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nResults saved to: {output_dir}")
    return all_results


def plot_results(all_results: Dict, rpe_gain_results: Dict, output_dir: Path):
    colors = {"LeakyRNN": "blue", "NeuromodRNN": "green", "MultiTimescaleNeuromod": "red"}
    
    # 1. Learning curves
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    
    # Full curves
    for name, r in all_results.items():
        full_curve = r["phase1_acc"] + r["phase2_acc"]
        axes[0].plot(full_curve, label=name, color=colors[name], linewidth=2)
    axes[0].axvline(50, color='black', linestyle='--', linewidth=2, label='Rule Switch')
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Contingency Reversal")
    axes[0].legend()
    axes[0].set_ylim(0, 1.05)
    
    # Phase 2 detail
    for name, r in all_results.items():
        axes[1].plot(r["phase2_acc"], label=name, color=colors[name], linewidth=2)
    axes[1].set_xlabel("Epochs after Switch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Adaptation Phase")
    axes[1].legend()
    axes[1].set_ylim(0, 1.05)
    
    # Adaptation speed comparison
    names = list(all_results.keys())
    epochs_80 = [all_results[n]["epochs_to_80pct"] for n in names]
    bars = axes[2].bar(names, epochs_80, color=[colors[n] for n in names])
    axes[2].set_ylabel("Epochs to 80%")
    axes[2].set_title("Adaptation Speed")
    for bar, e in zip(bars, epochs_80):
        axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                    str(e), ha='center', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(output_dir / "rule_switching_curves.png", dpi=150)
    plt.close()
    
    # 2. RPE/Gain dynamics
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    epochs = rpe_gain_results["epochs"]
    
    axes[0].plot(epochs, rpe_gain_results["rpe"], 'b-o', linewidth=2)
    axes[0].axvline(0, color='red', linestyle='--', linewidth=2)
    axes[0].axhline(0, color='gray', linestyle=':', alpha=0.5)
    axes[0].set_xlabel("Epoch (relative to switch)")
    axes[0].set_ylabel("RPE")
    axes[0].set_title("RPE Dynamics")
    
    axes[1].plot(epochs, rpe_gain_results["gain"], 'g-s', linewidth=2)
    axes[1].axvline(0, color='red', linestyle='--', linewidth=2)
    axes[1].axhline(1.0, color='gray', linestyle=':', alpha=0.5)
    axes[1].set_xlabel("Epoch (relative to switch)")
    axes[1].set_ylabel("Gain")
    axes[1].set_title("Gain Modulation")
    
    axes[2].plot(epochs, rpe_gain_results["accuracy"], 'k-^', linewidth=2)
    axes[2].axvline(0, color='red', linestyle='--', linewidth=2)
    axes[2].set_xlabel("Epoch (relative to switch)")
    axes[2].set_ylabel("Accuracy")
    axes[2].set_title("Accuracy")
    axes[2].set_ylim(0, 1.05)
    
    plt.tight_layout()
    plt.savefig(output_dir / "rpe_gain_dynamics.png", dpi=150)
    plt.close()

if __name__ == "__main__":
    config = TrainingConfig(hidden_size=64, epochs=100, lr=0.001)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_experiment(config, Path("results/exp3"), device)
