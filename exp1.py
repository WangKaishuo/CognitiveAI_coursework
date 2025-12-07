"""
Experiment 1: Anti-Reach Task
Compare LeakyRNN, DaleRNN, SparseRNN
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json

from models import LeakyRNN, DaleRNN, SparseRNN
from tasks import create_dataloaders
from utils import Trainer, TrainingConfig
from analysis import HiddenStateAnalyzer, test_dropout_robustness, test_noise_robustness


def run_experiment(config: TrainingConfig, output_dir: Path, device: str = "cuda"):
    output_dir.mkdir(parents=True, exist_ok=True)
    print("Experiment 1: Anti-Reach Task")
    
    # Create data
    train_loader, val_loader, info = create_dataloaders(
        "AntiReach-v0", n_train=3000, n_val=500,
        batch_size=config.batch_size, seq_len=config.seq_len
    )
    
    input_size = info["input_size"]
    output_size = info["output_size"]

    models = {
        "LeakyRNN": LeakyRNN(input_size, config.hidden_size, output_size),
        "DaleRNN": DaleRNN(input_size, config.hidden_size, output_size),
        "SparseRNN": SparseRNN(input_size, config.hidden_size, output_size)
    }
    
    results = {}
    
    # Train each model
    for name, model in models.items():
        print(f"\nTraining {name}...")
        trainer = Trainer(model, device, lr=config.lr, grad_clip=config.grad_clip)
        
        history = {"train_acc": [], "val_acc": []}
        
        for epoch in range(config.epochs):
            train_metrics = trainer.train_epoch(train_loader)
            val_metrics = trainer.evaluate(val_loader)
            
            history["train_acc"].append(train_metrics["acc"])
            history["val_acc"].append(val_metrics["acc"])
            
            if (epoch + 1) % 20 == 0:
                print(f"  Epoch {epoch+1}: val_acc = {val_metrics['acc']:.4f}")
        
        # Analysis
        analyzer = HiddenStateAnalyzer(model, device)
        analyzer.collect_hidden_states(val_loader)
        pr = analyzer.compute_participation_ratio()
        
        dropout_results = test_dropout_robustness(model, val_loader, device)
        noise_results = test_noise_robustness(model, val_loader, device)
        
        results[name] = {
            "history": history,
            "final_acc": history["val_acc"][-1],
            "participation_ratio": pr,
            "dropout_robustness": dropout_results,
            "noise_robustness": noise_results
        }

        torch.save(model.state_dict(), output_dir / f"model_{name.lower()}.pt")

    plot_results(results, output_dir)
    
    # Save results
    summary = {
        name: {
            "final_acc": r["final_acc"],
            "participation_ratio": r["participation_ratio"]
        }
        for name, r in results.items()
    }
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nResults saved to: {output_dir}")
    return results


def plot_results(results: dict, output_dir: Path):
    colors = {"LeakyRNN": "blue", "DaleRNN": "green", "SparseRNN": "orange"}
    
    # 1. Training curves
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, r in results.items():
        ax.plot(r["history"]["val_acc"], label=name, color=colors[name], linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Accuracy")
    ax.set_title("Training Curves")
    ax.legend()
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(output_dir / "training_curves.png", dpi=150)
    plt.close()
    
    # 2. Robustness curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Dropout robustness
    for name, r in results.items():
        dr = r["dropout_robustness"]
        axes[0].plot(dr["dropout_rates"], dr["accuracies"], 
                    label=name, color=colors[name], linewidth=2, marker='o')
    axes[0].set_xlabel("Dropout Rate")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Dropout Robustness")
    axes[0].legend()
    
    # Noise robustness
    for name, r in results.items():
        nr = r["noise_robustness"]
        axes[1].plot(nr["noise_levels"], nr["accuracies"],
                    label=name, color=colors[name], linewidth=2, marker='o')
    axes[1].set_xlabel("Noise Std")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Noise Robustness")
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / "robustness_curves.png", dpi=150)
    plt.close()
    
    # 3. Dimensionality comparison
    fig, ax = plt.subplots(figsize=(6, 4))
    names = list(results.keys())
    prs = [results[n]["participation_ratio"] for n in names]
    bars = ax.bar(names, prs, color=[colors[n] for n in names])
    ax.set_ylabel("Participation Ratio")
    ax.set_title("Effective Dimensionality")
    for bar, pr in zip(bars, prs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
               f'{pr:.1f}', ha='center', fontsize=10)
    plt.tight_layout()
    plt.savefig(output_dir / "dimensionality_comparison.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    config = TrainingConfig(hidden_size=64, epochs=100, lr=0.001)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_experiment(config, Path("results/exp1"), device)
