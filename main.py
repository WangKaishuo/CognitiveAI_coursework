"""
Main script - Run all experiments
"""
import argparse
from pathlib import Path
import torch
from utils import TrainingConfig

def main():
    parser = argparse.ArgumentParser(description="Run experiments")
    parser.add_argument("--exp", type=int, choices=[1, 2, 3], 
                       help="Run specific experiment (1, 2, or 3), run all if not specified")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=str, default="results")
    args = parser.parse_args()
    
    config = TrainingConfig(
        hidden_size=64,
        epochs=100,
        lr=0.001,
        batch_size=64,
        seq_len=100
    )
    
    output_base = Path(args.output)
    
    experiments = []
    if args.exp is None:
        experiments = [1, 2, 3]
    else:
        experiments = [args.exp]
    
    for exp_num in experiments:
        if exp_num == 1:
            from exp1 import run_experiment as run_exp1
            run_exp1(config, output_base / "exp1", args.device)
            
        elif exp_num == 2:
            from exp2 import run_experiment as run_exp2
            run_exp2(config, output_base / "exp2", args.device)
            
        elif exp_num == 3:
            from exp3 import run_experiment as run_exp3
            run_exp3(config, output_base / "exp3", args.device)

    print("All experiments completed!")
    print(f"Results saved to: {output_base}")

if __name__ == "__main__":
    main()
