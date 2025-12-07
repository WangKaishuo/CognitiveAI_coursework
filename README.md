# Brain-Inspired RNN Experiments

## Project Structure

```
neurogym_project/
├── models.py           # Model (LeakyRNN, DaleRNN, SparseRNN, NeuromodRNN)
├── tasks.py            # Load data
├── analysis.py         # Analysis (PCA, robustness tests)
├── utils.py            # Training utilities
├── exp1.py   # Experiment 1: Anti-Reach task
├── exp2.py         # Experiment 2: Delay Match to Sample
├── exp3.py    # Experiment 3: Neuromodulation (Innovation)
└── main.py             # Main run script

```
## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Run all experiments
python main.py

# Run only experiment 1
python main.py --exp 1

# Run only experiment 2
python main.py --exp 2

# Run only experiment 3
python main.py --exp 3

# Use CPU
python main.py --device cpu
```

## Experiment Descriptions

### Experiment 1: Anti-Reach Task
Compare three models on a perceptual-motor task:
- LeakyRNN (baseline)
- DaleRNN (E/I separation)
- SparseRNN (sparse connectivity)

### Experiment 2: Delay Match to Sample (DMS)
Test working memory capability & analyze effects of different constraints on persistent activity.

### Experiment 3: Neuromodulation and Rule Switching (Innovation)
Test NeuromodRNN's adaptation ability on contingency reversal task & verify the RPE-gain mechanism hypothesis.
