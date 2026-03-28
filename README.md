# MLOps with Weights & Biases — NLP Sentiment Analysis

End-to-end MLOps pipeline for training and tracking NLP sentiment classification models (LSTM, GRU, Transformer) on the IMDB dataset using [Weights & Biases](https://wandb.ai).

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Architecture](#architecture)
3. [Prerequisites](#prerequisites)
4. [Setup](#setup)
5. [Configuration](#configuration)
6. [Running the Experiments](#running-the-experiments)
   - [LSTM Training](#lstm-training)
   - [Transformer Training](#transformer-training)
   - [GRU Training](#gru-training)
7. [Hyperparameter Sweeps](#hyperparameter-sweeps)
8. [W&B Experiment Results](#wb-experiment-results)
   - [LSTM Results](#lstm-results)
   - [Transformer Results](#transformer-results)
9. [Project Structure](#project-structure)
10. [Key Components](#key-components)

---

## Project Overview

This project demonstrates an MLOps workflow for NLP text classification with full experiment tracking via W&B. It trains models to classify IMDB movie reviews as **Positive** or **Negative** sentiment.

**What is tracked in W&B:**
- Training/validation loss and accuracy per batch and epoch
- ROC curves and Precision-Recall curves
- Confusion matrices (static image + interactive)
- Sample predictions table
- Gradient norms and learning rate schedules
- System metrics (CPU, memory, disk, network)
- Model artifacts and checkpoints
- Hyperparameter configs and run summaries

---

## Architecture

```
MLOps_WandB/
├── main.py          # Entry point — CLI argument parsing, W&B init, training orchestration
├── config.py        # Centralized dataclass config (all hyperparameters)
├── dataset.py       # Vocabulary, tokenization, IMDB data loading, DataLoaders
├── model.py         # LSTMClassifier, GRUClassifier, TransformerClassifier, factory fn
├── train.py         # Trainer class with callback system, optimizer, scheduler
├── callbacks.py     # W&B callbacks: metrics, confusion matrix, ROC, predictions, gradients
├── artifacts.py     # W&B artifact management for model checkpointing
├── sweep.py         # Bayesian hyperparameter sweep configuration
└── visualizations.py
```

**Models supported:**

| Model | Architecture | Notes |
|-------|-------------|-------|
| `lstm` | Bidirectional LSTM + attention | Default; stable and fast |
| `gru` | Bidirectional GRU | Lighter than LSTM |
| `transformer` | Transformer Encoder + positional encoding | Highest capacity |

---

## Prerequisites

- Python 3.8+
- PyTorch 1.12+ (CPU or CUDA)
- A [Weights & Biases account](https://wandb.ai/site) (free)

---

## Setup

### 1. Clone / navigate to the project

```bash
cd MLOps_WandB
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install torch torchvision torchaudio
pip install wandb datasets scikit-learn matplotlib seaborn tqdm
```

### 4. Log in to Weights & Biases

```bash
wandb login
```

You will be prompted to paste your API key from [wandb.ai/authorize](https://wandb.ai/authorize).

---

## Configuration

All hyperparameters are centralized in [config.py](config.py) via the `Config` dataclass. Key defaults:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model_type` | `lstm` | Model architecture: `lstm`, `gru`, `transformer` |
| `epochs` | `10` | Number of training epochs |
| `batch_size` | `32` | Batch size |
| `learning_rate` | `1e-3` | Initial learning rate |
| `embedding_dim` | `128` | Token embedding dimension |
| `hidden_dim` | `256` | LSTM/GRU hidden size / Transformer feedforward dim |
| `num_layers` | `2` | Number of recurrent or transformer layers |
| `dropout` | `0.3` | Dropout rate |
| `bidirectional` | `True` | Use bidirectional LSTM/GRU |
| `max_length` | `256` | Max token sequence length |
| `train_samples` | `5000` | Training samples (set `None` for full 25k) |
| `test_samples` | `1000` | Validation samples (set `None` for full 25k) |
| `optimizer` | `adamw` | `adam`, `adamw`, or `sgd` |
| `scheduler` | `cosine` | `cosine`, `step`, or `none` |
| `early_stopping` | `True` | Enable early stopping |
| `patience` | `3` | Early stopping patience (epochs) |

CLI flags override these defaults at runtime.

---

## Running the Experiments

### LSTM Training

Train the bidirectional LSTM with attention:

```bash
python main.py \
  --model lstm \
  --project nlp-sentiment-analysis \
  --run-name lstm-baseline \
  --epochs 10 \
  --batch-size 32 \
  --lr 1e-3 \
  --train-samples 5000 \
  --test-samples 1000
```

**Quick test run (fewer samples):**

```bash
python main.py --model lstm --epochs 3 --train-samples 1000 --test-samples 200
```

---

### Transformer Training

Train the Transformer encoder:

```bash
python main.py \
  --model transformer \
  --project nlp-sentiment-analysis \
  --run-name transformer-v1 \
  --epochs 10 \
  --batch-size 32 \
  --lr 1e-3 \
  --train-samples 5000 \
  --test-samples 1000
```

---

### GRU Training

```bash
python main.py \
  --model gru \
  --project nlp-sentiment-analysis \
  --run-name gru-baseline \
  --epochs 10 \
  --batch-size 32 \
  --lr 1e-3
```

---

### All CLI Arguments

```
--project        W&B project name         (default: nlp-sentiment-analysis)
--run-name       W&B run display name     (default: auto-generated)
--model          Model type               (choices: lstm, gru, transformer)
--epochs         Number of epochs         (default: 3)
--batch-size     Batch size               (default: 52)
--lr             Learning rate            (default: 1e-3)
--train-samples  # training samples       (default: 5000)
--test-samples   # validation samples     (default: 1000)
```

---

## Hyperparameter Sweeps

Run a Bayesian hyperparameter sweep across all three model types:

```bash
python sweep.py
```

The sweep searches over:
- `model_type`: lstm, gru, transformer
- `embedding_dim`: 64, 128, 256
- `hidden_dim`: 128, 256, 512
- `num_layers`: 1, 2, 3
- `dropout`: uniform [0.1, 0.5]
- `learning_rate`: log-uniform [1e-5, 1e-2]
- `batch_size`: 16, 32, 64
- `optimizer`: adam, adamw
- `scheduler`: cosine, step, none

The sweep uses **Bayesian optimization** maximizing `val/accuracy` with Hyperband early termination.

---

## W&B Experiment Results

### LSTM Results

#### Run Overview & Config
The LSTM baseline run (`lstm-baseline`) shows the full config logged to W&B alongside the run summary with best validation metrics.

![LSTM Run Overview](screenshots/lstm/image3.png)

#### ROC Curve & Confusion Matrix
After each epoch, the ROC/PR curves and confusion matrix are automatically logged. The blue diagonal in the confusion matrix indicates good separation between Negative and Positive classes.

![LSTM ROC and Confusion Matrix](screenshots/lstm/image1.png)

#### System Metrics
W&B automatically captures system-level metrics throughout the run — network I/O, disk utilization, CPU threads, and process memory.

![LSTM System Metrics](screenshots/lstm/image2.png)

#### Saved Artifacts
All run artifacts are versioned and stored in W&B: model checkpoint (`best_model.pt`), `config.yaml`, `output.log`, `requirements.txt`, and W&B metadata.

![LSTM Artifacts](screenshots/lstm/image4.png)

---

### Transformer Results

#### Run Overview & Config
The Transformer run (`transformer-v1`) shows a larger model config with positional encoding and multi-head attention, tracked alongside all hyperparameters and run summary metrics.

![Transformer Run Overview](screenshots/transformer/image3.png)

#### Sample Predictions Table
The `SamplePredictionsLogger` callback logs a W&B Table each epoch showing review text, true label, predicted label, and prediction confidence — making it easy to inspect model behavior interactively.

![Transformer Predictions Table](screenshots/transformer/image1.png)

#### System Metrics
The Transformer run shows higher memory and CPU utilization compared to LSTM due to the attention mechanism's quadratic complexity with sequence length.

![Transformer System Metrics](screenshots/transformer/image2.png)

#### Saved Artifacts
Transformer artifacts are versioned identically — `best_model.pt` (49MB, larger than LSTM's 70MB checkpoint), config, and logs are all accessible from the W&B UI.

![Transformer Artifacts](screenshots/transformer/image4.png)

---

## Project Structure

```
main.py
│
├── Config (config.py)
│   └── All hyperparameters as a dataclass
│
├── create_dataloaders (dataset.py)
│   ├── Vocabulary — builds word2idx from training corpus
│   ├── TextDataset — tokenizes, pads, encodes sequences
│   └── DataLoader — batched, shuffled, pinned memory
│
├── create_model (model.py)
│   ├── LSTMClassifier  — BiLSTM + attention pooling
│   ├── GRUClassifier   — BiGRU + last hidden state
│   └── TransformerClassifier — TransformerEncoder + global avg pooling
│
├── Trainer (train.py)
│   ├── AdamW / Adam / SGD optimizer
│   ├── CosineAnnealingLR / StepLR scheduler
│   ├── Gradient clipping
│   └── Callback system
│
└── Callbacks (callbacks.py)
    ├── MetricsLogger       — batch/epoch loss, accuracy, LR
    ├── ConfusionMatrixLogger — seaborn heatmap + interactive W&B plot
    ├── ROCCurveLogger      — ROC AUC + Precision-Recall curve
    ├── SamplePredictionsLogger — W&B Table with per-sample predictions
    ├── GradientLogger      — mean/max/min gradient norms
    ├── EarlyStopping       — patience-based stopping
    └── LearningRateFinder  — step-level LR tracking
```

---

## Key Components

### Vocabulary & Tokenization

The custom `Vocabulary` class in [dataset.py](dataset.py) builds a word-level vocabulary from training data (up to 30,000 tokens), encodes sequences to fixed length via padding/truncation, and handles unknown tokens with `<UNK>`.

### Callback System

The `WandBCallback` base class in [callbacks.py](callbacks.py) defines hooks: `on_train_start`, `on_epoch_start`, `on_epoch_end`, `on_batch_end`, `on_train_end`. Add new logging behavior by subclassing it — no changes to the training loop required.

### Model Artifacts

The `ModelArtifactManager` in [artifacts.py](artifacts.py) versions and uploads the best checkpoint along with config, vocab, and metrics to W&B Artifacts, enabling reproducibility and model registry.

### Early Stopping

Configured via `Config.early_stopping=True`, `patience=3`, `min_delta=0.001`. Monitors `val_loss` and halts training if no improvement is seen for `patience` consecutive epochs, logging the patience counter to W&B.
