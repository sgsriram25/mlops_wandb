"""
sweep.py - W&B Hyperparameter Sweep Configuration
"""
import wandb
from config import Config, set_seed
from dataset import create_dataloaders
from model import create_model
from train import Trainer
from callbacks import (
    MetricsLogger, ConfusionMatrixLogger, ROCCurveLogger,
    SamplePredictionsLogger, EarlyStopping, GradientLogger
)


# Sweep configuration
SWEEP_CONFIG = {
    "name": "nlp-sentiment-sweep",
    "method": "bayes",  # Options: "grid", "random", "bayes"
    "metric": {
        "name": "val/accuracy",
        "goal": "maximize"
    },
    "parameters": {
        # Model architecture
        "model_type": {
            "values": ["lstm", "gru", "transformer"]
        },
        "embedding_dim": {
            "values": [64, 128, 256]
        },
        "hidden_dim": {
            "values": [128, 256, 512]
        },
        "num_layers": {
            "values": [1, 2, 3]
        },
        "dropout": {
            "distribution": "uniform",
            "min": 0.1,
            "max": 0.5
        },
        "bidirectional": {
            "values": [True, False]
        },
        
        # Training
        "learning_rate": {
            "distribution": "log_uniform_values",
            "min": 1e-5,
            "max": 1e-2
        },
        "batch_size": {
            "values": [16, 32, 64]
        },
        "optimizer": {
            "values": ["adam", "adamw"]
        },
        "weight_decay": {
            "distribution": "log_uniform_values",
            "min": 1e-6,
            "max": 1e-3
        },
        "scheduler": {
            "values": ["cosine", "step", "none"]
        }
    },
    "early_terminate": {
        "type": "hyperband",
        "min_iter": 3,
        "eta": 2
    }
}


def run_sweep_agent():
    """Function called by each sweep agent."""
    
    # Initialize run
    run = wandb.init()
    
    # Create config from sweep parameters
    config = Config(
        model_type=wandb.config.model_type,
        embedding_dim=wandb.config.embedding_dim,
        hidden_dim=wandb.config.hidden_dim,
        num_layers=wandb.config.num_layers,
        dropout=wandb.config.dropout,
        bidirectional=wandb.config.bidirectional,
        learning_rate=wandb.config.learning_rate,
        batch_size=wandb.config.batch_size,
        optimizer=wandb.config.optimizer,
        weight_decay=wandb.config.weight_decay,
        scheduler=wandb.config.scheduler,
        epochs=10,
        early_stopping=True,
        patience=3
    )
    
    set_seed(config.seed)
    
    # Load data
    train_loader, val_loader, vocab = create_dataloaders(config)
    
    # Create model
    model = create_model(config, len(vocab))
    
    # Setup callbacks
    class_names = ["Negative", "Positive"]
    callbacks = [
        MetricsLogger(log_freq=20),
        ConfusionMatrixLogger(class_names),
        EarlyStopping(patience=3, monitor="val_loss")
    ]
    
    # Train
    trainer = Trainer(model, config, train_loader, val_loader, callbacks)
    trainer.train()
    
    run.finish()


def create_sweep():
    """Create a new sweep and return sweep ID."""
    sweep_id = wandb.sweep(
        SWEEP_CONFIG, 
        project="nlp-sentiment-analysis"
    )
    return sweep_id


def run_sweep(sweep_id: str = None, count: int = 20):
    """Run sweep agents."""
    if sweep_id is None:
        sweep_id = create_sweep()
        print(f"Created sweep with ID: {sweep_id}")
    
    wandb.agent(sweep_id, function=run_sweep_agent, count=count)


if __name__ == "__main__":
    # Create and run sweep
    sweep_id = create_sweep()
    print(f"🔍 Starting sweep: {sweep_id}")
    print(f"View at: https://wandb.ai/<your-username>/nlp-sentiment-analysis/sweeps/{sweep_id}")
    run_sweep(sweep_id, count=30)