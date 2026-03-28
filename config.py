"""
config.py - Centralized configuration management
"""
from dataclasses import dataclass, field, asdict
from typing import List, Optional
import torch


@dataclass
class Config:
    """All hyperparameters and settings in one place."""
    
    # Project settings
    project_name: str = "nlp-sentiment-analysis"
    run_name: Optional[str] = None
    seed: int = 42
    
    # Data settings
    dataset_name: str = "imdb"  # HuggingFace dataset
    max_length: int = 256
    train_samples: Optional[int] = 5000  # None for full dataset
    test_samples: Optional[int] = 1000
    
    # Model settings
    model_type: str = "lstm"  # Options: "lstm", "gru", "transformer"
    vocab_size: int = 30000
    embedding_dim: int = 128
    hidden_dim: int = 256
    num_layers: int = 2
    dropout: float = 0.3
    bidirectional: bool = True
    num_classes: int = 2
    
    # Training settings
    epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    optimizer: str = "adamw"  # Options: "adam", "adamw", "sgd"
    scheduler: str = "cosine"  # Options: "cosine", "step", "none"
    warmup_steps: int = 100
    gradient_clip: float = 1.0
    
    # Early stopping
    early_stopping: bool = True
    patience: int = 3
    min_delta: float = 0.001
    
    # Logging settings
    log_freq: int = 10  # Log every N batches
    save_checkpoints: bool = True
    checkpoint_freq: int = 1  # Save every N epochs
    
    # Device
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    
    def to_dict(self):
        return asdict(self)


def set_seed(seed: int):
    """Set all seeds for reproducibility."""
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False