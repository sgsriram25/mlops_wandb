"""
visualizations.py - Custom visualizations for W&B
"""
import wandb
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Optional


def plot_attention_weights(text: str, attention: np.ndarray, 
                          vocab, max_words: int = 50):
    """Visualize attention weights over words."""
    
    tokens = vocab.tokenize(text)[:max_words]
    attn = attention[:len(tokens)]
    
    fig, ax = plt.subplots(figsize=(12, 3))
    
    # Create heatmap
    attn_2d = attn.reshape(1, -1)
    sns.heatmap(attn_2d, annot=False, cmap='YlOrRd', 
                xticklabels=tokens, yticklabels=['Attention'], ax=ax)
    
    ax.set_xticklabels(tokens, rotation=45, ha='right', fontsize=8)
    ax.set_title('Attention Weights')
    
    plt.tight_layout()
    return fig


def plot_embedding_projections(model, vocab, num_words: int = 500):
    """Project embeddings to 2D using t-SNE."""
    from sklearn.manifold import TSNE
    
    # Get embeddings
    embeddings = model.embedding.weight.data.cpu().numpy()
    
    # Select most frequent words
    words = [vocab.idx2word[i] for i in range(2, min(num_words + 2, len(vocab)))]
    word_embeddings = embeddings[2:num_words + 2]
    
    # t-SNE projection
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    projections = tsne.fit_transform(word_embeddings)
    
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.scatter(projections[:, 0], projections[:, 1], alpha=0.5, s=10)
    
    # Annotate some words
    for i in range(0, len(words), len(words) // 50):
        ax.annotate(words[i], (projections[i, 0], projections[i, 1]), fontsize=8)
    
    ax.set_title('Word Embedding Projections (t-SNE)')
    plt.tight_layout()
    return fig


def plot_training_curves(history: dict):
    """Plot comprehensive training curves."""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Loss curves
    axes[0, 0].plot(history['train_loss'], label='Train', linewidth=2)
    axes[0, 0].plot(history['val_loss'], label='Validation', linewidth=2)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Loss Curves')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy curves
    axes[0, 1].plot(history['train_accuracy'], label='Train', linewidth=2)
    axes[0, 1].plot(history['val_accuracy'], label='Validation', linewidth=2)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_title('Accuracy Curves')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Learning rate
    if 'lr' in history:
        axes[1, 0].plot(history['lr'], linewidth=2, color='green')
        axes[1, 0].set_xlabel('Step')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].set_title('Learning Rate Schedule')
        axes[1, 0].grid(True, alpha=0.3)
    
    # Gap analysis
    train_acc = np.array(history['train_accuracy'])
    val_acc = np.array(history['val_accuracy'])
    gap = train_acc - val_acc
    
    axes[1, 1].bar(range(len(gap)), gap, alpha=0.7, color='orange')
    axes[1, 1].axhline(y=0.1, color='red', linestyle='--', label='Overfit threshold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Train - Val Accuracy')
    axes[1, 1].set_title('Overfitting Analysis')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def log_model_architecture(model, input_shape: tuple):
    """Log model architecture to W&B."""
    from torchinfo import summary
    
    # Get model summary
    model_stats = summary(
        model, 
        input_size=input_shape,
        col_names=["input_size", "output_size", "num_params", "trainable"],
        row_settings=["var_names"],
        verbose=0
    )
    
    # Log as text
    wandb.run.summary["model/architecture"] = str(model_stats)
    wandb.run.summary["model/total_params"] = model_stats.total_params
    wandb.run.summary["model/trainable_params"] = model_stats.trainable_params