"""
callbacks.py - Custom W&B logging callbacks
"""
import wandb
import torch
import numpy as np
from sklearn.metrics import (
    confusion_matrix, classification_report, 
    roc_curve, auc, precision_recall_curve, average_precision_score
)
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any, Optional


class WandBCallback:
    """Base callback class for W&B logging."""
    
    def on_train_start(self, trainer): pass
    def on_train_end(self, trainer): pass
    def on_epoch_start(self, trainer, epoch): pass
    def on_epoch_end(self, trainer, epoch, logs): pass
    def on_batch_end(self, trainer, batch_idx, logs): pass


class MetricsLogger(WandBCallback):
    """Log training and validation metrics."""
    
    def __init__(self, log_freq: int = 10):
        self.log_freq = log_freq
        self.batch_losses = []
        
    def on_batch_end(self, trainer, batch_idx, logs):
        self.batch_losses.append(logs.get("loss", 0))
        
        if (batch_idx + 1) % self.log_freq == 0:
            avg_loss = np.mean(self.batch_losses[-self.log_freq:])
            wandb.log({
                "train/batch_loss": logs.get("loss", 0),
                "train/running_loss": avg_loss,
                "train/learning_rate": logs.get("lr", 0),
                "train/batch": trainer.global_step
            }, step=trainer.global_step)
            
    def on_epoch_end(self, trainer, epoch, logs):
        wandb.log({
            "train/epoch_loss": logs.get("train_loss", 0),
            "train/epoch_accuracy": logs.get("train_accuracy", 0),
            "val/loss": logs.get("val_loss", 0),
            "val/accuracy": logs.get("val_accuracy", 0),
            "epoch": epoch
        }, step=trainer.global_step)


class ConfusionMatrixLogger(WandBCallback):
    """Log confusion matrix at end of each epoch."""
    
    def __init__(self, class_names: List[str]):
        self.class_names = class_names
        
    def on_epoch_end(self, trainer, epoch, logs):
        y_true = logs.get("y_true", [])
        y_pred = logs.get("y_pred", [])
        
        if len(y_true) == 0:
            return
            
        # Create confusion matrix plot
        cm = confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.class_names,
                    yticklabels=self.class_names, ax=ax)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        ax.set_title(f'Confusion Matrix - Epoch {epoch + 1}')
        
        wandb.log({
            "confusion_matrix": wandb.Image(fig),
            "epoch": epoch
        }, step=trainer.global_step)
        plt.close(fig)
        
        # Also log W&B native confusion matrix
        wandb.log({
            "confusion_matrix_interactive": wandb.plot.confusion_matrix(
                probs=None, y_true=y_true, preds=y_pred,
                class_names=self.class_names
            )
        }, step=trainer.global_step)


class ROCCurveLogger(WandBCallback):
    """Log ROC and PR curves."""
    
    def __init__(self, class_names: List[str]):
        self.class_names = class_names
        
    def on_epoch_end(self, trainer, epoch, logs):
        y_true = logs.get("y_true", [])
        y_probs = logs.get("y_probs", [])
        
        if len(y_true) == 0 or len(y_probs) == 0:
            return
            
        y_probs = np.array(y_probs)
        y_true = np.array(y_true)
        
        # Binary classification
        if y_probs.shape[1] == 2:
            probs_positive = y_probs[:, 1]
            
            # ROC Curve
            fpr, tpr, _ = roc_curve(y_true, probs_positive)
            roc_auc = auc(fpr, tpr)
            
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            # ROC
            axes[0].plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC = {roc_auc:.3f})')
            axes[0].plot([0, 1], [0, 1], 'k--', linewidth=1)
            axes[0].set_xlabel('False Positive Rate')
            axes[0].set_ylabel('True Positive Rate')
            axes[0].set_title('ROC Curve')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # PR Curve
            precision, recall, _ = precision_recall_curve(y_true, probs_positive)
            ap = average_precision_score(y_true, probs_positive)
            
            axes[1].plot(recall, precision, 'g-', linewidth=2, label=f'PR (AP = {ap:.3f})')
            axes[1].set_xlabel('Recall')
            axes[1].set_ylabel('Precision')
            axes[1].set_title('Precision-Recall Curve')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            wandb.log({
                "roc_pr_curves": wandb.Image(fig),
                "val/roc_auc": roc_auc,
                "val/average_precision": ap,
                "epoch": epoch
            }, step=trainer.global_step)
            plt.close(fig)


class SamplePredictionsLogger(WandBCallback):
    """Log sample predictions as a table."""
    
    def __init__(self, class_names: List[str], num_samples: int = 20):
        self.class_names = class_names
        self.num_samples = num_samples
        
    def on_epoch_end(self, trainer, epoch, logs):
        samples = logs.get("samples", [])
        
        if len(samples) == 0:
            return
            
        # Create W&B Table
        columns = ["text", "true_label", "pred_label", "correct", "confidence"]
        table = wandb.Table(columns=columns)
        
        for sample in samples[:self.num_samples]:
            text = sample["text"][:200] + "..." if len(sample["text"]) > 200 else sample["text"]
            true_label = self.class_names[sample["true"]]
            pred_label = self.class_names[sample["pred"]]
            correct = sample["true"] == sample["pred"]
            confidence = sample["confidence"]
            
            table.add_data(text, true_label, pred_label, correct, confidence)
            
        wandb.log({f"predictions/epoch_{epoch+1}": table}, step=trainer.global_step)


class GradientLogger(WandBCallback):
    """Log gradient statistics."""
    
    def __init__(self, log_freq: int = 50):
        self.log_freq = log_freq
        
    def on_batch_end(self, trainer, batch_idx, logs):
        if (batch_idx + 1) % self.log_freq != 0:
            return
            
        model = trainer.model
        
        grad_norms = []
        for name, param in model.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.data.norm(2).item()
                grad_norms.append(grad_norm)
                
        if grad_norms:
            wandb.log({
                "gradients/mean_norm": np.mean(grad_norms),
                "gradients/max_norm": np.max(grad_norms),
                "gradients/min_norm": np.min(grad_norms),
            }, step=trainer.global_step)


class EarlyStopping(WandBCallback):
    """Early stopping callback."""
    
    def __init__(self, patience: int = 3, min_delta: float = 0.001, 
                 monitor: str = "val_loss", mode: str = "min"):
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        self.mode = mode
        self.best_value = float('inf') if mode == "min" else float('-inf')
        self.counter = 0
        self.should_stop = False
        
    def on_epoch_end(self, trainer, epoch, logs):
        current = logs.get(self.monitor, 0)
        
        if self.mode == "min":
            improved = current < (self.best_value - self.min_delta)
        else:
            improved = current > (self.best_value + self.min_delta)
            
        if improved:
            self.best_value = current
            self.counter = 0
            wandb.log({"early_stopping/best_value": self.best_value}, step=trainer.global_step)
        else:
            self.counter += 1
            wandb.log({"early_stopping/patience_counter": self.counter}, step=trainer.global_step)
            
        if self.counter >= self.patience:
            self.should_stop = True
            print(f"🛑 Early stopping triggered at epoch {epoch + 1}")


class LearningRateFinder(WandBCallback):
    """Log learning rate for scheduler visualization."""
    
    def on_batch_end(self, trainer, batch_idx, logs):
        lr = logs.get("lr", 0)
        wandb.log({"train/lr_step": lr}, step=trainer.global_step)