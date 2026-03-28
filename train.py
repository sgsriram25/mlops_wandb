"""
train.py - Main training loop with W&B integration
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, OneCycleLR
import wandb
import numpy as np
from tqdm import tqdm
from typing import List, Dict, Any, Optional, Tuple

from config import Config
from callbacks import WandBCallback


class Trainer:
    """Training orchestrator with callback support."""
    
    def __init__(self, model: nn.Module, config: Config, 
                 train_loader, val_loader, callbacks: List[WandBCallback] = None):
        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.callbacks = callbacks or []
        
        self.device = config.device
        self.global_step = 0
        self.best_val_loss = float('inf')
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Optimizer
        self.optimizer = self._create_optimizer()
        
        # Scheduler
        self.scheduler = self._create_scheduler()
        
    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer based on config."""
        optimizers = {
            "adam": optim.Adam,
            "adamw": optim.AdamW,
            "sgd": optim.SGD
        }
        
        opt_class = optimizers.get(self.config.optimizer.lower(), optim.AdamW)
        
        params = {
            "lr": self.config.learning_rate,
            "weight_decay": self.config.weight_decay
        }
        
        if self.config.optimizer.lower() == "sgd":
            params["momentum"] = 0.9
            params["nesterov"] = True
            
        return opt_class(self.model.parameters(), **params)
    
    def _create_scheduler(self):
        """Create learning rate scheduler."""
        total_steps = len(self.train_loader) * self.config.epochs
        
        if self.config.scheduler == "cosine":
            return CosineAnnealingLR(self.optimizer, T_max=total_steps)
        elif self.config.scheduler == "step":
            return StepLR(self.optimizer, step_size=30, gamma=0.1)
        elif self.config.scheduler == "onecycle":
            return OneCycleLR(
                self.optimizer,
                max_lr=self.config.learning_rate * 10,
                total_steps=total_steps,
                pct_start=0.1
            )
        else:
            return None
            
    def _call_callbacks(self, method: str, *args, **kwargs):
        """Call a method on all callbacks."""
        for callback in self.callbacks:
            getattr(callback, method, lambda *a, **k: None)(self, *args, **kwargs)
            
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch + 1}/{self.config.epochs}")
        
        for batch_idx, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(self.device)
            labels = batch["labels"].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs, _ = self.model(input_ids)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    self.config.gradient_clip
                )
            
            self.optimizer.step()
            
            if self.scheduler:
                self.scheduler.step()
            
            # Metrics
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Get current LR
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%',
                'lr': f'{current_lr:.2e}'
            })
            
            # Callbacks
            self._call_callbacks('on_batch_end', batch_idx, {
                'loss': loss.item(),
                'lr': current_lr
            })
            
            self.global_step += 1
            
        return {
            'train_loss': total_loss / len(self.train_loader),
            'train_accuracy': correct / total
        }
    
    @torch.no_grad()
    def validate(self) -> Dict[str, Any]:
        """Validate the model."""
        self.model.eval()
        
        total_loss = 0
        all_preds = []
        all_labels = []
        all_probs = []
        samples = []
        
        for batch in tqdm(self.val_loader, desc="Validating"):
            input_ids = batch["input_ids"].to(self.device)
            labels = batch["labels"].to(self.device)
            texts = batch["text"]
            
            outputs, attention = self.model(input_ids)
            loss = self.criterion(outputs, labels)
            
            total_loss += loss.item()
            
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
            # Collect samples for logging
            for i in range(min(5, len(texts))):
                samples.append({
                    'text': texts[i],
                    'true': labels[i].item(),
                    'pred': predicted[i].item(),
                    'confidence': probs[i].max().item()
                })
        
        accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
        
        return {
            'val_loss': total_loss / len(self.val_loader),
            'val_accuracy': accuracy,
            'y_true': all_labels,
            'y_pred': all_preds,
            'y_probs': all_probs,
            'samples': samples
        }
    
    def train(self) -> nn.Module:
        """Full training loop."""
        print(f"🚀 Starting training on {self.device}")
        print(f"📊 Train batches: {len(self.train_loader)}, Val batches: {len(self.val_loader)}")
        
        self._call_callbacks('on_train_start')
        
        for epoch in range(self.config.epochs):
            self._call_callbacks('on_epoch_start', epoch)
            
            # Train
            train_metrics = self.train_epoch(epoch)
            
            # Validate
            val_metrics = self.validate()
            
            # Combine metrics
            logs = {**train_metrics, **val_metrics}
            
            # Print epoch summary
            print(f"\n📈 Epoch {epoch + 1}/{self.config.epochs}")
            print(f"   Train Loss: {logs['train_loss']:.4f}, Train Acc: {logs['train_accuracy']:.4f}")
            print(f"   Val Loss: {logs['val_loss']:.4f}, Val Acc: {logs['val_accuracy']:.4f}")
            
            # Callbacks
            self._call_callbacks('on_epoch_end', epoch, logs)
            
            # Check early stopping
            for callback in self.callbacks:
                if hasattr(callback, 'should_stop') and callback.should_stop:
                    print("🛑 Training stopped early!")
                    self._call_callbacks('on_train_end')
                    return self.model
            
            # Save best model
            if logs['val_loss'] < self.best_val_loss:
                self.best_val_loss = logs['val_loss']
                self._save_checkpoint(epoch, is_best=True)
                
        self._call_callbacks('on_train_end')
        return self.model
    
    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint."""
        if not self.config.save_checkpoints:
            return
            
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config.to_dict(),
            'best_val_loss': self.best_val_loss
        }
        
        filename = f"checkpoint_epoch_{epoch+1}.pt"
        if is_best:
            filename = "best_model.pt"
            
        torch.save(checkpoint, filename)
        
        # Log to W&B
        if is_best:
            wandb.save(filename)