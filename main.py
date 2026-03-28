"""
main.py - Entry point for the experiment
"""
import wandb
import argparse

from config import Config, set_seed
from dataset import create_dataloaders
from model import create_model
from train import Trainer
from callbacks import (
    MetricsLogger, ConfusionMatrixLogger, ROCCurveLogger,
    SamplePredictionsLogger, EarlyStopping, GradientLogger,
    LearningRateFinder
)
from artifacts import ModelArtifactManager


def main(args):
    """Main training function."""
    
    # Create configuration
    config = Config(
        project_name=args.project,
        run_name=args.run_name,
        model_type=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        train_samples=args.train_samples,
        test_samples=args.test_samples
    )
    
    # Set seed for reproducibility
    set_seed(config.seed)
    
    # Initialize W&B
    run = wandb.init(
        project=config.project_name,
        name=config.run_name,
        config=config.to_dict(),
        tags=[config.model_type, "sentiment", "nlp"],
        notes=f"Training {config.model_type} on IMDB dataset"
    )
    
    print(f"🔗 W&B Run: {run.url}")
    
    # Load data
    print("\n📦 Loading dataset...")
    train_loader, val_loader, vocab = create_dataloaders(config)
    
    # Log dataset info
    wandb.config.update({
        "vocab_size_actual": len(vocab),
        "train_batches": len(train_loader),
        "val_batches": len(val_loader)
    })
    
    # Create model
    print("\n🏗️ Building model...")
    model = create_model(config, len(vocab))
    
    # Log model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    wandb.config.update({
        "total_params": total_params,
        "trainable_params": trainable_params
    })
    
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    
    # Watch model (log gradients and parameters)
    wandb.watch(model, log="all", log_freq=100)
    
    # Setup callbacks
    class_names = ["Negative", "Positive"]
    
    callbacks = [
        MetricsLogger(log_freq=config.log_freq),
        ConfusionMatrixLogger(class_names),
        ROCCurveLogger(class_names),
        SamplePredictionsLogger(class_names, num_samples=30),
        GradientLogger(log_freq=50),
        LearningRateFinder()
    ]
    
    if config.early_stopping:
        callbacks.append(
            EarlyStopping(
                patience=config.patience,
                min_delta=config.min_delta,
                monitor="val_loss"
            )
        )
    
    # Create trainer and train
    trainer = Trainer(model, config, train_loader, val_loader, callbacks)
    
    print("\n🚀 Starting training...")
    trained_model = trainer.train()
    
    # Save model artifact
    print("\n💾 Saving model artifact...")
    artifact_manager = ModelArtifactManager(config.project_name)
    
    final_metrics = {
        "final_val_loss": trainer.best_val_loss,
        "total_params": total_params
    }
    
    artifact_manager.save_model_artifact(
        model=trained_model,
        config=config.to_dict(),
        vocab=vocab,
        metrics=final_metrics,
        artifact_name=f"sentiment-{config.model_type}",
        aliases=["latest", f"v{run.id[:8]}"]
    )
    
    # Log final summary
    wandb.run.summary["best_val_loss"] = trainer.best_val_loss
    wandb.run.summary["model_type"] = config.model_type
    wandb.run.summary["training_completed"] = True
    
    print("\n✅ Training complete!")
    print(f"🔗 View results at: {run.url}")
    
    wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train NLP model with W&B tracking")
    
    parser.add_argument("--project", type=str, default="nlp-sentiment-analysis")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--model", type=str, default="lstm", 
                        choices=["lstm", "gru", "transformer"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=52)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train-samples", type=int, default=5000)
    parser.add_argument("--test-samples", type=int, default=1000)
    
    args = parser.parse_args()
    main(args)