"""
artifacts.py - W&B Model Artifacts and Registry
"""
import wandb
import torch
import json
import os
from typing import Dict, Any, Optional


class ModelArtifactManager:
    """Manage model artifacts in W&B."""
    
    def __init__(self, project: str = "nlp-sentiment-analysis"):
        self.project = project
        
    def save_model_artifact(
        self,
        model: torch.nn.Module,
        config: Dict[str, Any],
        vocab,
        metrics: Dict[str, float],
        artifact_name: str = "sentiment-model",
        aliases: list = None
    ):
        """Save model as W&B artifact."""
        
        aliases = aliases or ["latest"]
        
        # Create artifact
        artifact = wandb.Artifact(
            name=artifact_name,
            type="model",
            description=f"Sentiment analysis model - {config.get('model_type', 'unknown')}",
            metadata={
                "framework": "pytorch",
                "task": "text-classification",
                **config,
                **metrics
            }
        )
        
        # Save model
        os.makedirs("artifact_tmp", exist_ok=True)
        
        # Model weights
        model_path = "artifact_tmp/model.pt"
        torch.save({
            'model_state_dict': model.state_dict(),
            'config': config
        }, model_path)
        artifact.add_file(model_path, name="model.pt")
        
        # Vocabulary
        vocab_path = "artifact_tmp/vocab.json"
        with open(vocab_path, 'w') as f:
            json.dump({
                'word2idx': vocab.word2idx,
                'idx2word': {str(k): v for k, v in vocab.idx2word.items()}
            }, f)
        artifact.add_file(vocab_path, name="vocab.json")
        
        # Model architecture summary
        summary_path = "artifact_tmp/model_summary.txt"
        with open(summary_path, 'w') as f:
            f.write(str(model))
        artifact.add_file(summary_path, name="model_summary.txt")
        
        # Config
        config_path = "artifact_tmp/config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        artifact.add_file(config_path, name="config.json")
        
        # Log artifact
        wandb.log_artifact(artifact, aliases=aliases)
        
        # Cleanup
        import shutil
        shutil.rmtree("artifact_tmp")
        
        print(f"✅ Saved artifact: {artifact_name}")
        return artifact
    
    def load_model_artifact(
        self,
        artifact_name: str,
        version: str = "latest",
        model_class = None
    ):
        """Load model from W&B artifact."""
        
        artifact_path = f"{self.project}/{artifact_name}:{version}"
        
        # Download artifact
        artifact = wandb.use_artifact(artifact_path)
        artifact_dir = artifact.download()
        
        # Load config
        with open(os.path.join(artifact_dir, "config.json"), 'r') as f:
            config = json.load(f)
            
        # Load vocabulary
        with open(os.path.join(artifact_dir, "vocab.json"), 'r') as f:
            vocab_data = json.load(f)
            
        # Load model
        checkpoint = torch.load(os.path.join(artifact_dir, "model.pt"))
        
        if model_class is not None:
            model = model_class(**config)
            model.load_state_dict(checkpoint['model_state_dict'])
            
        return {
            'model_state_dict': checkpoint['model_state_dict'],
            'config': config,
            'vocab': vocab_data,
            'artifact': artifact
        }
    
    def link_to_registry(
        self,
        artifact_name: str,
        version: str = "latest",
        registry_name: str = "sentiment-analysis-prod",
        aliases: list = None
    ):
        """Link artifact to model registry."""
        
        aliases = aliases or ["production"]
        
        artifact_path = f"{self.project}/{artifact_name}:{version}"
        artifact = wandb.use_artifact(artifact_path)
        
        # Link to registry
        artifact.link(
            f"model-registry/{registry_name}",
            aliases=aliases
        )
        
        print(f"✅ Linked {artifact_name}:{version} to {registry_name}")
        
    def compare_models(self, artifact_names: list):
        """Compare multiple model artifacts."""
        
        comparison_data = []
        
        for name in artifact_names:
            artifact = wandb.use_artifact(f"{self.project}/{name}:latest")
            
            comparison_data.append({
                'name': name,
                'created_at': artifact.created_at,
                **artifact.metadata
            })
            
        # Create comparison table
        table = wandb.Table(
            columns=list(comparison_data[0].keys()),
            data=[list(d.values()) for d in comparison_data]
        )
        
        wandb.log({"model_comparison": table})
        
        return comparison_data


def log_dataset_artifact(
    train_texts: list,
    train_labels: list,
    test_texts: list,
    test_labels: list,
    artifact_name: str = "imdb-dataset"
):
    """Log dataset as W&B artifact."""
    
    artifact = wandb.Artifact(
        name=artifact_name,
        type="dataset",
        description="IMDB sentiment analysis dataset",
        metadata={
            "train_samples": len(train_texts),
            "test_samples": len(test_texts),
            "classes": ["negative", "positive"]
        }
    )
    
    os.makedirs("dataset_tmp", exist_ok=True)
    
    # Save as JSON
    import json
    
    with open("dataset_tmp/train.json", 'w') as f:
        json.dump({"texts": train_texts, "labels": train_labels}, f)
    artifact.add_file("dataset_tmp/train.json", name="train.json")
    
    with open("dataset_tmp/test.json", 'w') as f:
        json.dump({"texts": test_texts, "labels": test_labels}, f)
    artifact.add_file("dataset_tmp/test.json", name="test.json")
    
    wandb.log_artifact(artifact)
    
    import shutil
    shutil.rmtree("dataset_tmp")
    
    return artifact