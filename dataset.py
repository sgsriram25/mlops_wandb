"""
dataset.py - Data loading and preprocessing for NLP
"""
import torch
from torch.utils.data import Dataset, DataLoader
from collections import Counter
import re
from typing import Tuple, List, Optional


class Vocabulary:
    """Build and manage vocabulary for text tokenization."""
    
    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    
    def __init__(self, max_size: int = 30000):
        self.max_size = max_size
        self.word2idx = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}
        self.idx2word = {0: self.PAD_TOKEN, 1: self.UNK_TOKEN}
        self.word_freq = Counter()
        
    def build(self, texts: List[str]):
        """Build vocabulary from list of texts."""
        for text in texts:
            tokens = self.tokenize(text)
            self.word_freq.update(tokens)
        
        # Add most common words
        for word, _ in self.word_freq.most_common(self.max_size - 2):
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word
            
        return self
    
    @staticmethod
    def tokenize(text: str) -> List[str]:
        """Simple tokenization: lowercase and split on non-alphanumeric."""
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        return text.split()
    
    def encode(self, text: str, max_length: int) -> List[int]:
        """Convert text to list of token indices."""
        tokens = self.tokenize(text)[:max_length]
        indices = [self.word2idx.get(t, self.word2idx[self.UNK_TOKEN]) for t in tokens]
        
        # Pad or truncate
        if len(indices) < max_length:
            indices += [self.word2idx[self.PAD_TOKEN]] * (max_length - len(indices))
        
        return indices
    
    def __len__(self):
        return len(self.word2idx)


class TextDataset(Dataset):
    """PyTorch Dataset for text classification."""
    
    def __init__(self, texts: List[str], labels: List[int], 
                 vocab: Vocabulary, max_length: int):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_length = max_length
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        # Encode text
        input_ids = self.vocab.encode(text, self.max_length)
        
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(label, dtype=torch.long),
            "text": text  # Keep original for visualization
        }


def load_imdb_data(train_samples: Optional[int] = None, 
                   test_samples: Optional[int] = None) -> Tuple:
    """Load IMDB dataset from HuggingFace."""
    from datasets import load_dataset
    
    print("📥 Loading IMDB dataset...")
    dataset = load_dataset("imdb")
    
    train_data = dataset["train"]
    test_data = dataset["test"]
    
    # Sample if specified
    if train_samples:
        train_data = train_data.shuffle(seed=42).select(range(train_samples))
    if test_samples:
        test_data = test_data.shuffle(seed=42).select(range(test_samples))
    
    return (
        train_data["text"], train_data["label"],
        test_data["text"], test_data["label"]
    )


def create_dataloaders(config) -> Tuple[DataLoader, DataLoader, Vocabulary]:
    """Create train and test dataloaders."""
    
    # Load data
    train_texts, train_labels, test_texts, test_labels = load_imdb_data(
        config.train_samples, config.test_samples
    )
    
    # Build vocabulary
    vocab = Vocabulary(max_size=config.vocab_size)
    vocab.build(train_texts)
    print(f"📚 Vocabulary size: {len(vocab)}")
    
    # Create datasets
    train_dataset = TextDataset(train_texts, train_labels, vocab, config.max_length)
    test_dataset = TextDataset(test_texts, test_labels, vocab, config.max_length)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.batch_size, 
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=config.batch_size, 
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    return train_loader, test_loader, vocab