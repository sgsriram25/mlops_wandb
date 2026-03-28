"""
model.py - Neural network architectures for text classification
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class LSTMClassifier(nn.Module):
    """Bidirectional LSTM for text classification."""
    
    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int,
                 num_layers: int, num_classes: int, dropout: float = 0.3,
                 bidirectional: bool = True, padding_idx: int = 0):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        
        self.attention = nn.Linear(lstm_output_dim, 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(lstm_output_dim, num_classes)
        
    def forward(self, input_ids):
        # input_ids: (batch, seq_len)
        embedded = self.dropout(self.embedding(input_ids))  # (batch, seq_len, embed_dim)
        
        lstm_out, _ = self.lstm(embedded)  # (batch, seq_len, hidden*2)
        
        # Attention mechanism
        attn_weights = F.softmax(self.attention(lstm_out), dim=1)  # (batch, seq_len, 1)
        context = torch.sum(attn_weights * lstm_out, dim=1)  # (batch, hidden*2)
        
        output = self.fc(self.dropout(context))  # (batch, num_classes)
        return output, attn_weights.squeeze(-1)


class GRUClassifier(nn.Module):
    """Bidirectional GRU for text classification."""
    
    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int,
                 num_layers: int, num_classes: int, dropout: float = 0.3,
                 bidirectional: bool = True, padding_idx: int = 0):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        self.gru = nn.GRU(
            embedding_dim, hidden_dim, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        gru_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(gru_output_dim, num_classes)
        
    def forward(self, input_ids):
        embedded = self.dropout(self.embedding(input_ids))
        gru_out, hidden = self.gru(embedded)
        
        # Use last hidden state
        if self.gru.bidirectional:
            hidden = torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)
        else:
            hidden = hidden[-1,:,:]
            
        output = self.fc(self.dropout(hidden))
        return output, None


class TransformerClassifier(nn.Module):
    """Transformer encoder for text classification."""
    
    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int,
                 num_layers: int, num_classes: int, dropout: float = 0.3,
                 num_heads: int = 4, max_length: int = 512, **kwargs):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.pos_encoding = PositionalEncoding(embedding_dim, dropout, max_length)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim, nhead=num_heads,
            dim_feedforward=hidden_dim, dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(embedding_dim, num_classes)
        
    def forward(self, input_ids):
        # Create padding mask
        padding_mask = (input_ids == 0)
        
        embedded = self.embedding(input_ids)
        embedded = self.pos_encoding(embedded)
        
        transformer_out = self.transformer(embedded, src_key_padding_mask=padding_mask)
        
        # Global average pooling (excluding padding)
        mask = (~padding_mask).unsqueeze(-1).float()
        pooled = (transformer_out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        
        output = self.fc(self.dropout(pooled))
        return output, None


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""
    
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 512):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


def create_model(config, vocab_size: int) -> nn.Module:
    """Factory function to create model based on config."""
    
    model_classes = {
        "lstm": LSTMClassifier,
        "gru": GRUClassifier,
        "transformer": TransformerClassifier
    }
    
    model_class = model_classes.get(config.model_type.lower())
    if model_class is None:
        raise ValueError(f"Unknown model type: {config.model_type}")
    
    kwargs = dict(
        vocab_size=vocab_size,
        embedding_dim=config.embedding_dim,
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        num_classes=config.num_classes,
        dropout=config.dropout,
        bidirectional=config.bidirectional,
    )
    if config.model_type.lower() == "transformer":
        kwargs["max_length"] = config.max_length

    model = model_class(**kwargs)
    
    return model.to(config.device)