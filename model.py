import torch
import torch.nn as nn
from torchcrf import CRF

class BiLSTM_CRF(nn.Module):
    def __init__(self, vocab_size, tagset_size, emb_dim=100, hidden_dim=256, num_layers=1, dropout=0.3):
        '''
        Args:
            vocab_size: Size of vocabulary (number of unique words)
            tagset_size: Number of unique tags (O, B_genre, I_movie, etc.)
            emb_dim: Dimension of word embeddings (default: 100)
            hidden_dim: Hidden dimension of LSTM (total, split between forward/backward)
            num_layers: Number of stacked LSTM layers (default: 1)
            dropout: Dropout rate for regularization (default: 0.3)
        '''
        
        super().__init__()
        
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim

        # Embedding layer with padding
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        
        # Dropout for embeddings
        self.embedding_dropout = nn.Dropout(dropout)

        # BiLSTM with multiple layers
        self.lstm = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden_dim // 2,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0  # LSTM dropout only works with num_layers > 1
        )
        
        # Dropout after LSTM
        self.lstm_dropout = nn.Dropout(dropout)

        # Linear layer to map to tag space
        self.fc = nn.Linear(hidden_dim, tagset_size)
        
        # CRF layer
        self.crf = CRF(tagset_size, batch_first=True)

    def forward(self, x, tags=None, mask=None):
        """
        Args:
            x: (batch_size, seq_len) - input word indices
            tags: (batch_size, seq_len) - target tag indices (optional, for training)
            mask: (batch_size, seq_len) - boolean mask for padding
        
        Returns:
            loss (training mode) or predictions (inference mode)
        """

        # Embedding
        emb = self.embedding(x)  # (batch, seq_len, emb_dim)
        emb = self.embedding_dropout(emb)
        
        # BiLSTM
        lstm_out, _ = self.lstm(emb)  # (batch, seq_len, hidden_dim)
        lstm_out = self.lstm_dropout(lstm_out)
        
        # Project to tag space
        emissions = self.fc(lstm_out)  # (batch, seq_len, tagset_size)

        if tags is not None:
            # Training mode: compute loss
            loss = -self.crf(emissions, tags, mask=mask, reduction='mean')
            return loss
        else:
            # Inference mode: decode best sequence
            pred = self.crf.decode(emissions, mask=mask)
            return pred