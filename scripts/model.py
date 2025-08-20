import torch
import torch.nn as nn

class SelfAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        # *2 for bidirectional
        self.attn = nn.Linear(hidden_dim * 2, 1)

    def forward(self, lstm_outputs):
        # lstm_outputs: (batch, seq_len, hidden_dim*2)
        # (batch, seq_len, 1)
        attn_weights = self.attn(lstm_outputs)
        # softmax over time
        attn_weights = torch.softmax(attn_weights, dim=1)
        # (batch, hidden_dim*2)
        context = torch.sum(attn_weights * lstm_outputs, dim=1)
        return context, attn_weights


class BiLSTMClassifier(nn.Module):
    def __init__(self, embedding_matrix, hidden_dim=128, num_layers=1, dropout=0.3):
        super().__init__()

        vocab_size, embedding_dim = embedding_matrix.shape

        self.embedding = nn.Embedding.from_pretrained(embedding_matrix, freeze=False)

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )

        self.attention = SelfAttention(hidden_dim)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 1)
        )

    def forward(self, x):
        # (batch, seq_len, embedding_dim)
        embedded = self.embedding(x)
        # (batch, seq_len, hidden_dim*2)
        lstm_out, _ = self.lstm(embedded)
        # (batch, hidden_dim*2)
        context, attn_weights = self.attention(lstm_out)
        # (batch, 1)
        logits = self.classifier(context)
        # logits: (batch,), attn: (batch, seq_len)
        return logits.squeeze(1), attn_weights.squeeze(-1)
