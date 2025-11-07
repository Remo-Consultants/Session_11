# model/transformer.py

import torch
import torch.nn as nn

class BPETransformer(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim=256,
        num_layers=6,
        num_heads=8,
        ff_dim=512,
        dropout=0.2,
        max_seq_len=256
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(max_seq_len, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=ff_dim, dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.fc_out = nn.Linear(embed_dim, 1)

    def forward(self, input_ids):
        batch_size, seq_len = input_ids.shape
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, seq_len)
        
        # --- MISSING LINE ADDED HERE ---
        x = self.embedding(input_ids) + self.position_embedding(positions) 
        
        x = self.transformer(x)
        out = self.fc_out(x)
        
        return out.squeeze(-1)