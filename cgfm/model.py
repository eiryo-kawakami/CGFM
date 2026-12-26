#
# Direct multi-horizon CGM Transformer
# Xuyang ZHAO
# Modified: direct 24h -> 24h point forecasting
#

import math
import torch
import torch.nn as nn



class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)

        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class CGMDirectTransformer(nn.Module):
    """
    Direct 24 h -> 24 h forecasting.

    Input
    -----
    x                : [B, 96, 3]
                       [normalized glucose, sin(time), cos(time)]
    future_time_feat : [B, 96, 2]
                       [sin(future_time), cos(future_time)]

    Output
    ------
    pred             : [B, 96]
                       normalized future glucose values
    """

    def __init__(
        self,
        input_dim: int = 3,
        future_time_dim: int = 2,
        past_len: int = 96,
        future_len: int = 96,
        d_model: int = 128,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.past_len = past_len
        self.future_len = future_len

        self.input_proj = nn.Linear(input_dim, d_model)
        self.future_time_proj = nn.Linear(future_time_dim, d_model)

        self.pos = PositionalEncoding(
            d_model=d_model,
            max_len=max(past_len, future_len) + 16,
            dropout=dropout,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
        )

        self.future_query = nn.Parameter(
            torch.randn(1, future_len, d_model) * 0.02
        )

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )

        # One continuous glucose value for each of the 96 future positions.
        self.head = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = self.pos(h)
        memory = self.encoder(h)
        return memory

    def extract_features(self, x: torch.Tensor, pooling: str = "mean") -> torch.Tensor:
        memory = self.encode(x)
        pooling = pooling.lower()

        if pooling == "mean":
            return memory.mean(dim=1)
        elif pooling == "max":
            return memory.max(dim=1).values
        elif pooling == "last":
            return memory[:, -1, :]
        else:
            raise ValueError(
                f"Unsupported pooling: {pooling}. "
                "Choose from: mean, max, last."
            )

    def forecast(
        self,
        memory: torch.Tensor,
        future_time_feat: torch.Tensor,
        last_glucose: torch.Tensor,
    ) -> torch.Tensor:
        """
        memory           : [B,96,d_model]
        future_time_feat : [B,96,2]
        last_glucose     : [B,1]
        """
        B = memory.size(0)

        base_query = self.future_query.repeat(B, 1, 1)
        future_time_emb = self.future_time_proj(future_time_feat)

        query = base_query + future_time_emb
        query = self.pos(query)

        future_h, _ = self.cross_attn(
            query=query,
            key=memory,
            value=memory,
            need_weights=False,
        )

        # Residual forecast relative to the last observed normalized glucose.
        delta = self.head(future_h).squeeze(-1)   # [B,96]
        pred = last_glucose + delta               # [B,96]
        return pred

    def forward(self, x: torch.Tensor, future_time_feat: torch.Tensor) -> torch.Tensor:
        last_glucose = x[:, -1, 0].unsqueeze(1)   # [B,1]
        memory = self.encode(x)
        return self.forecast(
            memory=memory,
            future_time_feat=future_time_feat,
            last_glucose=last_glucose,
        )



class Downstream_Model(nn.Module):
    def __init__(self, input_dim, num_class=2):
        super().__init__()

        self.fc = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(32, num_class),
        )

    def forward(self, x):
        return self.fc(x)


