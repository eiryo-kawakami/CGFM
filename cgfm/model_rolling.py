#
# CGMDirectTransformer + optional linear "AR shortcut" with a per-horizon gate
#
# The Transformer captures the daily pattern but is weak in the first hour, where a simple
# linear autoregression on the last readings is very hard to beat. With ar_lags > 0:
#
#   pred_h = last + gate_h * delta_h(Transformer) + W_h · [lags - last, last, sin, cos] + b_h
#
#   * delta_h  = Transformer forecast minus the last reading (its residual forecast)
#   * gate_h   = how much to trust the Transformer at horizon h (init 1)
#   * W_h, b_h = linear extrapolation from the recent trend, level and time of day (init 0)
#
# With the initial values the model is numerically identical to the plain Transformer, so
# --init_ckpt exp11 starts exactly at exp11. train_rolling.py (--ar_init ridge) then sets
# gate/W/b by a closed-form per-horizon least-squares fit before gradient training.
#

import torch
import torch.nn as nn

from model import CGMDirectTransformer


class CGMRollingTransformer(CGMDirectTransformer):
    def __init__(self, ar_lags: int = 0, **kw):
        super().__init__(**kw)
        self.ar_lags = ar_lags
        if ar_lags > 0:
            self.ar = nn.Linear(ar_lags + 3, self.future_len)
            nn.init.zeros_(self.ar.weight)
            nn.init.zeros_(self.ar.bias)
            self.ar_gate = nn.Parameter(torch.ones(self.future_len))

    def shortcut_features(self, x):
        g = x[:, -self.ar_lags:, 0]
        last = g[:, -1:]
        return torch.cat([g - last, last, x[:, -1, 1:3]], 1)       # [B, p+3]

    def forward(self, x, future_time_feat, return_parts=False):
        pred = super().forward(x, future_time_feat)
        if self.ar_lags <= 0:
            return pred
        last = x[:, -1, 0].unsqueeze(1)
        delta = pred - last
        feat = self.shortcut_features(x)
        out = last + self.ar_gate * delta + self.ar(feat)
        return (out, delta, feat) if return_parts else out


def build_model(ctx=96, ar_lags=0, dropout=0.1, future_len=96):
    return CGMRollingTransformer(ar_lags=ar_lags, input_dim=3, future_time_dim=2, past_len=ctx,
                                 future_len=future_len, d_model=128, nhead=8, num_encoder_layers=4,
                                 dim_feedforward=256, dropout=dropout)


class _LegacyAR(CGMDirectTransformer):
    """Early version (additive shortcut on lag differences only, no gate); kept to load old checkpoints."""
    def __init__(self, ar_lags, **kw):
        super().__init__(**kw)
        self.ar_lags = ar_lags
        self.ar = nn.Linear(ar_lags, self.future_len)

    def forward(self, x, future_time_feat):
        g = x[:, -self.ar_lags:, 0]
        return super().forward(x, future_time_feat) + self.ar(g - g[:, -1:])


def build_from_state_dict(sd, ctx=96, ar_lags=0):
    if "ar.weight" in sd and "ar_gate" not in sd:
        return _LegacyAR(ar_lags=sd["ar.weight"].shape[1], input_dim=3, future_time_dim=2, past_len=ctx,
                         future_len=96, d_model=128, nhead=8, num_encoder_layers=4, dim_feedforward=256, dropout=0.1)
    return build_model(ctx, ar_lags)
