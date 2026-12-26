#
# CGM forecaster v2
#
# Builds on CGMRollingTransformer (Transformer encoder + cross-attention decoder + gated linear
# AR shortcut) and adds, each switchable (all new weights start so that the model initially
# behaves like the loaded checkpoint, except (d) which adds new tokens):
#
#  (a) personal profile input            [profile_days N]
#      2 extra input / query channels: mean of the same clock slot over the previous N days and the
#      fraction of those days observed.
#  (b) observation-mask channel          [mask_channel]          (GlucoFM: sensing-aware)
#  (c) generative decoder                [noise_dim D]
#      random z added to the decoder queries -> several plausible trajectories; trained with the
#      energy score in train_v2.py; point forecast = mean over trajectories.
#  (d) long context as hourly patches    [long_days N]           (GlucoFM: patch tokens)
#      the previous N days are summarised into 1-h patches (24 per day: mean, SD, change, min, max,
#      observed fraction, time of day) and appended to the encoder input as extra tokens with a
#      learned day-lag embedding. The 15-min tokens of the last 24 h are kept. 7 days = 168 tokens.
#  (e) state / event decomposition       [state_event]           (GlucoFM: dual stream)
#      a learnable CAUSAL Gaussian filter (uses only past readings, mask-aware) splits the input into
#      a slow state (trend) and a fast event (residual). Each stream has its own embedding network
#      whose output is added to the token embedding (zero-initialised).
#  (f) JEPA-style auxiliary objective    [jepa]                  (GlucoFM: masked latent prediction)
#      hourly blocks of the input are replaced by a mask token; a 1-layer predictor must predict the
#      encoder representation of the hidden blocks produced by an EMA copy of the encoder that sees
#      the full input. Only used during training; aims at better frozen features for classification.
#  (g) per-person level normalisation  [level_norm]            (RevIN-style shift, as in Chronos / TimesFM)
#      the person's level (mean of the 7-day personal profile over the 96 context slots; mean of the
#      context readings if no profile) is subtracted from every glucose-valued input (readings, profile,
#      hourly-patch mean/min/max) and added back to the forecast, so the network only sees deviations
#      from the person's own level and cannot shrink forecasts towards the training-population mean.
#  (h) log-glucose internal space  [log_space]
#      inputs/outputs stay in linear normalised units ((g - m) / s); inside the model every glucose-valued
#      input is mapped to z = (log g - log m) / (s / m) (~ identical to the linear scale near the training
#      mean, compresses hyperglycaemic values: 250 mg/dL -> +3.6 instead of +5.8) and the forecast is
#      mapped back, so evaluation code is unchanged.
#

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_rolling import CGMRollingTransformer
from cgm_series import LONG_FEATS, MEAL_FEATS, EXC_FEATS


def _mlp(i, d, zero_last=True):
    m = nn.Sequential(nn.Linear(i, d), nn.GELU(), nn.Linear(d, d))
    if zero_last:
        nn.init.zeros_(m[2].weight); nn.init.zeros_(m[2].bias)
    return m


class CGMForecasterV2(CGMRollingTransformer):
    def __init__(self, ctx=96, ar_lags=24, profile=True, mask_channel=True, noise_dim=0, noise_dim_local=4,
                 long_days=0, state_event=False, jepa=False, noise_local_knots=0, dec_mix=0, meal_context=False,
                 exc_tokens=False, level_norm=False, log_space=False, lin_mean=0.0, lin_std=1.0,
                 future_len=96, d_model=128, nhead=8, num_layers=4, dim_ff=256, dropout=0.1):
        self.use_profile = profile
        self.use_mask = mask_channel
        # channel order: glucose, sin, cos, [profile, avail], [mask], [meal context (MEAL_FEATS)]
        self.use_meal = bool(meal_context)
        in_dim = 3 + (2 if profile else 0) + (1 if mask_channel else 0)
        fut_dim = 2 + (2 if profile else 0)
        self._n_in, self._n_fut = in_dim, fut_dim        # meal-context channels follow these
        super().__init__(ar_lags=ar_lags, input_dim=in_dim, future_time_dim=fut_dim, past_len=ctx,
                         future_len=future_len, d_model=d_model, nhead=nhead, num_encoder_layers=num_layers,
                         dim_feedforward=dim_ff, dropout=dropout)
        self.ctx, self.d_model = ctx, d_model
        self.level_norm = bool(level_norm)
        self.log_space = bool(log_space)
        if self.log_space and (meal_context or exc_tokens or level_norm):
            raise ValueError("log_space is only implemented without meal_context / exc_tokens / level_norm")
        self.lin_mean, self.lin_std = float(lin_mean), float(lin_std)
        if self.level_norm and (meal_context or exc_tokens):
            raise ValueError("level_norm is not implemented for meal_context / exc_tokens")
        self.mask_index = 3 + (2 if profile else 0) if mask_channel else None
        # (c) generative
        self.noise_dim = noise_dim
        self.noise_dim_local = noise_dim_local if noise_dim > 0 else 0
        if noise_dim > 0:
            self.noise_proj = nn.Linear(noise_dim, d_model)
            nn.init.zeros_(self.noise_proj.weight); nn.init.zeros_(self.noise_proj.bias)
            self.noise_local_proj = nn.Linear(self.noise_dim_local, d_model) if self.noise_dim_local else None
            if self.noise_local_proj is not None:
                nn.init.zeros_(self.noise_local_proj.weight); nn.init.zeros_(self.noise_local_proj.bias)
        # temporally correlated local noise: drawn at K knots (e.g. 25 = hourly) and linearly interpolated
        # to the 96 forecast steps (0 = independent noise at every step, as before)
        self.noise_local_knots = int(noise_local_knots)
        # optional depthwise temporal convolution over the decoder outputs (zero-initialised residual)
        self.dec_mix = int(dec_mix)
        if self.dec_mix > 0:
            self.dec_conv = nn.Conv1d(d_model, d_model, self.dec_mix, padding=self.dec_mix // 2, groups=d_model)
            nn.init.zeros_(self.dec_conv.weight); nn.init.zeros_(self.dec_conv.bias)
        # meal-timing context: separate zero-initialised projections (no effect at init; own learning rate)
        if self.use_meal:
            self.meal_in = nn.Linear(MEAL_FEATS, d_model); self.meal_fut = nn.Linear(MEAL_FEATS, d_model)
            for m_ in (self.meal_in, self.meal_fut):
                nn.init.zeros_(m_.weight); nn.init.zeros_(m_.bias)
        # personal excursion memory: each past meal-like rise is a token; the decoder queries attend to
        # them through a separate attention whose output projection starts at zero (no effect at init)
        self.exc_tokens = bool(exc_tokens)
        if self.exc_tokens:
            self.exc_proj = _mlp(EXC_FEATS, d_model, zero_last=False)
            self.exc_null = nn.Parameter(torch.zeros(1, 1, d_model))          # always-present empty token
            self.exc_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
            self.exc_out = nn.Linear(d_model, d_model)
            nn.init.zeros_(self.exc_out.weight); nn.init.zeros_(self.exc_out.bias)
        # (d) long context
        self.long_days = long_days
        if long_days > 0:
            self.long_proj = _mlp(LONG_FEATS, d_model, zero_last=False)
            self.lag_emb = nn.Embedding(long_days, d_model)
            self.long_type = nn.Parameter(torch.zeros(d_model))
        # (e) state / event
        self.state_event = state_event
        if state_event:
            self.se_taps = 12                                             # 3 h of 15-min readings
            self.log_sigma = nn.Parameter(torch.tensor(math.log(2.0)))   # 2 steps = 30 min (GlucoFM: 30 min)
            self.state_mlp = _mlp(2, d_model)                             # [state, state change]
            self.event_mlp = _mlp(3, d_model)                             # [event, |event|, reading change]
        # (f) JEPA
        self.jepa = jepa
        if jepa:
            self.mask_token = nn.Parameter(torch.zeros(d_model))
            layer = nn.TransformerEncoderLayer(d_model, nhead, dim_ff, dropout, batch_first=True, norm_first=True)
            self.jepa_pred = nn.TransformerEncoder(layer, 1)
            self.jepa_out = nn.Linear(d_model, d_model)

    @property
    def generative(self):
        return self.noise_dim > 0

    # ------------------------------------------------------------------ (e) causal filter
    def state_event_split(self, x):
        g = x[:, :, 0]
        m = x[:, :, self.mask_index] if self.mask_index is not None else torch.ones_like(g)
        sigma = self.log_sigma.exp().clamp(0.67, 4.0)                    # 10-60 min on the 15-min grid
        k = torch.arange(self.se_taps, device=x.device, dtype=g.dtype)
        w = torch.exp(-0.5 * (k / sigma) ** 2)                           # weight of reading i-k
        gp = F.pad(g * m, (self.se_taps - 1, 0)); mp = F.pad(m, (self.se_taps - 1, 0))
        Gu = gp.unfold(1, self.se_taps, 1).flip(-1); Mu = mp.unfold(1, self.se_taps, 1).flip(-1)   # [B,T,K], k=0 newest
        state = (Gu * w).sum(-1) / ((Mu * w).sum(-1) + 1e-6)
        event = (g - state) * m
        return state, event

    # ------------------------------------------------------------------ (g) level normalisation
    def person_level(self, x):
        """[B] level in normalised units: profile mean over available context slots, else context mean."""
        g = x[:, :, 0]
        if self.mask_index is not None:
            m = x[:, :, self.mask_index]
            ctx_mean = (g * m).sum(1) / m.sum(1).clamp_min(1)
        else:
            ctx_mean = g.mean(1)
        if not self.use_profile:
            return ctx_mean
        a = (x[:, :, 4] > 0).float()
        prof_mean = (x[:, :, 3] * a).sum(1) / a.sum(1).clamp_min(1)
        return torch.where(a.sum(1) >= x.size(1) // 2, prof_mean, ctx_mean)

    # ---------------------------------------------------------------- (h) log space
    def _to_log(self, v):
        m, s = self.lin_mean, self.lin_std
        g = (v * s + m).clamp(20.0, 600.0)
        return (torch.log(g) - math.log(m)) / (s / m)

    def _from_log(self, z):
        m, s = self.lin_mean, self.lin_std
        lg = (z * (s / m) + math.log(m)).clamp(math.log(20.0), math.log(600.0))
        return (torch.exp(lg) - m) / s

    def log_inputs(self, x, future_feat=None, long=None):
        x = x.clone(); x[:, :, 0] = self._to_log(x[:, :, 0])
        if self.use_profile:
            x[:, :, 3] = torch.where(x[:, :, 4] > 0, self._to_log(x[:, :, 3]), x[:, :, 3])
            if future_feat is not None:
                future_feat = future_feat.clone()
                future_feat[:, :, 2] = torch.where(future_feat[:, :, 3] > 0, self._to_log(future_feat[:, :, 2]),
                                                   future_feat[:, :, 2])
        if long is not None and long[0] is not None:
            lf = long[0].clone()
            ok = lf[:, :, 5] > 0
            gm = (lf[:, :, 0] * self.lin_std + self.lin_mean).clamp(20.0, 600.0)
            fac = self.lin_mean / gm                                   # d log g = dg / g
            for c in (1, 2):                                            # sd, last-first
                lf[:, :, c] = torch.where(ok, lf[:, :, c] * fac, lf[:, :, c])
            for c in (0, 3, 4):                                         # mean, min, max
                lf[:, :, c] = torch.where(ok, self._to_log(lf[:, :, c]), lf[:, :, c])
            long = (lf,) + tuple(long[1:])
        return x, future_feat, long

    def shift_inputs(self, x, future_feat=None, long=None, lvl=None):
        """Subtract the person's level from all glucose-valued inputs (no-op unless level_norm)."""
        if self.log_space:
            x, future_feat, long = self.log_inputs(x, future_feat, long)
            return x, future_feat, long, None
        if not self.level_norm:
            return x, future_feat, long, None
        lvl = self.person_level(x) if lvl is None else lvl
        l3 = lvl[:, None]
        x = x.clone(); x[:, :, 0] = x[:, :, 0] - l3
        if self.use_profile:
            x[:, :, 3] = torch.where(x[:, :, 4] > 0, x[:, :, 3] - l3, x[:, :, 3])
            if future_feat is not None:
                future_feat = future_feat.clone()
                future_feat[:, :, 2] = torch.where(future_feat[:, :, 3] > 0, future_feat[:, :, 2] - l3,
                                                   future_feat[:, :, 2])
        if long is not None and long[0] is not None:
            lf = long[0].clone()
            ok = (lf[:, :, 5] > 0).unsqueeze(-1)
            for c in (0, 3, 4):                                       # mean, min, max of each hourly patch
                lf[:, :, c] = torch.where(ok[..., 0], lf[:, :, c] - l3, lf[:, :, c])
            long = (lf,) + tuple(long[1:])
        return x, future_feat, long, lvl

    # ------------------------------------------------------------------ embedding / encoder
    def embed(self, x, long=None):
        """Public entry (feature extraction, JEPA): applies the level shift when level_norm."""
        if self.level_norm or self.log_space:
            x, _, long, _ = self.shift_inputs(x, None, long)
        return self._embed(x, long)

    def _embed(self, x, long=None):
        if self.use_meal:
            h = self.input_proj(x[..., :self._n_in]) + self.meal_in(x[..., self._n_in:])
        else:
            h = self.input_proj(x)
        if self.state_event:
            state, event = self.state_event_split(x)
            ds = torch.diff(state, dim=1, prepend=state[:, :1])
            dg = torch.diff(x[:, :, 0], dim=1, prepend=x[:, :1, 0])
            h = h + self.state_mlp(torch.stack([state, ds], -1)) + self.event_mlp(torch.stack([event, event.abs(), dg], -1))
        h = self.pos(h)
        hl = pad = None
        if self.long_days > 0 and long is not None and long[0] is not None:
            lf, lag = long[0], long[1]
            hl = self.long_proj(lf) + self.lag_emb(lag) + self.long_type
            hl = self.pos.dropout(hl)
            pad = lf[:, :, 5] <= 0                                        # no reading in the patch
        return h, hl, pad

    def encode_tokens(self, h, hl=None, pad=None):
        if hl is None:
            return self.encoder(h), None
        seq = torch.cat([h, hl], 1)
        kpm = torch.cat([torch.zeros(h.shape[:2], dtype=torch.bool, device=h.device), pad], 1)
        return self.encoder(seq, src_key_padding_mask=kpm), kpm

    def encode(self, x, long=None):
        mem, _ = self.encode_tokens(*self.embed(x, long))
        return mem

    def features(self, x, long=None):
        """Frozen representation for downstream classification: mean of the 15-min token outputs."""
        mem, _ = self.encode_tokens(*self.embed(x, long))
        return mem[:, :x.size(1)].mean(1)

    def exc_embed(self, ctx, repeat=1):
        """ctx = (lf, lag, exc, exc_pad) -> (tokens [B, 1+EXC_MAX, d], padding mask) or None."""
        if not self.exc_tokens or ctx is None or len(ctx) < 4 or ctx[2] is None:
            return None
        ex, pad = ctx[2], ctx[3]
        E = self.exc_proj(ex)
        E = torch.cat([self.exc_null.expand(E.size(0), 1, -1), E], 1)
        m = torch.cat([torch.zeros(pad.size(0), 1, dtype=torch.bool, device=pad.device), pad], 1)
        if repeat > 1:
            E, m = E.repeat_interleave(repeat, 0), m.repeat_interleave(repeat, 0)
        return E, m

    # ------------------------------------------------------------------ decoder
    def _decode(self, memory, kpm, future_feat, z=None, z_local=None, exc=None):
        B = memory.size(0)
        if self.use_meal:
            q = (self.future_query.repeat(B, 1, 1) + self.future_time_proj(future_feat[..., :self._n_fut])
                 + self.meal_fut(future_feat[..., self._n_fut:]))
        else:
            q = self.future_query.repeat(B, 1, 1) + self.future_time_proj(future_feat)
        if z is not None:
            q = q + self.noise_proj(z).unsqueeze(1)
        if z_local is not None and self.noise_local_proj is not None:
            q = q + self.noise_local_proj(z_local)
        q = self.pos(q)
        h, _ = self.cross_attn(query=q, key=memory, value=memory, key_padding_mask=kpm, need_weights=False)
        if exc is not None:
            a, _ = self.exc_attn(h, exc[0], exc[0], key_padding_mask=exc[1], need_weights=False)
            h = h + self.exc_out(a)
        if self.dec_mix > 0:
            h = h + self.dec_conv(h.transpose(1, 2))[..., :h.size(1)].transpose(1, 2)
        return self.head(h).squeeze(-1)

    def _combine(self, x, delta):
        last = x[:, -1, 0].unsqueeze(1)
        if self.ar_lags <= 0:
            return last + delta
        return last + self.ar_gate * delta + self.ar(self.shortcut_features(x))

    def forward(self, x, future_feat, return_parts=False, z=None, long=None):
        """Deterministic forecast (z = 0 for generative models unless given)."""
        x, future_feat, long, lvl = self.shift_inputs(x, future_feat, long)
        mem, kpm = self.encode_tokens(*self._embed(x, long))
        if self.generative and z is None:
            z = torch.zeros(x.size(0), self.noise_dim, device=x.device)
        delta = self._decode(mem, kpm, future_feat, z=z, exc=self.exc_embed(long))
        out = self._combine(x, delta)
        if lvl is not None:
            out = out + lvl[:, None]
        if self.log_space:
            out = self._from_log(out)
        if return_parts:
            return out, delta, (self.shortcut_features(x) if self.ar_lags > 0 else None)
        return out

    def local_noise(self, n, device):
        if self.noise_local_knots > 1:
            zk = torch.randn(n, self.noise_dim_local, self.noise_local_knots, device=device)
            z = F.interpolate(zk, size=self.future_len, mode="linear", align_corners=True)
            return z.transpose(1, 2)
        return torch.randn(n, self.future_len, self.noise_dim_local, device=device)

    def sample(self, x, future_feat, n_samples=8, long=None):
        """[B, n_samples, 96] trajectories (normalised units). The encoder runs once."""
        B, M = x.size(0), n_samples
        x, future_feat, long, lvl = self.shift_inputs(x, future_feat, long)
        mem, kpm = self.encode_tokens(*self._embed(x, long))
        mem = mem.repeat_interleave(M, 0)
        kpm = kpm.repeat_interleave(M, 0) if kpm is not None else None
        ff = future_feat.repeat_interleave(M, 0)
        z = torch.randn(B * M, self.noise_dim, device=x.device)
        zl = self.local_noise(B * M, x.device) if self.noise_dim_local else None
        delta = self._decode(mem, kpm, ff, z=z, z_local=zl, exc=self.exc_embed(long, repeat=M))
        out = self._combine(x.repeat_interleave(M, 0), delta).view(B, M, -1)
        if self.log_space:
            out = self._from_log(out)
        return out + lvl[:, None, None] if lvl is not None else out

    # ------------------------------------------------------------------ (f) JEPA auxiliary loss
    def jepa_loss(self, x, long, target, ratio=(0.5, 0.6), patch=4):
        """Mask hourly blocks of the 15-min tokens; predict the EMA encoder's representation of them."""
        B, T = x.size(0), x.size(1)
        n_blk = T // patch
        r = torch.empty(B, 1, device=x.device).uniform_(*ratio)
        blk = torch.rand(B, n_blk, device=x.device).argsort(1).argsort(1).float() < (r * n_blk)   # [B,n_blk]
        msk = blk.repeat_interleave(patch, 1)                                                      # [B,T]
        h, hl, pad = self.embed(x, long)
        h = torch.where(msk.unsqueeze(-1), self.mask_token + self.pos.pe[:, :T], h)
        mem, kpm = self.encode_tokens(h, hl, pad)
        pred = self.jepa_out(self.jepa_pred(mem, src_key_padding_mask=kpm))[:, :T]
        with torch.no_grad():
            tm, _ = target.encode_tokens(*target.embed(x, long))
            tgt = F.layer_norm(tm[:, :T], (tm.size(-1),))
        l = F.smooth_l1_loss(pred, tgt, reduction="none").mean(-1)
        return (l * msk).sum() / msk.sum().clamp(min=1)


def make_ema_target(model):
    t = copy.deepcopy(model)
    for p in t.parameters():
        p.requires_grad_(False)
    return t.eval()


@torch.no_grad()
def ema_update(target, model, m):
    for pt, p in zip(target.parameters(), model.parameters()):
        pt.mul_(m).add_(p.detach(), alpha=1 - m)


def build_v2(cfg):
    return CGMForecasterV2(ctx=int(cfg.get("ctx", 96)), ar_lags=int(cfg.get("ar_lags", 24)),
                           profile=int(cfg.get("profile_days", 0)) > 0,
                           mask_channel=bool(cfg.get("mask_channel", False)),
                           noise_dim=int(cfg.get("noise_dim", 0)),
                           noise_dim_local=int(cfg.get("noise_dim_local", 4)),
                           long_days=int(cfg.get("long_days", 0)),
                           state_event=bool(cfg.get("state_event", False)),
                           jepa=bool(cfg.get("jepa", False)),
                           noise_local_knots=int(cfg.get("noise_local_knots", 0) or 0),
                           dec_mix=int(cfg.get("dec_mix", 0) or 0),
                           meal_context=bool(cfg.get("meal_context", False)),
                           exc_tokens=bool(cfg.get("exc_tokens", False)),
                           level_norm=bool(cfg.get("level_norm", False)),
                           log_space=bool(cfg.get("log_space", False)),
                           lin_mean=float(cfg.get("_mean", 0.0)), lin_std=float(cfg.get("_std", 1.0)))


def load_compatible(model, state_dict):
    """Load weights from an older checkpoint (exp11, A1 or v2). Input/query projections of a smaller
    width are copied into the first columns and the extra columns are left at zero. Positional
    tables are recomputed. Parameters that do not exist in the old checkpoint keep their init."""
    own = model.state_dict()
    loaded, skipped = [], []
    for k, v in state_dict.items():
        if k.endswith("pos.pe") or k not in own:
            skipped.append(k); continue
        if own[k].shape == v.shape:
            own[k] = v.clone(); loaded.append(k)
        elif k in ("input_proj.weight", "future_time_proj.weight") and own[k].shape[0] == v.shape[0] \
                and own[k].shape[1] > v.shape[1]:
            w = torch.zeros_like(own[k]); w[:, :v.shape[1]] = v
            own[k] = w; loaded.append(k + " (zero-extended)")
        else:
            skipped.append(k + f" (shape {tuple(v.shape)} vs {tuple(own[k].shape)})")
    model.load_state_dict(own)
    return loaded, skipped
