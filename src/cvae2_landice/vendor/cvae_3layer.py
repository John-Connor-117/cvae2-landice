"""
cvae_3layer.py
==============
Three-layer temperature conditioning for the CVAE land-ice emulator, with a
MASK so the SAME trained weights accept either input:

    (a)  T1 only                  -> works, this is the current behaviour
    (b)  T1 + T2 + T3             -> works, and should be sharper
    (c)  T1 + T2 (no T3)          -> works too

T1 = surface air temperature (GSAT), T2 = intermediate ocean, T3 = deep ocean,
i.e. the three layers of the FaIR v2 / Cummins EBM3 energy-balance model that
FACTS2 writes out (gsat.nc -> T1, ocean_temp.nc layers 1 and 2 -> T2, T3).

Drop-in for BOTH training scripts
---------------------------------
`ThreeLayerCVAE` keeps the method names and signatures of `HybridCVAE`
(train_models_hybrid_v2.py) and `ImprovedPureCVAE` (train_models_pure_v2.py):
set_slr_scaler / prior / encode / decode / forward / loss_function / generate.

  * pure   : ThreeLayerCVAE(region, param_dim=0)
  * hybrid : ThreeLayerCVAE(region, param_dim=1 or 2, param_transform=fn)

Two things change at the call site (see PATCH NOTES at the bottom of this file):

  1. `temperature` is now EITHER (B, 86) -> read as T1 with T2/T3 missing,
     OR (B, 3, 86) plus `mask` (B, 3).
  2. Temperatures are passed in PHYSICAL UNITS (degC). The model standardises
     them internally with stats you fit once per region
     (`compute_feature_stats`) and that travel inside the checkpoint. The old
     external `temp_scaler.transform(...)` step is dropped for the temperature
     path, so that a missing layer can never be confused with a layer whose
     standardised value happens to be 0.

Why this design, in one paragraph
---------------------------------
Each layer gets its own encoder trunk. A layer that is absent contributes a
LEARNED "absent" token instead of a zero vector, and the mask bits are
concatenated into the fusion layer, so the network always knows the difference
between "T2 = 0 degC" and "I was not given T2". During training the deep layers
are randomly hidden (modality dropout), so one set of weights is competent in
every regime instead of collapsing when T2/T3 disappear. On top of that, each
batch is decoded twice from the same latent sample -- once with all layers,
once with T1 only -- and the T1-only branch is pulled towards the full-layer
branch (self-distillation). That is what makes the extra layers improve the
T1-only path rather than just sitting beside it, and it is the answer to
"can we maximise what the training gets out of this": every row with deep
layers trains both regimes, every epoch.

Author note: the deep layers enter as INTER-LAYER GRADIENTS
(T1, T1-T2, T2-T3) rather than raw (T1, T2, T3). Given T1 the two forms carry
exactly the same information (it is a bijection), but the gradients are what
actually drive ocean heat uptake, they are far less collinear with T1, and
"no deep layers" becomes "no gradient information" instead of a large
distribution shift. Switch with deep_features='raw' to compare.

Honest expectation for ISMIP6
-----------------------------
Your Antarctic ISMIP6 file has 165 runs but only 8 distinct temperature paths,
so each path always comes with nearly the same T2/T3. The mask machinery will
run and the T1-only regime will be unaffected, but do not expect a measurable
gain from T2/T3 on ISMIP6 alone -- it is the pipeline test. PROTECT (10 climate
models, many more forcings) is the dataset that can answer whether the deep
layers help.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    'N_LAYERS', 'LAYER_NAMES', 'COND_DIM', 'DEEP_FEATURES', 'KEEP_RAW_T1',
    'MASK_DROPOUT_P', 'MASK_DROP_T3_ONLY',
    'USE_FALLBACK_DISTILLATION', 'DISTILL_WEIGHT', 'USE_INFO_ORDERING', 'ORDER_WEIGHT',
    'prepare_temperature', 'layer_features', 'compute_feature_stats',
    'sample_training_mask', 'TemperatureConditioner', 'ThreeLayerCVAE',
    'estimate_residual_noise', 'build_from_checkpoint', 'checkpoint_payload',
    'smooth_centred', 'rebaseline', 'match_fair_members', 'assign_deep_from_fair',
    't1_only_arrays',
]

# ============================================================
# CONFIGURATION  (every switch has the legacy value in brackets)
# ============================================================
N_LAYERS    = 3
LAYER_NAMES = ('T1_surface', 'T2_intermediate', 'T3_deep')

DEEP_FEATURES = 'gradients'   # ['raw']  how T2/T3 enter: 'gradients' | 'raw'
KEEP_RAW_T1   = True          # also pass the standardised 86-step T1 straight
                              # through to encoder/decoder, as the v2 models did,
                              # so the single-layer path is not a regression
COND_DIM      = 128           # width of the fused temperature embedding

# --- modality dropout: probabilities used for rows that DO have T2/T3 -------
MASK_DROPOUT_P   = 0.45       # chance a full row is degraded at all
MASK_DROP_T3_ONLY = 0.25      # of those, the share degraded to T1+T2 only
                              # (the rest go to T1 only)

# --- making the deep layers teach the T1-only path -------------------------
USE_FALLBACK_DISTILLATION = True   # [False] decode twice, pull T1-only -> full
DISTILL_WEIGHT            = 1.0    # relative to the reconstruction term
USE_INFO_ORDERING         = True   # [False] prior variance must not shrink
ORDER_WEIGHT              = 0.1    # when information is removed
USE_VARIABILITY_PENALTY   = True   # unchanged from v2
PHYSICS_IN_CM             = True   # unchanged from v2
USE_CONDITIONAL_PRIOR     = True   # unchanged from v2, now conditioned on the
                                   # fused embedding instead of T1(2100) alone


# ============================================================
# TEMPERATURE INPUT PLUMBING
# ============================================================
def prepare_temperature(temperature, mask=None, n_layers=N_LAYERS):
    """
    Accept what the call site has and return (T, mask) with
    T    : (B, n_layers, L) float tensor, PHYSICAL units (degC)
    mask : (B, n_layers) float tensor, 1 = given, 0 = missing

    Accepted inputs
      (B, L)              -> T1 only, deep layers missing  [backward compatible]
      (B, n_layers, L)    -> with `mask`; mask=None means "all given"
    Layer 0 (T1) is always forced present: it is the one input FACTS always has.
    """
    if temperature.dim() == 2:
        B, L = temperature.shape
        T = temperature.new_zeros(B, n_layers, L)
        T[:, 0] = temperature
        m = temperature.new_zeros(B, n_layers)
        m[:, 0] = 1.0
        if mask is not None:                      # caller may still force layers on
            m = mask.to(T.dtype).clone()
            m[:, 0] = 1.0
        return T, m
    if temperature.dim() != 3:
        raise ValueError(f'temperature must be (B, L) or (B, {n_layers}, L), got {tuple(temperature.shape)}')
    T = temperature
    if T.shape[1] != n_layers:
        raise ValueError(f'expected {n_layers} layers, got {T.shape[1]}')
    m = T.new_ones(T.shape[0], n_layers) if mask is None else mask.to(T.dtype).clone()
    m[:, 0] = 1.0
    # a missing layer must not leak numbers into the gradient features
    T = T * m.unsqueeze(-1)
    return T, m


def layer_features(T, mask, deep_features=DEEP_FEATURES):
    """
    Per-layer input features in PHYSICAL units, shape (B, n_layers, L).

    'gradients' (default)
        slot 0 : T1                      (surface warming)
        slot 1 : T1 - T2                 (surface-to-intermediate gradient)
        slot 2 : T2 - T3                 (intermediate-to-deep gradient)
                 falls back to T1 - T3 if T2 is missing but T3 is given
        Given T1 this is invertible, so nothing is lost; but the gradients are
        the quantities that drive heat uptake and they are much less collinear
        with T1 than T2/T3 are.
    'raw'
        slot i : T_{i+1}
    """
    if deep_features == 'raw':
        return T
    if deep_features != 'gradients':
        raise ValueError(f"deep_features must be 'gradients' or 'raw', got {deep_features!r}")
    f = torch.zeros_like(T)
    f[:, 0] = T[:, 0]
    if T.shape[1] > 1:
        f[:, 1] = T[:, 0] - T[:, 1]
    if T.shape[1] > 2:
        have_t2 = mask[:, 1:2]
        f[:, 2] = have_t2 * (T[:, 1] - T[:, 2]) + (1.0 - have_t2) * (T[:, 0] - T[:, 2])
    return f * mask.unsqueeze(-1)


def compute_feature_stats(T, mask, deep_features=DEEP_FEATURES):
    """
    Per-layer mean / scale of the input features, fitted ONLY on the rows where
    that layer is present. Call once per region on the training rows, store the
    result in scalers.pkl, and give it to every ensemble member so all members
    and the forecast script see identical standardisation.

    T    : (N, n_layers, L) numpy array or tensor, degC
    mask : (N, n_layers)
    returns {'mean': (n_layers, L), 'scale': (n_layers, L), 'deep_features': str,
             'n_present': (n_layers,)}
    """
    T = torch.as_tensor(np.asarray(T), dtype=torch.float32)
    m = torch.as_tensor(np.asarray(mask), dtype=torch.float32)
    T, m = prepare_temperature(T, m, n_layers=T.shape[1])
    f = layer_features(T, m, deep_features)
    n_layers, L = f.shape[1], f.shape[2]
    mean = torch.zeros(n_layers, L)
    scale = torch.ones(n_layers, L)
    n_present = torch.zeros(n_layers)
    for i in range(n_layers):
        keep = m[:, i] > 0.5
        n_present[i] = float(keep.sum())
        if int(keep.sum()) < 2:
            continue                      # layer never seen: identity, token takes over
        x = f[keep, i]
        mean[i] = x.mean(0)
        s = x.std(0, unbiased=False)
        scale[i] = torch.where(s < 1e-6, torch.ones_like(s), s)
    return {'mean': mean.numpy(), 'scale': scale.numpy(),
            'deep_features': deep_features, 'n_present': n_present.numpy()}


def sample_training_mask(mask_available, p_drop=MASK_DROPOUT_P,
                         p_t3_only=MASK_DROP_T3_ONLY, generator=None):
    """
    MODALITY DROPOUT. Randomly hide the deep layers of rows that have them, so
    one set of weights stays competent when FACTS hands over T1 alone.

    A layer that is genuinely absent in the data stays absent -- this only ever
    removes information, never invents it.

      rows kept full        : 1 - p_drop
      rows degraded to T1+T2: p_drop * p_t3_only
      rows degraded to T1   : p_drop * (1 - p_t3_only)
    """
    m = mask_available.clone()
    B = m.shape[0]
    u = torch.rand(B, device=m.device, generator=generator)
    degrade = u < p_drop
    which = torch.rand(B, device=m.device, generator=generator) < p_t3_only
    drop_t3_only = degrade & which
    drop_both = degrade & ~which
    if m.shape[1] > 2:
        m[drop_t3_only, 2] = 0.0
        m[drop_both, 2] = 0.0
    if m.shape[1] > 1:
        m[drop_both, 1] = 0.0
    m[:, 0] = 1.0
    return m


# ============================================================
# TEMPERATURE CONDITIONER
# ============================================================
class TemperatureConditioner(nn.Module):
    """
    (T, mask) -> one fixed-size conditioning vector, whatever is present.

        per-layer trunk    h_i = MLP_i(standardised feature_i)
        absent layer       h_i = learned absent_token_i        <- not a zero vector
        fusion             c   = MLP([h_0, h_1, h_2, mask bits])

    The learned absent token is the point: it lets the network hold a default
    "what the deep layers usually look like given T1" instead of being told a
    false zero, and the mask bits let every downstream layer condition on WHICH
    regime it is in (so e.g. the prior can widen when T2/T3 are missing).
    """

    def __init__(self, temp_dim=86, n_layers=N_LAYERS, cond_dim=COND_DIM,
                 deep_features=DEEP_FEATURES, keep_raw_t1=KEEP_RAW_T1, dropout=0.1):
        super().__init__()
        self.temp_dim = temp_dim
        self.n_layers = n_layers
        self.cond_dim = cond_dim
        self.deep_features = deep_features
        self.keep_raw_t1 = keep_raw_t1

        self.trunks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(temp_dim, cond_dim), nn.LayerNorm(cond_dim), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(cond_dim, cond_dim), nn.LayerNorm(cond_dim), nn.ReLU())
            for _ in range(n_layers)])
        # one learned token per optionally-missing layer (layer 0 is never missing)
        self.absent_tokens = nn.Parameter(torch.zeros(n_layers, cond_dim))
        self.fuse = nn.Sequential(
            nn.Linear(n_layers * cond_dim + n_layers, cond_dim), nn.LayerNorm(cond_dim),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(cond_dim, cond_dim), nn.LayerNorm(cond_dim), nn.ReLU())

        self.register_buffer('feat_mean', torch.zeros(n_layers, temp_dim))
        self.register_buffer('feat_scale', torch.ones(n_layers, temp_dim))
        self.register_buffer('stats_fitted', torch.zeros(1))

    @property
    def out_dim(self):
        return self.cond_dim + (self.temp_dim if self.keep_raw_t1 else 0)

    def set_feature_stats(self, stats):
        """stats: the dict returned by compute_feature_stats (or a loaded copy)."""
        dev = self.feat_mean.device
        self.feat_mean.copy_(torch.as_tensor(stats['mean'], dtype=torch.float32, device=dev))
        self.feat_scale.copy_(torch.as_tensor(stats['scale'], dtype=torch.float32, device=dev))
        self.stats_fitted.fill_(1.0)
        if stats.get('deep_features') not in (None, self.deep_features):
            raise ValueError(f"stats were fitted with deep_features={stats['deep_features']!r} "
                             f"but this model uses {self.deep_features!r}")

    def forward(self, temperature, mask=None):
        T, m = prepare_temperature(temperature, mask, self.n_layers)
        f = layer_features(T, m, self.deep_features)
        f = (f - self.feat_mean) / self.feat_scale
        f = f * m.unsqueeze(-1)                       # absent slots carry no numbers

        parts = []
        for i in range(self.n_layers):
            h = self.trunks[i](f[:, i])
            g = m[:, i:i + 1]
            parts.append(g * h + (1.0 - g) * self.absent_tokens[i].unsqueeze(0))
        c = self.fuse(torch.cat(parts + [m], dim=-1))
        if self.keep_raw_t1:
            c = torch.cat([c, f[:, 0]], dim=-1)       # direct path for standardised T1
        return c, m


# ============================================================
# THREE-LAYER CVAE  (serves the pure model with param_dim=0)
# ============================================================
class ThreeLayerCVAE(nn.Module):
    """
    Same CVAE as v2 (encoder / latent / decoder, conditional prior, cm-space
    physics penalties, residual AR(1) noise) with the 86-step temperature input
    replaced by the masked three-layer conditioner.

    param_dim / param_transform reproduce the hybrid model's physics-parameter
    channel without importing PhysicsParameterSampler:

        pure   : ThreeLayerCVAE('GLACIERS-3')
        hybrid : ThreeLayerCVAE('GIS', param_dim=1,
                                param_transform=lambda p: _SAMPLER.transform_tensor('GIS', p))
    """

    def __init__(self, region_name, temp_dim=86, slr_dim=86, latent_dim=64, hidden_dim=512,
                 n_layers=N_LAYERS, cond_dim=COND_DIM, deep_features=DEEP_FEATURES,
                 keep_raw_t1=KEEP_RAW_T1, param_dim=0, param_transform=None,
                 conditional_prior=None, physics_in_cm=None, use_variability_penalty=None,
                 dropout=0.1):
        super().__init__()
        self.region_name = region_name
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.param_dim = param_dim
        self.has_explicit_params = param_dim > 0
        self._param_transform = param_transform
        self.conditional_prior = USE_CONDITIONAL_PRIOR if conditional_prior is None else conditional_prior
        self.physics_in_cm = PHYSICS_IN_CM if physics_in_cm is None else physics_in_cm
        self.use_variability_penalty = (USE_VARIABILITY_PENALTY if use_variability_penalty is None
                                        else use_variability_penalty)

        self.cond = TemperatureConditioner(temp_dim, n_layers, cond_dim,
                                           deep_features, keep_raw_t1, dropout)
        C = self.cond.out_dim
        H = hidden_dim
        self.encoder = nn.Sequential(
            nn.Linear(C + slr_dim + param_dim, H), nn.LayerNorm(H), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(H, H), nn.LayerNorm(H), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(H, H // 2), nn.LayerNorm(H // 2), nn.ReLU(), nn.Dropout(dropout))
        self.mu_layer = nn.Linear(H // 2, latent_dim)
        self.logvar_layer = nn.Linear(H // 2, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + C + param_dim, H // 2), nn.LayerNorm(H // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(H // 2, H), nn.LayerNorm(H), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(H, H), nn.LayerNorm(H), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(H, slr_dim))
        if self.conditional_prior:
            P = max(H // 8, 8)
            # now conditioned on the whole fused embedding, not T1(2100) alone:
            # the prior can widen by itself when the deep layers are absent
            self.prior_net = nn.Sequential(nn.Linear(C, P), nn.Tanh(), nn.Linear(P, 2 * latent_dim))
            nn.init.zeros_(self.prior_net[2].weight)
            nn.init.zeros_(self.prior_net[2].bias)

        self.register_buffer('slr_mean', torch.zeros(slr_dim))
        self.register_buffer('slr_scale', torch.ones(slr_dim))
        self.register_buffer('noise_sigma', torch.zeros(slr_dim))     # deep layers given
        self.register_buffer('noise_sigma_t1', torch.zeros(slr_dim))  # T1 only: wider
        self.register_buffer('noise_rho', torch.zeros(1))

    # ---- plumbing identical in spirit to v2 --------------------------------
    def set_slr_scaler(self, slr_scaler):
        dev = self.slr_mean.device
        self.slr_mean.copy_(torch.as_tensor(slr_scaler.mean_, dtype=torch.float32, device=dev))
        self.slr_scale.copy_(torch.as_tensor(slr_scaler.scale_, dtype=torch.float32, device=dev))

    def set_feature_stats(self, stats):
        self.cond.set_feature_stats(stats)

    def _prep_params(self, params):
        if params is None or self.param_dim == 0:
            return None
        return self._param_transform(params) if self._param_transform is not None else params

    def _physical(self, slr_norm):
        return slr_norm * self.slr_scale + self.slr_mean if self.physics_in_cm else slr_norm

    # ---- the three-layer versions of the v2 methods ------------------------
    def condition(self, temperature, mask=None):
        """(B, n_layers, L) or (B, L) -> (c, mask). Cache this if you reuse it."""
        return self.cond(temperature, mask)

    def prior(self, c):
        """p(z | temperature). Takes the fused embedding from condition()."""
        if not self.conditional_prior:
            zeros = torch.zeros(c.shape[0], self.latent_dim, device=c.device)
            return zeros, zeros.clone()
        mu_p, logvar_p = self.prior_net(c).chunk(2, dim=-1)
        return mu_p, logvar_p.clamp(-6.0, 3.0)

    def encode(self, temperature, slr, params=None, mask=None, c=None):
        if c is None:
            c, _ = self.condition(temperature, mask)
        p = self._prep_params(params)
        x = torch.cat([c, slr] + ([p] if p is not None else []), dim=-1)
        h = self.encoder(x)
        return self.mu_layer(h), self.logvar_layer(h)

    def reparameterize(self, mu, logvar):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def decode(self, z, temperature, params=None, mask=None, c=None):
        if c is None:
            c, _ = self.condition(temperature, mask)
        p = self._prep_params(params)
        x = torch.cat([z, c] + ([p] if p is not None else []), dim=-1)
        out = self.decoder(x).clone()
        out[:, 0] = 0.0
        return out

    def forward(self, temperature, slr, params=None, mask=None):
        c, m = self.condition(temperature, mask)
        mu, logvar = self.encode(None, slr, params, c=c)
        z = self.reparameterize(mu, logvar)
        return self.decode(z, None, params, c=c), mu, logvar

    # ---- physics penalties: unchanged from v2 ------------------------------
    def _t1_standardised(self, T):
        """Standardised T1, so the variability penalty keeps the v2 numeric scale."""
        return (T[:, 0] - self.cond.feat_mean[0]) / self.cond.feat_scale[0]

    def _physics_penalty(self, slr_recon, t1_std, row_w=None):
        traj = self._physical(slr_recon)
        diff = traj[:, 1:] - traj[:, :-1]
        if 'GIS' in self.region_name:
            phys = torch.sum(torch.clamp(-diff, min=0)) * 2.0
        elif self.region_name in ['AIS', 'WAIS', 'EAIS', 'Peninsula']:
            phys = torch.sum(torch.clamp(torch.abs(diff) - 0.5, min=0) ** 2) * 0.3
            if self.use_variability_penalty:
                ti = t1_std[:, -1] - t1_std[:, 0]
                sv = torch.std(diff, dim=1)
                phys = phys + torch.mean((sv - torch.abs(ti) * 0.1) ** 2) * 1.0
        else:
            phys = torch.sum(torch.clamp(-diff, min=0)) * 0.5
        sd = traj[:, 2:] - 2 * traj[:, 1:-1] + traj[:, :-2]
        phys = phys + torch.sum(sd ** 2) * 0.1
        phys = phys + torch.sum(slr_recon[:, 0] ** 2) * 100.0      # zero start
        return phys if row_w is None else phys * row_w

    @staticmethod
    def _kl(mu_q, logvar_q, mu_p, logvar_p, per_row=False):
        k = -0.5 * (1 + logvar_q - logvar_p
                    - (logvar_q.exp() + (mu_q - mu_p).pow(2)) / logvar_p.exp())
        return k.sum(-1) if per_row else k.sum()

    # ---- the objective -----------------------------------------------------
    def loss_function(self, temperature, slr_true, params=None, beta=1.0,
                      mask=None, train_mode='dual_branch',
                      deg_weight=1.0, distill_weight=None, order_weight=None):
        """
        Returns (total, recon, kl, phys) -- same 4-tuple as the v2 models, so the
        existing trainer loop needs no change beyond passing `mask`.
        `self.last_terms` holds the extra diagnostics.

        train_mode='dual_branch'  (recommended)
            ONE encoder pass on the richest available view, TWO decoder passes
            sharing that latent: the full view and a randomly degraded view.
            Both are reconstructed against the truth, each with its own prior.
            Consequence: every row trains the T1-only path AND the three-layer
            path at every epoch -- no data is traded away for the extra inputs.
            Extra terms:
              distillation : the degraded output is pulled onto the full output
              ordering     : the degraded prior may not be SHARPER than the full
                             prior (less input must not mean more confidence)

        train_mode='dropout'
            Cheaper: one branch, one randomly-degraded mask per row. Use it if
            the 1.6x step cost of dual_branch matters.
        """
        distill_weight = DISTILL_WEIGHT if distill_weight is None else distill_weight
        order_weight = ORDER_WEIGHT if order_weight is None else order_weight
        T, m_avail = prepare_temperature(temperature, mask, self.n_layers)
        t1_std = self._t1_standardised(T)
        terms = {}

        if train_mode == 'dropout':
            m_use = sample_training_mask(m_avail) if self.training else m_avail
            c, _ = self.cond(T, m_use)
            mu, logvar = self.encode(None, slr_true, params, c=c)
            z = self.reparameterize(mu, logvar)
            recon_traj = self.decode(z, None, params, c=c)
            recon = F.mse_loss(recon_traj, slr_true, reduction='sum')
            mu_p, logvar_p = self.prior(c)
            kl = self._kl(mu, logvar, mu_p, logvar_p)
            phys = self._physics_penalty(recon_traj, t1_std)
            total = recon + beta * kl + phys
            self.last_terms = {'recon_full': float(recon.detach()), 'kl_full': float(kl.detach()),
                               'recon_deg': 0.0, 'distill': 0.0, 'order': 0.0}
            return total, recon, kl, phys

        if train_mode != 'dual_branch':
            raise ValueError(f"train_mode must be 'dual_branch' or 'dropout', got {train_mode!r}")

        # ---- full view: posterior + reconstruction -------------------------
        c_full, _ = self.cond(T, m_avail)
        mu, logvar = self.encode(None, slr_true, params, c=c_full)
        z = self.reparameterize(mu, logvar)
        recon_full_traj = self.decode(z, None, params, c=c_full)
        recon = F.mse_loss(recon_full_traj, slr_true, reduction='sum')
        mu_pf, logvar_pf = self.prior(c_full)
        kl = self._kl(mu, logvar, mu_pf, logvar_pf)
        phys = self._physics_penalty(recon_full_traj, t1_std)
        total = recon + beta * kl + phys
        terms.update(recon_full=float(recon.detach()), kl_full=float(kl.detach()))

        # ---- degraded view: same latent, its own prior ---------------------
        m_deg = sample_training_mask(m_avail) if self.training else m_avail
        lost = (m_avail - m_deg).abs().sum(-1) > 0        # rows that really lost a layer
        n_lost = int(lost.sum())
        terms['n_degraded'] = n_lost
        if n_lost > 0:
            c_deg, _ = self.cond(T[lost], m_deg[lost])
            p_lost = None if params is None else params[lost]
            recon_deg_traj = self.decode(z[lost], None, p_lost, c=c_deg)
            slr_lost = slr_true[lost]
            recon_deg = F.mse_loss(recon_deg_traj, slr_lost, reduction='sum')
            mu_pd, logvar_pd = self.prior(c_deg)
            kl_deg = self._kl(mu[lost], logvar[lost], mu_pd, logvar_pd)
            phys_deg = self._physics_penalty(recon_deg_traj, t1_std[lost])
            total = total + deg_weight * (recon_deg + beta * kl_deg + phys_deg)
            terms.update(recon_deg=float(recon_deg.detach()), kl_deg=float(kl_deg.detach()))

            if USE_FALLBACK_DISTILLATION and distill_weight > 0:
                # the richer view is the teacher; it is detached so the extra
                # layers teach the T1-only path and never the other way round
                dist = F.mse_loss(recon_deg_traj, recon_full_traj[lost].detach(), reduction='sum')
                total = total + distill_weight * dist
                terms['distill'] = float(dist.detach())
            if USE_INFO_ORDERING and order_weight > 0:
                order = torch.clamp(logvar_pf[lost] - logvar_pd, min=0).pow(2).sum()
                total = total + order_weight * order
                terms['order'] = float(order.detach())

        self.last_terms = terms
        return total, recon, kl, phys

    # ---- sampling ----------------------------------------------------------
    def _sample_noise(self, s, noise_mode, uncertainty_multiplier=1.0, deep_present=None):
        """
        As v2 ('residual' AR(1) | 'legacy' white | 'none') with one addition: the
        residual spread is measured SEPARATELY for the two regimes, and rows that
        arrive without deep layers get the wider one. Missing inputs then show up
        as a wider predictive interval, measured rather than hand-set.
        """
        if noise_mode == 'legacy':
            uf = {'WAIS': 1.8, 'Peninsula': 1.5, 'AIS': 1.5, 'EAIS': 1.3, 'GIS': 1.2}.get(self.region_name, 1.0)
            n = torch.randn_like(s) * 0.1 * uf * uncertainty_multiplier
        elif noise_mode == 'residual' and float(self.noise_sigma.abs().sum()) > 0:
            rho = float(self.noise_rho.clamp(0.0, 0.999))
            w = torch.randn_like(s)
            e = torch.zeros_like(s)
            e[:, 1] = w[:, 1]
            for t in range(2, s.shape[1]):
                e[:, t] = rho * e[:, t - 1] + (1.0 - rho ** 2) ** 0.5 * w[:, t]
            sig = self.noise_sigma
            if deep_present is not None and float(self.noise_sigma_t1.abs().sum()) > 0:
                sig = torch.where(deep_present.unsqueeze(-1).to(torch.bool),
                                  self.noise_sigma.expand_as(s),
                                  self.noise_sigma_t1.expand_as(s))
            n = e * sig
        else:
            return None
        n[:, 0] = 0.0
        return n

    @torch.no_grad()
    def generate(self, temperature, params=None, n_samples=100, uncertainty_multiplier=1.0,
                 noise_mode='residual', mask=None, fill_params=None):
        """
        Forecast. `temperature` is (B, 86) for T1 only, or (B, 3, 86) with `mask`
        for whatever FACTS hands over. Nothing else changes: the extra spread you
        get from the T1-only input comes from the prior the model learned for
        that regime, not from a hand-set multiplier.

        fill_params: optional callable(n_rows) -> (n_rows, param_dim) raw physics
        parameters, redrawn at every sample (the hybrid `_fill_params`).
        """
        T, m = prepare_temperature(temperature, mask, self.n_layers)
        c, _ = self.cond(T, m)
        B = T.shape[0]
        mu_p, logvar_p = self.prior(c)
        std_p = torch.exp(0.5 * logvar_p)
        eps = torch.randn(n_samples, B, self.latent_dim, device=T.device) * uncertainty_multiplier
        gen = []
        for i in range(n_samples):
            p = params
            if self.param_dim > 0 and fill_params is not None:
                p = fill_params(B)
            s = self.decode(mu_p + std_p * eps[i], None, p, c=c)
            n = self._sample_noise(s, noise_mode, uncertainty_multiplier,
                                   deep_present=(m[:, 1] > 0.5))
            if n is not None:
                s = (s + n).clone()
            s[:, 0] = 0.0
            gen.append(s)
        return torch.stack(gen, dim=0)


# ============================================================
# RESIDUAL NOISE  (v2's estimate_residual_noise, made regime-aware)
# ============================================================
@torch.no_grad()
def estimate_residual_noise(model, T_val, slr_val, mask_val=None, params=None,
                            n_draws=20, keep=None, fill_params=None, verbose=True):
    """
    What the latent variable does NOT explain on held-out rows: per-year residual
    spread (normalised units) and its lag-1 autocorrelation. Measured TWICE --
    once with every available layer, once with T1 alone -- and written to
    noise_sigma / noise_sigma_t1 / noise_rho, so a forecast driven by T1 alone
    carries the spread that regime actually earns.

    keep: optional boolean mask of rows to use (v2 passes ~val_is_synth, so the
    synthetic rows do not set the noise level of the real ensemble).
    """
    model.eval()
    T, m = prepare_temperature(T_val, mask_val, model.n_layers)
    if keep is not None:
        keep = torch.as_tensor(np.asarray(keep), device=T.device, dtype=torch.bool)
        if int(keep.sum()) >= 5:
            T, m, slr_val = T[keep], m[keep], slr_val[keep]
            if params is not None:
                params = params[keep]

    def _resid(mask_use, rows=None):
        Tx = T if rows is None else T[rows]
        mx = mask_use if rows is None else mask_use[rows]
        sx = slr_val if rows is None else slr_val[rows]
        px = params if (params is None or rows is None) else params[rows]
        if Tx.shape[0] < 2:
            return None
        res = []
        for _ in range(n_draws):
            p = fill_params(Tx.shape[0]) if (model.param_dim > 0 and fill_params is not None) else px
            c, _ = model.cond(Tx, mx)
            mu, logvar = model.encode(None, sx, p, c=c)
            res.append(sx - model.decode(model.reparameterize(mu, logvar), None, p, c=c))
        r = torch.stack(res)
        sigma = r.pow(2).mean(dim=(0, 1)).sqrt()
        sigma[0] = 0.0
        rn = r[..., 1:] / sigma[1:].clamp_min(1e-8)
        rho = float((rn[..., 1:] * rn[..., :-1]).mean().clamp(0.0, 0.999))
        return sigma, rho

    m_t1 = m.clone()
    m_t1[:, 1:] = 0.0
    full = _resid(m)
    if full is None:
        return None, None, None
    sigma_full, rho = full
    model.noise_sigma.copy_(sigma_full)
    model.noise_rho.fill_(rho)
    t1 = _resid(m_t1)
    sigma_t1 = t1[0] if t1 is not None else sigma_full
    model.noise_sigma_t1.copy_(sigma_t1)
    if verbose:
        print(f'      residual sigma(2100): deep-layers={float(sigma_full[-1]):.4f}  '
              f'T1-only={float(sigma_t1[-1]):.4f} (normalised)  rho={rho:.2f}')
    return sigma_full.cpu().numpy(), sigma_t1.cpu().numpy(), rho


# ============================================================
# CHECKPOINTS
# ============================================================
def checkpoint_payload(model, region_name, feature_stats, extra=None):
    """Everything build_from_checkpoint needs. Merge into your torch.save dict."""
    ck = {
        'model_state_dict': model.state_dict(),
        'region_name': region_name,
        'latent_dim': model.latent_dim,
        'hidden_dim': model.hidden_dim,
        'n_layers': model.n_layers,
        'cond_dim': model.cond.cond_dim,
        'deep_features': model.cond.deep_features,
        'keep_raw_t1': model.cond.keep_raw_t1,
        'param_dim': model.param_dim,
        'conditional_prior': model.conditional_prior,
        'physics_in_cm': model.physics_in_cm,
        'feature_stats': {'mean': np.asarray(feature_stats['mean']),
                          'scale': np.asarray(feature_stats['scale']),
                          'deep_features': feature_stats.get('deep_features')},
        'model_type': 'ThreeLayer_CVAE_v3',
    }
    if extra:
        ck.update(extra)
    return ck


def build_from_checkpoint(ck, param_transform=None, device='cpu'):
    """Rebuild a ThreeLayerCVAE from checkpoint_payload output (for forecasting)."""
    model = ThreeLayerCVAE(
        ck['region_name'], latent_dim=ck['latent_dim'], hidden_dim=ck['hidden_dim'],
        n_layers=ck.get('n_layers', N_LAYERS), cond_dim=ck.get('cond_dim', COND_DIM),
        deep_features=ck.get('deep_features', DEEP_FEATURES),
        keep_raw_t1=ck.get('keep_raw_t1', KEEP_RAW_T1),
        param_dim=ck.get('param_dim', 0), param_transform=param_transform,
        conditional_prior=ck.get('conditional_prior', True),
        physics_in_cm=ck.get('physics_in_cm', True)).to(device)
    model.load_state_dict(ck['model_state_dict'])
    model.eval()
    return model


# ============================================================
# DATA PREPARATION:  getting T2 / T3 next to your training T1
# ============================================================
# FACTS2's fair2-climate module writes, per sample:
#     gsat.nc       surface_temperature          -> T1
#     ocean_temp.nc deep_ocean_temperature L1/L2 -> T2, T3
# both centred on 1850-1900 and smoothed over 19 years. Training T2/T3 must get
# the SAME baseline and the SAME smoothing or the model sees two different
# variables under one name. The two helpers below do exactly that, and
# match_fair_members / assign_deep_from_fair implement the nearest-FaIR-member
# route for ensembles (like ISMIP6) whose climate model has no EBM3 fit.

def smooth_centred(x, window=19, axis=-1):
    """Centred running mean, FACTS2's 19-year smoothing. Edges use shorter windows."""
    x = np.asarray(x, dtype=float)
    x = np.moveaxis(x, axis, -1)
    n = x.shape[-1]
    half = window // 2
    out = np.empty_like(x)
    for t in range(n):
        lo, hi = max(0, t - half), min(n, t + half + 1)
        out[..., t] = np.nanmean(x[..., lo:hi], axis=-1)
    return np.moveaxis(out, -1, axis)


def rebaseline(x, years, ref=(1850, 1900), axis=-1):
    """Re-centre on a reference period, FACTS2 uses 1850-1900."""
    x = np.asarray(x, dtype=float)
    years = np.asarray(years)
    sel = (years >= ref[0]) & (years <= ref[1])
    if not sel.any():
        raise ValueError(f'reference period {ref} is outside the supplied years '
                         f'[{years.min()}, {years.max()}] -- re-baseline the FaIR '
                         f'series instead, or pass the full 1850- record')
    x = np.moveaxis(x, axis, -1)
    out = x - np.nanmean(x[..., sel], axis=-1, keepdims=True)
    return np.moveaxis(out, -1, axis)


def match_fair_members(T1_train, fair_T1, k=10, year_slice=None, verbose=True):
    """
    For each training temperature path, the k FaIR members whose T1 is closest
    (RMSE over `year_slice`). Use this when the ensemble's climate model has no
    3-layer parameter fit (every CMIP5 model, so a good part of ISMIP6).

    Why FaIR members and not fitted EBM3 equations: the T2/T3 the emulator sees
    in training are then the SAME variable, from the SAME model, on the SAME
    baseline as the T2/T3 FACTS will hand it at projection time.

    T1_train : (N, L) degC            fair_T1 : (M, L) degC, same years
    returns  : idx (N, k) int, rmse (N, k) float
    """
    A = np.asarray(T1_train, dtype=float)
    B = np.asarray(fair_T1, dtype=float)
    if A.shape[1] != B.shape[1]:
        raise ValueError(f'year axes differ: train {A.shape[1]} vs FaIR {B.shape[1]}')
    sl = slice(None) if year_slice is None else year_slice
    d = np.sqrt(((A[:, None, sl] - B[None, :, sl]) ** 2).mean(-1))     # (N, M)
    k = min(k, d.shape[1])
    idx = np.argsort(d, axis=1)[:, :k]
    rmse = np.take_along_axis(d, idx, axis=1)
    if verbose:
        print(f'  FaIR matching: {A.shape[0]} training paths vs {B.shape[0]} members, k={k}')
        print(f'    nearest-member RMSE  median={np.median(rmse[:, 0]):.3f} degC  '
              f'p95={np.percentile(rmse[:, 0], 95):.3f} degC  max={rmse[:, 0].max():.3f} degC')
        if rmse[:, 0].max() > 0.5:
            print('    WARNING: some paths have no close FaIR member (>0.5 degC). '
                  'Check the baselines match before trusting their T2/T3, or mask them.')
    return idx, rmse


def assign_deep_from_fair(T1_train, fair_T1, fair_T2, fair_T3, k=10, seed=42,
                          year_slice=None, max_rmse=None):
    """
    Build the (N, 3, L) temperature array and (N, 3) mask for a training
    ensemble that only has T1, by borrowing T2/T3 from a randomly chosen member
    of the k nearest FaIR members. Drawing among k rather than taking the single
    nearest is deliberate: it is a free, physically-consistent augmentation of
    the deep-layer input.

    max_rmse: paths whose nearest member is further than this keep mask=0 for
    T2/T3, i.e. they train the T1-only path only. That is the safe treatment for
    CMIP5-forced runs with no good FaIR analogue.
    """
    rng = np.random.default_rng(seed)
    T1 = np.asarray(T1_train, dtype=float)
    N, L = T1.shape
    idx, rmse = match_fair_members(T1, fair_T1, k=k, year_slice=year_slice)
    pick = idx[np.arange(N), rng.integers(0, idx.shape[1], N)]
    T = np.zeros((N, 3, L), dtype=np.float32)
    mask = np.zeros((N, 3), dtype=np.float32)
    T[:, 0] = T1
    mask[:, 0] = 1.0
    T[:, 1] = np.asarray(fair_T2, dtype=float)[pick]
    T[:, 2] = np.asarray(fair_T3, dtype=float)[pick]
    ok = np.ones(N, dtype=bool) if max_rmse is None else (rmse[:, 0] <= max_rmse)
    mask[ok, 1] = 1.0
    mask[ok, 2] = 1.0
    T[~ok, 1:] = 0.0
    print(f'  deep layers assigned to {int(ok.sum())}/{N} rows '
          f'({int((~ok).sum())} rows stay T1-only)')
    return T, mask


def t1_only_arrays(T1):
    """(N, 86) T1 -> (T, mask) with the deep layers marked missing."""
    T1 = np.asarray(T1, dtype=np.float32)
    N, L = T1.shape
    T = np.zeros((N, 3, L), dtype=np.float32)
    T[:, 0] = T1
    mask = np.zeros((N, 3), dtype=np.float32)
    mask[:, 0] = 1.0
    return T, mask


# ============================================================
# SELF-TEST  (python cvae_3layer.py)
# ============================================================
def _self_test(epochs=120, n=600, seed=0):
    """
    Synthetic check that the two regimes really do coexist in one set of weights.
    SLR is built so that the deep layers carry information T1 does not have:
        slr(t) = f(T1) + 0.35 * cumulative(T1 - T2)
    Half the rows get T2/T3, half do not. We then score the SAME model given
    T1 only and given all three layers, on held-out rows.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    L = 86
    years = np.linspace(2015, 2100, L)
    prog = (years - 2015) / 85.0

    t_final = rng.uniform(0.5, 6.0, n)
    T1 = t_final[:, None] * prog[None, :] ** 1.8 + rng.normal(0, 0.05, (n, L))
    lag = rng.uniform(0.25, 0.75, n)[:, None]           # heat-uptake efficiency
    T2 = T1 * (1 - lag * 0.6)
    T3 = T1 * (1 - lag * 0.9)
    grad = T1 - T2
    slr = (0.08 * np.cumsum(np.clip(T1 - 0.5, 0, None), axis=1)
           + 0.35 * np.cumsum(grad, axis=1) * 0.08
           + rng.normal(0, 0.05, (n, L)))
    slr -= slr[:, :1]

    T = np.stack([T1, T2, T3], axis=1).astype(np.float32)
    mask = np.ones((n, 3), dtype=np.float32)
    mask[rng.random(n) < 0.5, 1:] = 0.0                 # half the rows have no deep layers
    T = T * mask[:, :, None]

    ntr = int(0.8 * n)
    stats = compute_feature_stats(T[:ntr], mask[:ntr])
    print(f'  feature stats fitted on {stats["n_present"].tolist()} rows per layer')

    class _S:
        mean_ = slr[:ntr].mean(0)
        scale_ = np.where(slr[:ntr].std(0) < 1e-6, 1.0, slr[:ntr].std(0))
    sn = ((slr - _S.mean_) / _S.scale_).astype(np.float32)

    model = ThreeLayerCVAE('GLACIERS-TEST', latent_dim=16, hidden_dim=128, cond_dim=48)
    model.set_feature_stats(stats)
    model.set_slr_scaler(_S)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)

    Tt = torch.tensor(T[:ntr]); Mt = torch.tensor(mask[:ntr]); St = torch.tensor(sn[:ntr])
    Tv = torch.tensor(T[ntr:]); Mv = torch.tensor(mask[ntr:]); Sv = torch.tensor(sn[ntr:])

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(ntr)
        tot = 0.0
        for i in range(0, ntr, 64):
            b = perm[i:i + 64]
            opt.zero_grad()
            loss, recon, kl, phys = model.loss_function(
                Tt[b], St[b], beta=min(0.5, ep / 60), mask=Mt[b], train_mode='dual_branch')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach())
        if ep % 30 == 0:
            print(f'    epoch {ep:3d}  loss={tot / max(1, ntr // 64):10.1f}  '
                  f'degraded rows/batch={model.last_terms.get("n_degraded")}')

    model.eval()
    estimate_residual_noise(model, Tt, St, Mt, n_draws=10)
    full_rows = Mv[:, 1] > 0.5
    Tf, Mf, Sf = Tv[full_rows], Mv[full_rows], Sv[full_rows]
    m_t1 = Mf.clone(); m_t1[:, 1:] = 0.0

    def score(temps, msk):
        draws = model.generate(temps, n_samples=60, noise_mode='residual', mask=msk).numpy()
        cm = draws * _S.scale_ + _S.mean_
        truth = Sf.numpy() * _S.scale_ + _S.mean_
        med = np.median(cm, axis=0)
        mae = np.abs(med[:, -1] - truth[:, -1]).mean()
        lo, hi = np.percentile(cm[..., -1], [5, 95], axis=0)
        cov = float(((truth[:, -1] >= lo) & (truth[:, -1] <= hi)).mean())
        width = float((hi - lo).mean())
        return mae, cov, width

    mae3, cov3, w3 = score(Tf, Mf)
    mae1, cov1, w1 = score(Tf, m_t1)
    print('\n  held-out rows that HAVE deep layers, scored with the same weights:')
    print(f'    T1 + T2 + T3 : MAE(2100)={mae3:.3f} cm  90% coverage={cov3:.2f}  width={w3:.3f} cm')
    print(f'    T1 only      : MAE(2100)={mae1:.3f} cm  90% coverage={cov1:.2f}  width={w1:.3f} cm')
    print('\n  What to look for: both rows must be usable (that is the point of the mask),')
    print('    the three-layer row should have the smaller MAE and the narrower interval,')
    print('    and neither coverage should collapse. On this synthetic task the deep')
    print('    layers are genuinely informative, so the gap should be visible; on ISMIP6')
    print('    with 8 temperature paths, expect it to be small.')
    assert np.isfinite(mae3) and np.isfinite(mae1)
    return {'mae_3layer': mae3, 'mae_t1': mae1, 'cov_3layer': cov3, 'cov_t1': cov1,
            'width_3layer': w3, 'width_t1': w1}


if __name__ == '__main__':
    print('=' * 70)
    print('cvae_3layer.py self-test: one model, T1-only and T1+T2+T3 inputs')
    print('=' * 70)
    _self_test()


# ============================================================================
# PATCH NOTES — wiring this into the two v2 training scripts
# ============================================================================
#
# The changes are the same for train_models_hybrid_v2.py and
# train_models_pure_v2.py; the pure one simply drops param_dim/param_transform.
# Nothing in the data loading, augmentation, splitting, loss tracking,
# stability diagnostics or predictive validation has to change.
#
# ---- 1. imports ------------------------------------------------------------
#   from cvae_3layer import (ThreeLayerCVAE, compute_feature_stats,
#                            t1_only_arrays, assign_deep_from_fair,
#                            estimate_residual_noise, checkpoint_payload)
#
# ---- 2. main_training(), per region: build (N, 3, 86) + mask ---------------
#   raw_temp  (N, 86)   is already there; N includes the synthetic rows
#
#   T3, mask = t1_only_arrays(raw_temp)          # today: deep layers missing
#
#   # once Connor's FaIR files are in hand, fill the REAL rows only -- the
#   # synthetic high-T / low-T rows have no FaIR counterpart, so they stay
#   # T1-only, which is exactly what the mask is for:
#   # n_real = int((source == 0).sum())
#   # Tr, mr = assign_deep_from_fair(raw_temp[:n_real], fair_T1, fair_T2,
#   #                                fair_T3, k=10, max_rmse=0.3)
#   # T3[:n_real], mask[:n_real] = Tr, mr
#
#   NOTE the temperature is now in degC. Drop `tn = ts.transform(raw_temp)`
#   for the temperature path; keep fitting `ts` only if other code reads it.
#
#   feat_stats = compute_feature_stats(T3[tri], mask[tri])   # TRAIN rows only
#   ... pickle.dump({'temp_scaler': ts, 'slr_scaler': ss,
#                    'feature_stats': feat_stats, ...}, f)   # into scalers.pkl
#
#   tr_T = torch.FloatTensor(T3[tri]).to(device)
#   tr_M = torch.FloatTensor(mask[tri]).to(device)
#   vl_T = torch.FloatTensor(T3[vli]).to(device)
#   vl_M = torch.FloatTensor(mask[vli]).to(device)
#
# ---- 3. DataLoader: carry the mask ----------------------------------------
#   TensorDataset(tr_T, tr_s, tr_M)                  # pure
#   TensorDataset(tr_T, tr_s, tr_M, tr_p)            # hybrid (params last)
#
# ---- 4. train_single_model(): three edited lines --------------------------
#   bt, bs, bm = batch[0], batch[1], batch[2]
#   params = self._sample_batch_params(bt.shape[0], region_name)
#   if params is not None and len(batch) > 3:
#       params = torch.where(torch.isnan(batch[3]), params, batch[3])
#   if np.random.random() < 0.3:                     # perturb PRESENT layers only
#       bt = bt + torch.randn_like(bt) * 0.05 * bm.unsqueeze(-1)
#       bs = bs + torch.randn_like(bs) * 0.05
#   loss, r, k, p = model.loss_function(bt, bs, params, beta=beta,
#                                       mask=bm, train_mode='dual_branch')
#   ...
#   sigma_full, sigma_t1, rho = estimate_residual_noise(
#       model, val_temp, val_slr, val_mask, params=val_params,
#       keep=(~val_is_synth), fill_params=None)
#
# ---- 5. model construction ------------------------------------------------
#   _arch = [(64, 512, 128), (48, 384, 96), (80, 640, 160)]   # + cond_dim
#   latent_dim, hidden_dim, cond_dim = _arch[i % len(_arch)]
#   model = ThreeLayerCVAE(
#       region_name, latent_dim=latent_dim, hidden_dim=hidden_dim, cond_dim=cond_dim,
#       param_dim=PhysicsParameterSampler.param_dim(region_name),          # hybrid
#       param_transform=(lambda q, r=region_name: _SAMPLER.transform_tensor(r, q)),
#   ).to(device)
#   model.set_slr_scaler(slr_scaler)
#   model.set_feature_stats(feat_stats)      # <- must come before training
#
# ---- 6. checkpoint --------------------------------------------------------
#   torch.save(checkpoint_payload(model, region_name, feat_stats, extra={
#       'model_type': 'Hybrid_CVAE_3layer', 'random_seed': RANDOM_SEED,
#       'param_transform': PARAM_TRANSFORM,
#       'pair_physics_params': PAIR_PHYSICS_PARAMS}),
#       os.path.join(rdir, f'model_ensemble_{i}.pkl'))
#
# ---- 7. forecast scripts --------------------------------------------------
#   from cvae_3layer import build_from_checkpoint, t1_only_arrays
#   model = build_from_checkpoint(ck, param_transform=..., device=device)
#   # FACTS gives T1 only:            model.generate(torch.FloatTensor(T1), ...)
#   # FACTS gives all three layers:   model.generate(T3_tensor, mask=mask_tensor, ...)
#   Do NOT run the temperature through scalers['temp_scaler'] any more; pass degC.
#   evaluate_predictive() works unchanged once it passes `mask=` through.
#
# ---- 8. runs worth doing, in this order ----------------------------------
#   a) T1-only everywhere (mask all zero for the deep layers). This must
#      reproduce the current v2 numbers within noise. If it does not, the
#      problem is the new standardisation or cond_dim, not the three layers.
#   b) ISMIP6 with FaIR-matched T2/T3 on the real rows. Compare the T1-only and
#      three-layer scores from the SAME checkpoint -- that comparison is free
#      and it is the honest measure of what the deep layers buy.
#   c) --train-mode dropout vs dual_branch, to see what the second decoder pass
#      is worth (it costs about 1.6x per step).
#   d) deep_features='raw' vs 'gradients'.
#   Only (b) with PROTECT (10 climate models, many forcings) can really answer
#   Rob's question; on ISMIP6's 8 temperature paths expect the gap to be small.
