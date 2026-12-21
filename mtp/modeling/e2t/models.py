"""The E2T model, its EEG-only student and its EEG+IMU teacher.

E2T (EEG-to-Trajectory Transformer, Kwon et al., 2026) runs learnable band-pass filters
over every EEG channel, mixes the filtered channels with a convolution, resamples time to
the velocity grid and models the time course with a Transformer. A small head maps each
time step to the velocities.

The module and attribute names match our original script, so its checkpoints load
into these classes, and the layers are built in the same order, so the same seed gives
the same initial weights.
"""

import math

import torch
from torch import nn
import torch.nn.functional as F

from mtp.config import EEG_FS, IMU_DIM


class SincConv1d(nn.Module):
    """Learnable band-pass filters applied to every EEG channel.

    Each filter is a windowed sinc band-pass described only by its lower cut-off and
    its bandwidth, in Hz. The filters start log-spaced between 0.5 and 45 Hz.

    Parameters
    ----------
    out_filters : int
        Number of filters.
    kernel_size : int
        Filter length in samples; an even length is made odd.
    sample_rate : float
        EEG sampling rate in Hz.
    min_low_hz, min_band_hz : float
        Smallest lower cut-off and smallest bandwidth, in Hz.
    """

    def __init__(
        self, out_filters=8, kernel_size=251, sample_rate=EEG_FS, min_low_hz=0.5, min_band_hz=1.0
    ):
        super().__init__()
        if kernel_size % 2 == 0:
            kernel_size += 1
        self.out_filters = out_filters
        self.kernel_size = kernel_size
        self.sample_rate = float(sample_rate)
        self.min_low_hz = float(min_low_hz)
        self.min_band_hz = float(min_band_hz)

        high_limit = min(45.0, self.sample_rate / 2.0 - 1.0)
        edges = torch.logspace(
            math.log10(max(self.min_low_hz, 0.5)), math.log10(high_limit), steps=out_filters + 1
        )
        self.low_hz_ = nn.Parameter(edges[:-1] - self.min_low_hz)
        self.band_hz_ = nn.Parameter(edges[1:] - edges[:-1] - self.min_band_hz)

        n = torch.arange(-(kernel_size // 2), kernel_size // 2 + 1).float()
        self.register_buffer("n_", n)
        self.register_buffer("window_", torch.hamming_window(kernel_size, periodic=False))

    def forward(self, x):
        """Filter x of shape (batch, channels, time).

        Returns
        -------
        Tensor, shape (batch, channels * out_filters, time)
            The filters of channel 0 first, then those of channel 1, and so on.
        """
        low = self.min_low_hz + torch.abs(self.low_hz_)
        high = torch.clamp(
            low + self.min_band_hz + torch.abs(self.band_hz_), max=self.sample_rate / 2.0 - 1e-3
        )
        low = torch.minimum(low, high - self.min_band_hz)

        n = self.n_.to(dtype=x.dtype, device=x.device)
        window = self.window_.to(dtype=x.dtype, device=x.device)
        low = low.to(dtype=x.dtype).unsqueeze(1)
        high = high.to(dtype=x.dtype).unsqueeze(1)

        # Ideal band-pass impulse response: 2 f2 sinc(2 f2 t) - 2 f1 sinc(2 f1 t).
        t = n.unsqueeze(0) / self.sample_rate
        band_pass = 2.0 * high / self.sample_rate * torch.sinc(
            2.0 * high * t
        ) - 2.0 * low / self.sample_rate * torch.sinc(2.0 * low * t)
        band_pass = band_pass * window.unsqueeze(0)
        band_pass = band_pass / (band_pass.abs().sum(dim=1, keepdim=True) + 1e-8)

        n_channels = x.shape[1]
        weight = band_pass.unsqueeze(0).repeat(n_channels, 1, 1)
        weight = weight.reshape(n_channels * self.out_filters, 1, self.kernel_size)
        return F.conv1d(x, weight, padding=self.kernel_size // 2, groups=n_channels)


class SinusoidalPositionalEncoding(nn.Module):
    """Add the fixed sine and cosine position code of the original Transformer.

    Parameters
    ----------
    d_model : int
        Number of features.
    max_len : int
        Longest sequence the code covers.
    """

    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        """Add the code to x of shape (batch, time, d_model)."""
        return x + self.pe[:, : x.size(1)].to(dtype=x.dtype, device=x.device)


def architecture(cfg):
    """Return the architecture settings of a run as arguments of the E2T models.

    Parameters
    ----------
    cfg : E2TConfig

    Returns
    -------
    dict
        ``model_dim``, ``num_heads``, ``num_layers``, ``ff_dim``, ``dropout``,
        ``sinc_filters`` and ``sinc_kernel``.
    """
    return {
        "model_dim": cfg.model_dim,
        "num_heads": cfg.heads,
        "num_layers": cfg.layers,
        "ff_dim": cfg.ff_dim,
        "dropout": cfg.dropout,
        "sinc_filters": cfg.sinc_filters,
        "sinc_kernel": cfg.sinc_kernel,
    }


class E2TStudent(nn.Module):
    """E2T model that predicts velocities from EEG alone.

    It is the model of every EEG-only condition (MI-only, ME-to-MI and both KD
    students). `feature_projector` is only used by the proposed KD loss, to compare the
    student's features with the teacher's; it starts as the identity.

    Parameters
    ----------
    n_channels : int
        Number of EEG channels.
    out_dim : int
        Number of velocity outputs.
    target_len : int
        Number of velocity samples per input window.
    model_dim : int
        Number of features inside the model.
    num_heads, num_layers, ff_dim : int
        Attention heads, Transformer layers and feed-forward size.
    dropout : float
        Dropout rate.
    sinc_filters, sinc_kernel : int
        Number and length of the band-pass filters.
    """

    def __init__(
        self,
        n_channels,
        out_dim,
        target_len=150,
        model_dim=64,
        num_heads=4,
        num_layers=2,
        ff_dim=128,
        dropout=0.20,
        sinc_filters=8,
        sinc_kernel=251,
    ):
        super().__init__()
        self.target_len = target_len
        self.sinc = SincConv1d(out_filters=sinc_filters, kernel_size=sinc_kernel)
        self.conv = nn.Sequential(
            nn.Conv1d(
                n_channels * sinc_filters, model_dim, kernel_size=31, padding=15, bias=False
            ),
            nn.BatchNorm1d(model_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.pos = SinusoidalPositionalEncoding(model_dim, max_len=max(2048, target_len + 16))
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.regressor = nn.Sequential(
            nn.Linear(model_dim, model_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim, out_dim),
        )
        self.feature_projector = nn.Linear(model_dim, model_dim)
        nn.init.eye_(self.feature_projector.weight)
        nn.init.zeros_(self.feature_projector.bias)

    @classmethod
    def from_config(cls, cfg, n_channels, out_dim, target_len):
        """Create the model with fresh random weights and the architecture of `cfg`.

        Every E2T model class has this method and takes from `cfg` the settings that it
        needs, so the code that creates a model only has to choose the class.
        """
        return cls(n_channels, out_dim, target_len, **architecture(cfg))

    def encode_eeg_shared(self, eeg):
        """Return the EEG features before the Transformer, shape (batch, target_len, model_dim).

        These are the features the proposed KD loss compares with the teacher's.
        """
        if eeg.ndim != 3:
            raise ValueError(f"EEG must be (batch, channels, time), got {tuple(eeg.shape)}")
        z = self.conv(self.sinc(eeg))
        z = F.interpolate(z, size=self.target_len, mode="linear", align_corners=False)
        return z.transpose(1, 2).contiguous()

    def contextualize(self, shared):
        """Run the Transformer over features of shape (batch, target_len, model_dim)."""
        return self.transformer(self.pos(shared))

    def forward(self, eeg, return_features=False):
        """Predict velocities from EEG.

        Parameters
        ----------
        eeg : Tensor, shape (batch, channels, time)
        return_features : bool
            Also return the features before ("shared") and after ("contextual") the
            Transformer.

        Returns
        -------
        pred : Tensor, shape (batch, target_len, out_dim)
        features : dict of Tensor
            Only if `return_features` is True.
        """
        shared = self.encode_eeg_shared(eeg)
        contextual = self.contextualize(shared)
        pred = self.regressor(contextual)
        if return_features:
            return pred, {"shared": shared, "contextual": contextual}
        return pred


class E2TIMUEncoder(nn.Module):
    """Encode the IMU signals on the velocity time grid.

    Parameters
    ----------
    model_dim : int
        Number of output features.
    dropout : float
        Dropout rate.
    """

    def __init__(self, model_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(IMU_DIM, model_dim, 5, padding=2),
            nn.BatchNorm1d(model_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Conv1d(model_dim, model_dim, 5, padding=2),
            nn.BatchNorm1d(model_dim),
            nn.ELU(),
        )

    def forward(self, imu):
        """Encode imu of shape (batch, time, 6) into features of shape (batch, time, model_dim)."""
        if imu.ndim != 3 or imu.shape[-1] != IMU_DIM:
            raise ValueError(f"IMU must be (batch, time, {IMU_DIM}), got {tuple(imu.shape)}")
        return self.net(imu.transpose(1, 2)).transpose(1, 2).contiguous()


class E2TTeacher(nn.Module):
    """E2T teacher that sees the IMU as well as the EEG (ME trials only).

    The EEG features of an `E2TStudent` (``eeg_model``) are fused with the IMU features
    before the Transformer. The teacher can also predict from its EEG features alone
    (`compute_aux`); training that prediction too keeps the EEG part useful without the
    IMU.

    Parameters
    ----------
    See `E2TStudent`.
    """

    def __init__(
        self,
        n_channels,
        out_dim,
        target_len,
        model_dim=64,
        num_heads=4,
        num_layers=2,
        ff_dim=128,
        dropout=0.2,
        sinc_filters=8,
        sinc_kernel=251,
    ):
        super().__init__()
        self.eeg_model = E2TStudent(
            n_channels=n_channels,
            out_dim=out_dim,
            target_len=target_len,
            model_dim=model_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            ff_dim=ff_dim,
            dropout=dropout,
            sinc_filters=sinc_filters,
            sinc_kernel=sinc_kernel,
        )
        self.imu_encoder = E2TIMUEncoder(model_dim, dropout)
        self.fusion = nn.Sequential(
            nn.Linear(model_dim * 2, model_dim),
            nn.LayerNorm(model_dim),
            nn.ELU(),
            nn.Dropout(dropout),
        )

    @classmethod
    def from_config(cls, cfg, n_channels, out_dim, target_len):
        """Create the model with fresh random weights; see `E2TStudent.from_config`."""
        return cls(n_channels, out_dim, target_len, **architecture(cfg))

    def forward(self, eeg, imu, return_features=False, compute_aux=False):
        """Predict velocities from EEG and IMU.

        Parameters
        ----------
        eeg : Tensor, shape (batch, channels, time)
        imu : Tensor, shape (batch, target_len, 6)
        return_features : bool
            Also return the features and the EEG-only prediction.
        compute_aux : bool
            Compute the EEG-only prediction; otherwise it is None.

        Returns
        -------
        pred : Tensor, shape (batch, target_len, out_dim)
        features : dict of Tensor
            "shared": EEG features before fusion; "imu": IMU features before fusion;
            "contextual": fused features after the Transformer. Only if
            `return_features` is True.
        aux_pred : Tensor or None
            EEG-only prediction. Only if `return_features` is True.
        """
        shared = self.eeg_model.encode_eeg_shared(eeg)
        imu_features = self.imu_encoder(imu)
        if shared.shape[:2] != imu_features.shape[:2]:
            raise ValueError(
                f"EEG and IMU time grids differ: {shared.shape}, {imu_features.shape}"
            )
        fused = self.fusion(torch.cat([shared, imu_features], dim=-1))
        contextual = self.eeg_model.contextualize(fused)
        pred = self.eeg_model.regressor(contextual)
        aux_pred = None
        if compute_aux:
            aux_pred = self.eeg_model.regressor(self.eeg_model.contextualize(shared))
        if return_features:
            features = {"shared": shared, "imu": imu_features, "contextual": contextual}
            return pred, features, aux_pred
        return pred
