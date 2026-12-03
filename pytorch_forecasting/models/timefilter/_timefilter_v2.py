"""
TimeFilter model for PyTorch Forecasting.
-------------------------------------------
"""

#################################################
# NOTE: This is an experimental implementation  #
# of TimeFilter for PyTorch Forecasting v2.     #
# It is an unstable API and subject to change.  #
#################################################

import math
from typing import Any

import torch
import torch.nn as nn
from torch.optim import Optimizer

from pytorch_forecasting.layers._blocks import TimeFilterBlock
from pytorch_forecasting.metrics import QuantileLoss
from pytorch_forecasting.models.base._tslib_base_model_v2 import TslibBaseModel


class PositionalEmbedding(nn.Module):
    """
    Sinusoidal positional embedding for patch tokens.

    Parameters
    ----------
    d_model : int
        Embedding dimension (must be even).
    max_len : int, default=5000
        Maximum number of positions to precompute.
    """

    pe: torch.Tensor

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        pe.requires_grad = False
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (
            torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)
        ).exp()
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return positional embeddings for the sequence length of ``x``.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, seq_len, d_model).

        Returns
        -------
        torch.Tensor
            Positional embeddings of shape (1, seq_len, d_model).
        """
        return self.pe[:, : x.size(1)]


class PatchEmbed(nn.Module):
    """
    Patch embedding of flattened (variable, time) sequences.

    Parameters
    ----------
    dim : int
        Embedding dimension of the patch tokens.
    patch_len : int
        Length of each patch along the flattened sequence.
    stride : int or None, default=None
        Step between patches; defaults to ``patch_len`` (non-overlapping).
    pos : bool, default=True
        Whether to add sinusoidal positional embeddings.
    """

    def __init__(
        self, dim: int, patch_len: int, stride: int | None = None, pos: bool = True
    ):
        super().__init__()
        self.patch_len = patch_len
        self.stride = patch_len if stride is None else stride
        self.patch_proj = nn.Linear(self.patch_len, dim)
        self.pos = pos
        if self.pos:
            pos_emb_theta = 10000
            self.pe = PositionalEmbedding(dim, pos_emb_theta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Embed patches of the flattened input sequence.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, n_vars * seq_len), i.e. the
            per-sample variables and time steps flattened into one sequence.

        Returns
        -------
        torch.Tensor
            Patch tokens of shape (batch_size, num_patches, dim).
        """
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        # x: [B, L, P]
        x = self.patch_proj(x)  # [B, L, D]
        if self.pos:
            x = x + self.pe(x)
        return x


class TimeFilter(TslibBaseModel):
    """
    TimeFilter: Patch-Specific Spatial-Temporal Graph Filtration for Time
    Series Forecasting.

    TimeFilter flattens the variables and time steps of a lookback window
    into a single patch sequence, learns a patch-level adjacency, and
    filters it patch-specifically into spatial (same-variable), temporal
    (same-time-window) and spatio-temporal regions via a noisy top-p
    mixture-of-experts router before forecasting with a linear head.

    Parameters
    ----------
    loss : nn.Module
        Loss function for training step.
    d_model : int, default=64
        Embedding dimension of the patch tokens.
    d_ff : int or None, default=None
        Hidden dimension of the feed-forward networks; defaults to
        ``2 * d_model``.
    n_heads : int, default=4
        Number of graph heads. Must divide ``d_model``.
    e_layers : int, default=2
        Number of stacked graph-filtration blocks.
    patch_len : int, default=4
        Length of each non-overlapping patch. Must divide the context
        length.
    alpha : float, default=0.1
        KNN keep fraction applied to the raw learned adjacency.
    top_p : float, default=0.5
        Cumulative-probability threshold of the noisy top-p mask router.
    pos : bool, default=True
        Whether to add sinusoidal positional embeddings to the patch tokens.
    dropout : float, default=0.1
        Dropout probability used within the graph blocks.
    logging_metrics : list[nn.Module] or None, default=None
        List of metrics to log during training, validation and testing.
    optimizer : Optimizer or str or None, default="adam"
        Optimizer used for training.
    optimizer_params : dict or None, default=None
        Parameters passed to the optimizer.
    lr_scheduler : str or None, default=None
        Learning rate scheduler utilised.
    lr_scheduler_params : dict or None, default=None
        Parameters passed to the learning rate scheduler.
    metadata : dict or None, default=None
        Metadata for the model from TslibDataModule.

    References
    ----------
    [1] TimeFilter: Patch-Specific Spatial-Temporal Graph Filtration for
        Time Series Forecasting (https://arxiv.org/abs/2501.13041).
    [2] https://github.com/thuml/Time-Series-Library/blob/main/models/TimeFilter.py
    """

    @classmethod
    def _pkg(cls):
        """Package containing the model."""
        from pytorch_forecasting.models.timefilter._timefilter_forecaster_v2 import (
            TimeFilterForecaster,
        )

        return TimeFilterForecaster

    def __init__(
        self,
        loss: nn.Module,
        d_model: int = 64,
        d_ff: int | None = None,
        n_heads: int = 4,
        e_layers: int = 2,
        patch_len: int = 4,
        alpha: float = 0.1,
        top_p: float = 0.5,
        pos: bool = True,
        dropout: float = 0.1,
        logging_metrics: list[nn.Module] | None = None,
        optimizer: Optimizer | str | None = "adam",
        optimizer_params: dict | None = None,
        lr_scheduler: str | None = None,
        lr_scheduler_params: dict | None = None,
        metadata: dict | None = None,
        **kwargs: Any,
    ):
        super().__init__(
            loss=loss,
            logging_metrics=logging_metrics,
            optimizer=optimizer,
            optimizer_params=optimizer_params,
            lr_scheduler=lr_scheduler,
            lr_scheduler_params=lr_scheduler_params,
            metadata=metadata,
        )

        self.d_model = d_model
        self.d_ff = d_ff
        self.n_heads = n_heads
        self.e_layers = e_layers
        self.patch_len = patch_len
        self.alpha = alpha
        self.top_p = top_p
        self.pos = pos
        self.dropout = dropout

        self.save_hyperparameters(ignore=["loss", "logging_metrics", "metadata"])

        self._init_network()

    def _init_network(self):
        """Initialize the TimeFilter network components."""

        self.enc_in = self.cont_dim + self.target_dim

        seq_len = self.context_length

        if self.patch_len <= 0:
            raise ValueError(f"patch_len must be positive, got {self.patch_len}.")

        if seq_len <= 0:
            raise ValueError(
                f"context_length must be positive, got {seq_len}. "
                "Provide a TslibDataModule metadata dictionary."
            )

        if seq_len % self.patch_len != 0:
            raise ValueError(
                f"patch_len ({self.patch_len}) must divide the context length "
                f"({seq_len})."
            )

        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads "
                f"({self.n_heads})."
            )

        # number of patches per variable
        self.num_patches = seq_len // self.patch_len
        # number of patches across all flattened variables
        self.total_patches = seq_len * self.enc_in // self.patch_len

        # embed
        self.patch_embed = PatchEmbed(
            self.d_model, self.patch_len, self.patch_len, self.pos
        )

        # TimeFilter backbone
        self.backbone = TimeFilterBlock(
            self.d_model,
            self.enc_in,
            self.d_ff,
            self.n_heads,
            self.e_layers,
            self.top_p,
            self.dropout,
            self.total_patches,
        )

        # head
        self.n_quantiles = None
        output_dim = self.prediction_length

        if isinstance(self._loss, QuantileLoss):
            self.n_quantiles = len(self._loss.quantiles)
            output_dim *= self.n_quantiles

        self.head = nn.Linear(self.d_model * self.num_patches, output_dim)

        self._masks: torch.Tensor | None = None

    def _get_mask(self, device: torch.device) -> torch.Tensor:
        """
        Build (and cache) the spatial/temporal/spatio-temporal region masks.

        Parameters
        ----------
        device : torch.device
            Device the masks should live on.

        Returns
        -------
        torch.Tensor
            Region masks of shape (num_patches_total, 3, num_patches_total).
        """
        if self._masks is not None and self._masks.device == device:
            return self._masks

        L = self.total_patches
        N = self.num_patches
        dtype = torch.float32
        region_masks: list[torch.Tensor] = []
        for k in range(L):
            S = (
                ((torch.arange(L) % N == k % N) & (torch.arange(L) != k))
                .to(dtype)
                .to(device)
            )
            T = (
                (
                    (torch.arange(L) >= k // N * N)
                    & (torch.arange(L) < k // N * N + N)
                    & (torch.arange(L) != k)
                )
                .to(dtype)
                .to(device)
            )
            ST = torch.ones(L).to(dtype).to(device) - S - T
            ST[k] = 0.0
            region_masks.append(torch.stack([S, T, ST], dim=0))
        masks = torch.stack(region_masks, dim=0)

        self._masks = masks
        return masks

    def _encoder(
        self, x: torch.Tensor, target_indices: torch.Tensor | None
    ) -> torch.Tensor:
        """
        Encode the input time series through the TimeFilter backbone.

        Parameters
        ----------
        x : torch.Tensor
            Input data to the encoder via tensor of shape
            (batch_size, context_length, n_features).
        target_indices : torch.Tensor or None
            Indices of target features to extract from the output.
            If None, all features are returned.

        Returns
        -------
        torch.Tensor
            Forecast tensor.
                For point forecasts, returns shape
                (batch_size, prediction_length, n_targets).
                For quantile forecasts, returns shape
                (batch_size, prediction_length, n_quantiles).
        """
        # x: [B, T, C]
        B, T, C = x.shape

        # x: [B, C*T]
        x = x.permute(0, 2, 1).reshape(B, C * T)
        x = self.patch_embed(x)  # [B, L, D]

        x, _ = self.backbone(x, self._get_mask(x.device), self.alpha)

        # [B, C, L/C, D] -> [B, C, output_dim]
        output = self.head(
            x.reshape(B, C, self.num_patches, self.d_model).flatten(start_dim=-2)
        )

        if target_indices is not None:
            output = output[:, target_indices, :]

        if self.n_quantiles is None:
            return output.transpose(1, 2)

        if output.shape[1] != 1:
            raise ValueError(
                "Quantile forecasting currently only supports a single target."
            )

        return output.squeeze(1).reshape(
            output.shape[0],
            self.prediction_length,
            self.n_quantiles,
        )

    def _prepare_input_data(self, x: dict[str, torch.Tensor]):
        """Prepare input data and target indices for model input."""

        available_features = []
        current_idx = 0

        if "history_cont" in x and x["history_cont"].size(-1) > 0:
            available_features.append(x["history_cont"])
            current_idx += x["history_cont"].size(-1)

        if "history_target" not in x or x["history_target"].size(-1) == 0:
            raise ValueError("No target history found in the input dictionary.")

        n_targets = x["history_target"].size(-1)
        target_indices = list(range(current_idx, current_idx + n_targets))
        available_features.append(x["history_target"])

        input_data = torch.cat(available_features, dim=-1)

        target_indices = torch.tensor(
            target_indices, dtype=torch.long, device=input_data.device
        )

        return input_data, target_indices

    def forward(self, x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Forward pass of the TimeFilter model.

        Parameters
        ----------
        x : dict[str, torch.Tensor]
            Dictionary containing input tensors.

        Returns
        -------
        dict[str, torch.Tensor]
            Dictionary containing the model prediction.
        """

        input_data, target_indices = self._prepare_input_data(x)

        prediction = self._encoder(input_data, target_indices)

        if "target_scale" in x and hasattr(self, "transform_output"):
            prediction = self.transform_output(prediction, x["target_scale"])

        return {"prediction": prediction}
