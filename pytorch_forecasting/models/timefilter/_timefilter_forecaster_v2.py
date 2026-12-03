"""TimeFilter forecaster."""

from pathlib import Path
from typing import Any

from lightning.pytorch import Trainer
from torch import nn
from torch.optim import Optimizer

from pytorch_forecasting.models.base._base_forecaster import BaseForecaster


class TimeFilterForecaster(BaseForecaster):
    """TimeFilter Forecaster.

    Parameters
    ----------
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
    loss : nn.Module, optional
        Loss function for training. Defaults to ``MAE()``.
    logging_metrics : list[nn.Module] | None, default=None
        Metrics to log during training, validation and testing.
    optimizer : Optimizer | str | None, default='adam'
        Optimizer used for training.
    optimizer_params : dict | None, default=None
        Parameters passed to the optimizer.
    lr_scheduler : str | None, default=None
        Learning rate scheduler.
    lr_scheduler_params : dict | None, default=None
        Parameters passed to the learning rate scheduler.
    trainer : lightning.pytorch.Trainer, optional
        See :class:`~pytorch_forecasting.models.base.BaseForecaster`.
    datamodule : TslibDataModule, optional
        Configured, data-less datamodule. See
        :class:`~pytorch_forecasting.models.base.BaseForecaster`.
    ckpt_path : str or Path, optional
        See :class:`~pytorch_forecasting.models.base.BaseForecaster`.

    References
    ----------
    [1] TimeFilter: Patch-Specific Spatial-Temporal Graph Filtration for
        Time Series Forecasting (https://arxiv.org/abs/2501.13041).
    """

    _tags = {
        "info:name": "TimeFilter",
        "info:compute": 2,
        "authors": ["remyx-ai"],
        "info:y_type": ["numeric"],
        "capability:exogenous": True,
        "capability:multivariate": True,
        "capability:pred_int": True,
        "capability:flexible_history_length": False,
        "capability:cold_start": False,
    }

    def __init__(
        self,
        d_model: int = 64,
        d_ff: int | None = None,
        n_heads: int = 4,
        e_layers: int = 2,
        patch_len: int = 4,
        alpha: float = 0.1,
        top_p: float = 0.5,
        pos: bool = True,
        dropout: float = 0.1,
        loss: nn.Module | None = None,
        logging_metrics: list[nn.Module] | None = None,
        optimizer: Optimizer | str | None = "adam",
        optimizer_params: dict | None = None,
        lr_scheduler: str | None = None,
        lr_scheduler_params: dict | None = None,
        trainer: Trainer | None = None,
        datamodule: Any = None,
        ckpt_path: str | Path | None = None,
    ):
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_heads = n_heads
        self.e_layers = e_layers
        self.patch_len = patch_len
        self.alpha = alpha
        self.top_p = top_p
        self.pos = pos
        self.dropout = dropout
        self.loss = loss
        self.logging_metrics = logging_metrics
        self.optimizer = optimizer
        self.optimizer_params = optimizer_params
        self.lr_scheduler = lr_scheduler
        self.lr_scheduler_params = lr_scheduler_params
        self.trainer = trainer
        self.datamodule = datamodule
        self.ckpt_path = ckpt_path
        super().__init__(
            trainer=self.trainer, datamodule=self.datamodule, ckpt_path=self.ckpt_path
        )

    @classmethod
    def get_cls(cls):
        """Get model class."""
        from pytorch_forecasting.models.timefilter._timefilter_v2 import TimeFilter

        return TimeFilter

    @classmethod
    def get_datamodule_cls(cls):
        """Get the underlying DataModule class."""
        from pytorch_forecasting.data.data_module import TslibDataModule

        return TslibDataModule

    def get_model_params(self) -> dict[str, Any]:
        """Kwargs for ``get_cls()``, with ``None`` sentinels resolved."""
        from pytorch_forecasting.metrics import MAE

        return dict(
            d_model=self.d_model,
            d_ff=self.d_ff,
            n_heads=self.n_heads,
            e_layers=self.e_layers,
            patch_len=self.patch_len,
            alpha=self.alpha,
            top_p=self.top_p,
            pos=self.pos,
            dropout=self.dropout,
            loss=MAE() if self.loss is None else self.loss,
            logging_metrics=self.logging_metrics,
            optimizer=self.optimizer,
            optimizer_params=self.optimizer_params,
            lr_scheduler=self.lr_scheduler,
            lr_scheduler_params=self.lr_scheduler_params,
        )

    @classmethod
    def get_test_train_params(cls):
        """
        Return testing parameter settings for the trainer.

        Returns
        -------
        list[dict]
            Parameter configurations used to create testing instances of the
            TimeFilter class.
        """

        import torch.nn as nn

        from pytorch_forecasting.metrics import SMAPE

        params = [
            dict(
                datamodule_cfg=dict(
                    context_length=8,
                    prediction_length=2,
                ),
            ),
            dict(
                d_model=64,
                d_ff=128,
                n_heads=4,
                e_layers=2,
                patch_len=4,
                alpha=0.1,
                top_p=0.5,
                dropout=0.1,
                logging_metrics=[SMAPE()],
                datamodule_cfg=dict(
                    context_length=16,
                    prediction_length=3,
                ),
            ),
            dict(
                d_model=32,
                d_ff=64,
                n_heads=2,
                e_layers=1,
                patch_len=2,
                dropout=0.0,
                loss=nn.MSELoss(),
                datamodule_cfg=dict(
                    context_length=8,
                    prediction_length=2,
                ),
            ),
            dict(
                optimizer="adamw",
                optimizer_params={"lr": 1e-3},
                datamodule_cfg=dict(
                    context_length=8,
                    prediction_length=2,
                ),
            ),
        ]

        return params
