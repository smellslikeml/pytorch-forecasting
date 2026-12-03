"""
TimeFilter backbone block for the TimeFilter v2 implementation.

Ported from the reference implementation in thuml/Time-Series-Library
(``layers/TimeFilter_layers.py``, MIT license).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def mask_topk(
    adj: torch.Tensor, alpha: float = 0.5, largest: bool = False
) -> torch.Tensor:
    """
    Build a KNN-style keep mask for the learned adjacency.

    Keeps the top ``alpha * L`` entries per row and zeros the rest.

    Parameters
    ----------
    adj : torch.Tensor
        Adjacency tensor of shape (batch, n_heads, num_patches, num_patches).
    alpha : float, default=0.5
        Fraction of entries per row to keep.
    largest : bool, default=False
        Whether the kept entries are the largest (True) or the entries
        remaining after removing the smallest ``k`` (False).

    Returns
    -------
    torch.Tensor
        Binary mask of the same shape as ``adj`` (1 = kept).
    """
    k = int(alpha * adj.shape[-1])
    _, topk_indices = torch.topk(adj, k, dim=-1, largest=largest)
    mask = torch.ones_like(adj, dtype=torch.float32)
    mask.scatter_(-1, topk_indices, 0)
    return mask


class GCN(nn.Module):
    """
    Multi-head graph convolution over a (filtered) adjacency.

    Parameters
    ----------
    dim : int
        Feature dimension of the input nodes.
    n_heads : int
        Number of graph heads used to split ``dim``.
    """

    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.n_heads = n_heads

    def forward(self, adj: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        Propagate node features through the adjacency.

        Parameters
        ----------
        adj : torch.Tensor
            Adjacency tensor of shape (batch, n_heads, num_patches, num_patches).
        x : torch.Tensor
            Node features of shape (batch, num_patches, dim).

        Returns
        -------
        torch.Tensor
            Updated node features of shape (batch, num_patches, dim).
        """
        B, L, D = x.shape
        x = self.proj(x).view(B, L, self.n_heads, -1)  # [B, L, H, D_]
        adj = F.normalize(adj, p=1, dim=-1)
        x = torch.einsum("bhij,bjhd->bihd", adj, x).contiguous()  # [B, L, H, D_]
        return x.view(B, L, -1)


class MaskMoe(nn.Module):
    """
    Mixture-of-experts router selecting spatial/temporal/spatio-temporal masks.

    Learns a soft assignment of each patch to the three graph regions
    (same-variable, same-time-window, cross) via noisy top-p gating.

    Parameters
    ----------
    n_vars : int
        Number of variables (channels) in the input series.
    top_p : float, default=0.5
        Cumulative-probability threshold of the top-p gating.
    num_experts : int, default=3
        Number of routing experts (one per mask region).
    in_dim : int
        Input dimension of the gating linear layers (number of patches).
    """

    def __init__(
        self,
        n_vars: int,
        top_p: float = 0.5,
        num_experts: int = 3,
        in_dim: int = 96,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.n_vars = n_vars
        self.in_dim = in_dim

        self.gate = nn.Linear(self.in_dim, num_experts, bias=False)
        self.noise = nn.Linear(self.in_dim, num_experts, bias=False)
        self.noisy_gating = True
        self.softplus = nn.Softplus()
        self.softmax = nn.Softmax(dim=2)
        self.top_p = top_p

    def cv_squared(self, x: torch.Tensor) -> torch.Tensor:
        """Coefficient of variation squared of the expert loads."""
        eps = 1e-10
        if x.shape[0] == 1:
            return torch.tensor([0], device=x.device, dtype=x.dtype)
        return x.float().var() / (x.float().mean() ** 2 + eps)

    def cross_entropy(self, x: torch.Tensor) -> torch.Tensor:
        """Entropy of the routing distribution (minimized for sharp routing)."""
        eps = 1e-10
        if x.shape[0] == 1:
            return torch.tensor([0], device=x.device, dtype=x.dtype)
        return -torch.mul(x, torch.log(x + eps)).sum(dim=1).mean()

    def noisy_top_k_gating(
        self,
        x: torch.Tensor,
        is_training: bool,
        noise_epsilon: float = 1e-2,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Noisy top-p gating over the mask experts.

        Parameters
        ----------
        x : torch.Tensor
            Gating input of shape (batch * n_heads, num_patches, num_patches).
        is_training : bool
            Whether noise is added to the gating logits.
        noise_epsilon : float, default=1e-2
            Floor on the gating noise standard deviation.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Top-p expert mask of shape
            (batch * n_heads, num_patches, num_experts) and the auxiliary
            routing loss.
        """
        clean_logits = self.gate(x)
        if self.noisy_gating and is_training:
            raw_noise = self.noise(x)
            noise_stddev = self.softplus(raw_noise) + noise_epsilon
            logits = clean_logits + torch.randn_like(clean_logits) * noise_stddev
        else:
            logits = clean_logits

        logits = self.softmax(logits)
        loss_dynamic = self.cross_entropy(logits)

        sorted_probs, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        mask = cumulative_probs > self.top_p

        threshold_indices = mask.long().argmax(dim=-1)
        threshold_mask = nn.functional.one_hot(
            threshold_indices, num_classes=sorted_indices.size(-1)
        ).bool()
        mask = mask & ~threshold_mask

        top_p_mask = torch.zeros_like(mask)
        zero_indices = (mask == 0).nonzero(as_tuple=True)
        top_p_mask[
            zero_indices[0],
            zero_indices[1],
            sorted_indices[zero_indices[0], zero_indices[1], zero_indices[2]],
        ] = 1

        sorted_probs = torch.where(mask, 0.0, sorted_probs)
        loss_importance = self.cv_squared(sorted_probs.sum(0))
        lambda_2 = 0.1
        loss = loss_importance + lambda_2 * loss_dynamic

        return top_p_mask, loss

    def forward(
        self, x: torch.Tensor, masks: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | float]:
        """
        Route each patch row to a combination of the three mask regions.

        Parameters
        ----------
        x : torch.Tensor
            Adjacency tensor of shape (batch, n_heads, num_patches, num_patches).
        masks : torch.Tensor or None, default=None
            Region masks of shape (num_patches, 3, num_patches). Built from
            the model geometry when None.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor or float]
            Combined mask of shape (batch, n_heads, num_patches, num_patches)
            and the auxiliary routing loss.
        """
        B, H, L, _ = x.shape
        device = x.device
        dtype = torch.float32

        mask_base = torch.eye(L, device=device, dtype=dtype).unsqueeze(0).unsqueeze(0)
        if self.top_p == 0.0:
            return mask_base, 0.0

        x = x.reshape(B * H, L, L)
        gates, loss = self.noisy_top_k_gating(x, self.training)
        gates = gates.reshape(B, H, L, -1).float()
        # gates: [B, H, L, 3]

        if masks is None:
            region_masks = []
            N = L // self.n_vars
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
                region_masks.append(torch.stack([S, T, ST], dim=0))
            # region_masks: [L, 3, L]
            masks = torch.stack(region_masks, dim=0)

        mask = torch.einsum("bhli,lid->bhld", gates, masks) + mask_base

        return mask, loss


class GraphLearner(nn.Module):
    """
    Per-head adjacency learner with KNN and MoE region filtration.

    Parameters
    ----------
    dim : int
        Per-head feature dimension.
    n_vars : int
        Number of variables (channels) in the input series.
    top_p : float, default=0.5
        Top-p threshold of the mask routing.
    in_dim : int, default=96
        Input dimension of the mask gating layers (number of patches).
    """

    def __init__(self, dim: int, n_vars: int, top_p: float = 0.5, in_dim: int = 96):
        super().__init__()
        self.dim = dim
        self.proj_1 = nn.Linear(dim, dim)
        self.proj_2 = nn.Linear(dim, dim)
        self.n_vars = n_vars
        self.mask_moe = MaskMoe(n_vars, top_p=top_p, in_dim=in_dim)

    def forward(
        self,
        x: torch.Tensor,
        masks: torch.Tensor | None = None,
        alpha: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor | float]:
        """
        Learn and filter the per-head patch adjacency.

        Parameters
        ----------
        x : torch.Tensor
            Head-split node features of shape (batch, n_heads, num_patches, dim).
        masks : torch.Tensor or None, default=None
            Region masks of shape (num_patches, 3, num_patches).
        alpha : float, default=0.5
            KNN keep fraction applied to the raw adjacency.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor or float]
            Filtered adjacency of shape
            (batch, n_heads, num_patches, num_patches) and the auxiliary
            routing loss.
        """
        adj = F.gelu(torch.einsum("bhid,bhjd->bhij", self.proj_1(x), self.proj_2(x)))
        adj = adj * mask_topk(adj, alpha)  # KNN
        mask, loss = self.mask_moe(adj, masks)
        adj = adj * mask

        return adj, loss


class GraphFilter(nn.Module):
    """
    Graph attention-style layer built on the learned, filtered adjacency.

    Parameters
    ----------
    dim : int
        Feature dimension of the input nodes.
    n_vars : int
        Number of variables (channels) in the input series.
    n_heads : int, default=4
        Number of graph heads.
    scale : float or None, default=None
        Softmax scale; defaults to ``dim ** -0.5``.
    top_p : float, default=0.5
        Top-p threshold of the mask routing.
    dropout : float, default=0.0
        Dropout applied to the filtered adjacency.
    in_dim : int, default=96
        Input dimension of the mask gating layers (number of patches).
    """

    def __init__(
        self,
        dim: int,
        n_vars: int,
        n_heads: int = 4,
        scale: float | None = None,
        top_p: float = 0.5,
        dropout: float = 0.0,
        in_dim: int = 96,
    ):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.scale = dim ** (-0.5) if scale is None else scale
        self.dropout = nn.Dropout(dropout)
        self.graph_learner = GraphLearner(
            self.dim // self.n_heads, n_vars, top_p, in_dim=in_dim
        )
        self.graph_conv = GCN(self.dim, self.n_heads)

    def forward(
        self,
        x: torch.Tensor,
        masks: torch.Tensor | None = None,
        alpha: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor | float]:
        """
        Apply graph filtration and convolution to the patch tokens.

        Parameters
        ----------
        x : torch.Tensor
            Node features of shape (batch, num_patches, dim).
        masks : torch.Tensor or None, default=None
            Region masks of shape (num_patches, 3, num_patches).
        alpha : float, default=0.5
            KNN keep fraction applied to the raw adjacency.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor or float]
            Updated node features of shape (batch, num_patches, dim) and the
            auxiliary routing loss.
        """
        B, L, D = x.shape

        adj, loss = self.graph_learner(
            x.reshape(B, L, self.n_heads, -1).permute(0, 2, 1, 3), masks, alpha
        )  # [B, H, L, L]

        adj = torch.softmax(adj, dim=-1)
        adj = self.dropout(adj)
        out = self.graph_conv(adj, x)
        return out, loss


class GraphBlock(nn.Module):
    """
    Graph filtration block with a residual feed-forward network.

    Parameters
    ----------
    dim : int
        Feature dimension of the patch tokens.
    n_vars : int
        Number of variables (channels) in the input series.
    d_ff : int or None, default=None
        Hidden dimension of the feed-forward network; defaults to ``4 * dim``.
    n_heads : int, default=4
        Number of graph heads.
    top_p : float, default=0.5
        Top-p threshold of the mask routing.
    dropout : float, default=0.0
        Dropout probability.
    in_dim : int, default=96
        Input dimension of the mask gating layers (number of patches).
    """

    def __init__(
        self,
        dim: int,
        n_vars: int,
        d_ff: int | None = None,
        n_heads: int = 4,
        top_p: float = 0.5,
        dropout: float = 0.0,
        in_dim: int = 96,
    ):
        super().__init__()
        self.dim = dim
        self.d_ff = dim * 4 if d_ff is None else d_ff
        self.gnn = GraphFilter(
            self.dim, n_vars, n_heads, top_p=top_p, dropout=dropout, in_dim=in_dim
        )
        self.norm1 = nn.LayerNorm(self.dim)
        self.ffn = nn.Sequential(
            nn.Linear(self.dim, self.d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_ff, self.dim),
        )
        self.norm2 = nn.LayerNorm(self.dim)

    def forward(
        self,
        x: torch.Tensor,
        masks: torch.Tensor | None = None,
        alpha: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor | float]:
        """
        Apply graph filtration and a feed-forward network with residuals.

        Parameters
        ----------
        x : torch.Tensor
            Node features of shape (batch, num_patches, dim).
        masks : torch.Tensor or None, default=None
            Region masks of shape (num_patches, 3, num_patches).
        alpha : float, default=0.5
            KNN keep fraction applied to the raw adjacency.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor or float]
            Updated node features of shape (batch, num_patches, dim) and the
            auxiliary routing loss.
        """
        out, loss = self.gnn(self.norm1(x), masks, alpha)
        x = x + out
        x = x + self.ffn(self.norm2(x))
        return x, loss


class TimeFilterBlock(nn.Module):
    """
    TimeFilter backbone: stacked graph-filtration blocks.

    Parameters
    ----------
    hidden_dim : int
        Feature dimension of the patch tokens.
    n_vars : int
        Number of variables (channels) in the input series.
    d_ff : int or None, default=None
        Hidden dimension of the feed-forward networks; defaults to
        ``2 * hidden_dim``.
    n_heads : int, default=4
        Number of graph heads.
    n_blocks : int, default=3
        Number of stacked graph blocks.
    top_p : float, default=0.5
        Top-p threshold of the mask routing.
    dropout : float, default=0.0
        Dropout probability.
    in_dim : int, default=96
        Input dimension of the mask gating layers (number of patches).
    """

    def __init__(
        self,
        hidden_dim: int,
        n_vars: int,
        d_ff: int | None = None,
        n_heads: int = 4,
        n_blocks: int = 3,
        top_p: float = 0.5,
        dropout: float = 0.0,
        in_dim: int = 96,
    ):
        super().__init__()
        self.dim = hidden_dim
        self.d_ff = self.dim * 2 if d_ff is None else d_ff
        # graph blocks
        self.blocks = nn.ModuleList(
            [
                GraphBlock(self.dim, n_vars, self.d_ff, n_heads, top_p, dropout, in_dim)
                for _ in range(n_blocks)
            ]
        )
        self.n_blocks = n_blocks

    def forward(
        self,
        x: torch.Tensor,
        masks: torch.Tensor | None = None,
        alpha: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor | float]:
        """
        Run the patch tokens through the stacked graph blocks.

        Parameters
        ----------
        x : torch.Tensor
            Patch tokens of shape (batch, num_patches, dim).
        masks : torch.Tensor or None, default=None
            Region masks of shape (num_patches, 3, num_patches).
        alpha : float, default=0.5
            KNN keep fraction applied to the raw adjacency.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor or float]
            Updated patch tokens of shape (batch, num_patches, dim) and the
            averaged auxiliary routing loss.
        """
        moe_loss: torch.Tensor | float = 0.0
        for block in self.blocks:
            x, loss = block(x, masks, alpha)
            moe_loss = moe_loss + loss
        moe_loss = moe_loss / self.n_blocks
        return x, moe_loss
