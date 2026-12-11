"""Distribution-aware regression loss for PPG age training."""

from torch import nn

from .fast_soft_sort.pytorch_ops import soft_sort


class DistLoss(nn.Module):
    """Combine prediction error with an error against the target distribution."""

    def __init__(self, loss_fn="mae", loss_weight=1.0, regularization_strength=0.01):
        super().__init__()
        if isinstance(loss_fn, nn.Module):
            self.loss_fn = loss_fn
        elif loss_fn in ("mae", "l1"):
            self.loss_fn = nn.L1Loss()
        elif loss_fn in ("mse", "l2"):
            self.loss_fn = nn.MSELoss()
        else:
            raise ValueError("loss_fn must be 'mae', 'l1', 'mse', 'l2', or an nn.Module.")
        self.loss_weight = loss_weight
        self.regularization_strength = regularization_strength

    def forward(self, inp, tar, theoretical_labels):
        """Compare sorted predictions with the KDE-derived age labels."""
        sorted_inp = soft_sort(
            inp.reshape(1, -1).cpu(),
            regularization_strength=self.regularization_strength,
        ).reshape(-1, 1).to(inp.device)

        # NumPy soft sorting returns float64. MSE backward requires matching dtypes.
        if isinstance(self.loss_fn, nn.MSELoss):
            theoretical_labels = theoretical_labels.to(dtype=sorted_inp.dtype)
        dist_loss = self.loss_fn(sorted_inp, theoretical_labels)
        plain_loss = self.loss_fn(inp, tar)
        return (self.loss_weight * dist_loss + plain_loss).mean()
