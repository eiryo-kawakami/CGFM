#
# Loss functions for direct 24h CGM forecasting
# Xuyang ZHAO
#
# Main objective:
#   Huber point loss
#   + Wasserstein-style distribution loss
#   + Top/Bottom-k extrema loss
#

import torch
import torch.nn.functional as F



def point_huber_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    beta: float = 1.0,
) -> torch.Tensor:
    """
    Point-wise Smooth-L1 / Huber loss.

    pred, target: [B, L]
    """
    return F.smooth_l1_loss(
        pred,
        target,
        reduction="mean",
        beta=beta,
    )



def distribution_wasserstein_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """
    Empirical 1D Wasserstein-1 distance for equal-size sequences.

    For each sample:
        sort(pred) and sort(target),
        then calculate the mean absolute difference.

    This preserves the overall 24 h glucose distribution without requiring
    each peak/trough to occur at exactly the same future time point.

    pred, target: [B, L]
    """
    pred_sorted = torch.sort(pred, dim=1).values
    target_sorted = torch.sort(target, dim=1).values

    return torch.mean(
        torch.abs(pred_sorted - target_sorted)
    )



def extrema_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    k: int = 10,
) -> torch.Tensor:
    """
    Match the upper and lower tails of the 24 h trajectory.

    With L=96 and k=10, approximately the highest and lowest 10% of points
    are explicitly constrained.

    pred, target: [B, L]
    """
    if k <= 0:
        raise ValueError("k must be > 0")

    k = min(k, pred.size(1))

    # Highest k values, ordered from high to low.
    pred_top = torch.topk(pred, k=k, dim=1, largest=True, sorted=True).values
    true_top = torch.topk(target, k=k, dim=1, largest=True, sorted=True).values

    # Lowest k values, ordered from low to high.
    pred_bottom = torch.topk(pred, k=k, dim=1, largest=False, sorted=True).values
    true_bottom = torch.topk(target, k=k, dim=1, largest=False, sorted=True).values

    loss_peak = torch.mean(torch.abs(pred_top - true_top))
    loss_trough = torch.mean(torch.abs(pred_bottom - true_bottom))

    return loss_peak + loss_trough



def amplitude_preserving_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    lambda_dist: float = 0.1,
    lambda_ext: float = 0.1,
    extrema_k: int = 10,
    huber_beta: float = 1.0,
    return_components: bool = False,
):
    """
    Direct multi-horizon amplitude-preserving objective.

    Total:
        L = L_point
            + lambda_dist * L_distribution
            + lambda_ext  * L_extrema

    The point term preserves time-aligned forecasting accuracy.
    The distribution term prevents global range shrinkage.
    The extrema term explicitly protects peaks and troughs.
    """
    loss_point = point_huber_loss(
        pred,
        target,
        beta=huber_beta,
    )

    loss_dist = distribution_wasserstein_loss(
        pred,
        target,
    )

    loss_ext = extrema_loss(
        pred,
        target,
        k=extrema_k,
    )

    total = (
        loss_point
        + lambda_dist * loss_dist
        + lambda_ext * loss_ext
    )

    if return_components:
        return total, {
            "point": loss_point.detach(),
            "distribution": loss_dist.detach(),
            "extrema": loss_ext.detach(),
        }

    return total


