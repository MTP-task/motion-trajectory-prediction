"""Training losses of the deep baselines."""

from torch import nn
import torch.nn.functional as F

from mtp.modeling.metrics import sequence_corrcoef


class SequenceRegressionLoss(nn.Module):
    """Regression loss used by all deep baselines.

    The loss is the Huber loss plus ``corr_weight * (1 - r)``, where r is the mean
    correlation from `sequence_corrcoef`. The correlation term rewards getting the shape
    of each velocity curve right, not only its values.

    Parameters
    ----------
    corr_weight : float
        Weight of the correlation term.
    huber_beta : float
        Threshold of the Huber (SmoothL1) loss.
    """

    def __init__(self, corr_weight: float = 0.10, huber_beta: float = 0.5):
        super().__init__()
        self.corr_weight = corr_weight
        self.huber = nn.SmoothL1Loss(beta=huber_beta)

    def forward(self, y_pred, y_true):
        """Compute the loss for predictions of shape (batch, n_times, n_outputs)."""
        huber = self.huber(y_pred, y_true)
        corr = sequence_corrcoef(y_pred, y_true)
        return huber + self.corr_weight * (1.0 - corr)


def proto_alignment_loss(h_eeg, target_id, prototypes):
    """Return how far each trial's EEG features are from its target's prototype.

    Parameters
    ----------
    h_eeg : Tensor, shape (batch, latent_dim, n_times)
        EEG features of the student model.
    target_id : Tensor of int, shape (batch,)
        Target index of each trial.
    prototypes : Tensor, shape (n_targets, latent_dim)
        One prototype per target, from `compute_me_prototypes`.

    Returns
    -------
    Tensor
        A scalar: 1 minus the cosine similarity between the time-averaged features and
        the prototype, averaged over the batch.
    """
    z = h_eeg.mean(dim=-1)
    z = F.normalize(z, dim=-1)
    p = prototypes[target_id]
    p = F.normalize(p, dim=-1)
    return (1.0 - (z * p).sum(dim=-1)).mean()
