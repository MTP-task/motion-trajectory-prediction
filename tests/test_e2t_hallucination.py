"""Tests of the E2T hallucination student."""

import pytest
import torch

from mtp.modeling.e2t.hallucination import HALLUC_HEADS, E2THallucStudent, ImuHallucinator
from mtp.modeling.e2t.models import E2TStudent


@pytest.mark.parametrize(
    "kind, changed", [("linear", [15]), ("mlp", [15]), ("conv", list(range(11, 20)))]
)
def test_hallucinator_heads_and_the_time_steps_they_see(kind, changed):
    torch.manual_seed(0)
    head = ImuHallucinator(model_dim=64, dropout=0.2, kind=kind).eval()
    x = torch.randn(2, 30, 64)
    assert head(x).shape == (2, 30, 64)
    # Changing time step 15 of the input changes only the outputs that see it.
    x2 = x.clone()
    x2[:, 15] += 1.0
    diff = (head(x2) - head(x)).abs().sum(dim=(0, 2))
    assert torch.nonzero(diff).flatten().tolist() == changed


def test_hallucinator_rejects_an_unknown_kind():
    assert set(HALLUC_HEADS) == {"linear", "mlp", "conv"}
    with pytest.raises(ValueError, match="hallucinator kind"):
        ImuHallucinator(model_dim=64, dropout=0.2, kind="gru")


@pytest.mark.parametrize("kind", HALLUC_HEADS)
def test_halluc_student_shapes_and_features(kind):
    torch.manual_seed(0)
    model = E2THallucStudent(n_channels=4, out_dim=9, target_len=90, halluc_head=kind).eval()
    eeg = torch.randn(2, 4, 1536)
    pred, features = model(eeg, return_features=True)
    assert pred.shape == (2, 90, 9)
    assert set(features) == {"shared", "imu_hat", "contextual"}
    assert all(f.shape == (2, 90, 64) for f in features.values())
    torch.testing.assert_close(features["imu_hat"], model.hallucinator(features["shared"]))
    torch.testing.assert_close(model(eeg), pred)


def test_halluc_student_starts_from_the_weights_of_the_other_students():
    torch.manual_seed(0)
    student = E2TStudent(n_channels=4, out_dim=9, target_len=90).eval()
    model = E2THallucStudent(n_channels=4, out_dim=9, target_len=90).eval()
    # Every key of the EEG-only student must match, so all students start alike.
    model.eeg_model.load_state_dict(student.state_dict())
    eeg = torch.randn(2, 4, 1536)
    _, features = model(eeg, return_features=True)
    torch.testing.assert_close(features["shared"], student.encode_eeg_shared(eeg))
