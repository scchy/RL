import pytest
import torch

from RLAlgo._utils import soft_update


def test_soft_update_uses_polyak_averaging():
    network = torch.nn.Linear(1, 1, bias=False)
    target = torch.nn.Linear(1, 1, bias=False)
    network.weight.data.fill_(2.0)
    target.weight.data.fill_(0.0)

    soft_update(network, target, tau=0.25)

    assert target.weight.item() == pytest.approx(0.5)
    with pytest.raises(ValueError, match="tau"):
        soft_update(network, target, tau=1.1)
