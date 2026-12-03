import torch


@torch.no_grad()
def soft_update(network: torch.nn.Module, target_network: torch.nn.Module, tau: float) -> None:
    """Polyak-average network parameters into a target network."""
    if not 0 <= tau <= 1:
        raise ValueError("tau must be between 0 and 1")
    for target_parameter, parameter in zip(
        target_network.parameters(), network.parameters(), strict=True
    ):
        target_parameter.mul_(1 - tau).add_(parameter, alpha=tau)
