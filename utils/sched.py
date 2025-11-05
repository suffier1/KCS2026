import math
import torch


def gamma_schedule_linear(T: int) -> torch.FloatTensor:
    if T <= 0:
        raise ValueError("T must be positive")
    return torch.linspace(1.0, 0.0, steps=T)


def gamma_schedule_cosine(T: int) -> torch.FloatTensor:
    if T <= 0:
        raise ValueError("T must be positive")
    steps = torch.linspace(0, math.pi / 2, steps=T)
    return torch.cos(steps)
