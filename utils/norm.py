import json
from pathlib import Path
from typing import Iterable

import torch


class CondNormalizer:
    def __init__(self, mean: torch.Tensor, std: torch.Tensor, eps: float = 1e-6) -> None:
        if mean.ndim != 1 or std.ndim != 1:
            raise ValueError("mean and std must be 1-D tensors")
        if mean.shape != std.shape:
            raise ValueError("mean and std must have the same shape")
        self.mean = mean
        self.std = torch.clamp(std, min=eps)
        self.eps = eps

    @classmethod
    def from_stats(cls, mean: Iterable[float], std: Iterable[float], device: str = "cpu") -> "CondNormalizer":
        mean_tensor = torch.tensor(list(mean), dtype=torch.float32, device=device)
        std_tensor = torch.tensor(list(std), dtype=torch.float32, device=device)
        return cls(mean_tensor, std_tensor)

    @classmethod
    def compute(cls, data: torch.Tensor) -> "CondNormalizer":
        if data.ndim != 2:
            raise ValueError("data must have shape [N, C]")
        mean = data.mean(dim=0)
        std = data.std(dim=0, unbiased=False)
        return cls(mean, std)

    def normalize(self, cond: torch.Tensor) -> torch.Tensor:
        return (cond - self.mean) / self.std

    def denormalize(self, cond: torch.Tensor) -> torch.Tensor:
        return cond * self.std + self.mean

    def to(self, device: str) -> "CondNormalizer":
        return CondNormalizer(self.mean.to(device), self.std.to(device), self.eps)

    def save(self, path: str) -> None:
        payload = {
            "mean": self.mean.cpu().tolist(),
            "std": self.std.cpu().tolist(),
            "eps": self.eps,
        }
        with Path(path).open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "CondNormalizer":
        with Path(path).open("r", encoding="utf-8") as f:
            payload = json.load(f)
        mean = torch.tensor(payload["mean"], dtype=torch.float32, device=device)
        std = torch.tensor(payload["std"], dtype=torch.float32, device=device)
        eps = float(payload.get("eps", 1e-6))
        return cls(mean, std, eps)


def normalize(cond: torch.Tensor, normalizer: CondNormalizer) -> torch.Tensor:
    return normalizer.normalize(cond)


def denormalize(cond: torch.Tensor, normalizer: CondNormalizer) -> torch.Tensor:
    return normalizer.denormalize(cond)
