import argparse
from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from model import DiscreteCondDenoiser
from utils.sched import gamma_schedule_cosine, gamma_schedule_linear


def _mask_inputs(
    x0_ids: torch.LongTensor,
    gamma_values: torch.FloatTensor,
    mask_token_id: int,
    pad_token_id: int,
) -> torch.LongTensor:
    x_tau = x0_ids.clone()
    batch_size, _ = x0_ids.shape
    device = x0_ids.device

    for idx in range(batch_size):
        valid_positions = torch.nonzero(x0_ids[idx] != pad_token_id, as_tuple=False).squeeze(1)
        if valid_positions.numel() == 0:
            continue
        gamma = gamma_values[idx].item()
        if gamma <= 0:
            continue
        mask_flags = torch.rand(valid_positions.numel(), device=device) < gamma
        if not mask_flags.any():
            random_choice = torch.randint(0, valid_positions.numel(), (1,), device=device)
            mask_flags[random_choice] = True
        mask_indices = valid_positions[mask_flags]
        x_tau[idx, mask_indices] = mask_token_id
    return x_tau


def train_epoch(
    model: DiscreteCondDenoiser,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    timesteps: int,
    mask_token_id: int,
    pad_token_id: int,
    cond_drop_prob: float = 0.15,
    amp: bool = True,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    schedule_type: str = "cosine",
    graph_key: Optional[str] = "graph_emb",
) -> float:
    model.train()
    if schedule_type == "linear":
        gamma_schedule = gamma_schedule_linear(timesteps).to(device)
    else:
        gamma_schedule = gamma_schedule_cosine(timesteps).to(device)

    scaler = torch.cuda.amp.GradScaler(enabled=amp and device.type == "cuda")

    total_loss = 0.0
    steps = 0

    for batch in dataloader:
        x0_ids = batch["x0_ids"].to(device)
        cond_vec = batch["cond_vec"].to(device)
        graph_emb = batch.get(graph_key) if graph_key is not None else None
        if graph_emb is not None:
            graph_emb = graph_emb.to(device)

        batch_size = x0_ids.size(0)
        t = torch.randint(1, timesteps + 1, (batch_size,), device=device)
        gamma_values = gamma_schedule[t - 1]
        x_tau = _mask_inputs(x0_ids, gamma_values, mask_token_id, pad_token_id)

        cond_input = cond_vec.clone()
        drop_mask = torch.rand(batch_size, device=device) < cond_drop_prob
        cond_input[drop_mask] = 0.0

        graph_input = graph_emb
        if graph_input is not None:
            graph_input = graph_input.clone()
            graph_input[drop_mask] = 0.0

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=amp):
            logits = model(x_tau, t, cond_input, graph_input)
            loss = F.cross_entropy(
                logits.view(-1, model.vocab_size),
                x0_ids.view(-1),
                ignore_index=pad_token_id,
            )

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item()
        steps += 1

    return total_loss / max(steps, 1)


class DummyDataset(Dataset):
    def __init__(
        self,
        length: int,
        seq_len: int,
        vocab_size: int,
        pad_token_id: int,
        eos_token_id: int,
        graph_dim: Optional[int] = None,
    ) -> None:
        self.length = length
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id
        self.graph_dim = graph_dim

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        seq = torch.randint(3, self.vocab_size, (self.seq_len,), dtype=torch.long)
        eos_pos = torch.randint(0, self.seq_len, (1,)).item()
        seq[eos_pos] = self.eos_token_id
        cond = torch.randn(2)
        sample = {
            "x0_ids": seq,
            "cond_vec": cond,
        }
        if self.graph_dim is not None:
            sample["graph_emb"] = torch.randn(self.graph_dim)
        return sample


def create_dummy_dataloader(
    batch_size: int,
    length: int,
    seq_len: int,
    vocab_size: int,
    pad_token_id: int,
    eos_token_id: int,
    graph_dim: Optional[int] = None,
) -> DataLoader:
    dataset = DummyDataset(length, seq_len, vocab_size, pad_token_id, eos_token_id, graph_dim)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal training loop for the discrete denoiser")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=25)
    parser.add_argument("--vocab-size", type=int, default=32)
    parser.add_argument("--timesteps", type=int, default=16)
    parser.add_argument("--mask-token-id", type=int, default=1)
    parser.add_argument("--pad-token-id", type=int, default=0)
    parser.add_argument("--eos-token-id", type=int, default=2)
    parser.add_argument("--cond-drop-prob", type=float, default=0.15)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--use-dummy-data", action="store_true")
    parser.add_argument("--graph-dim", type=int, default=None)
    parser.add_argument("--schedule-type", choices=["cosine", "linear"], default="cosine")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)

    model = DiscreteCondDenoiser(
        vocab_size=args.vocab_size,
        max_seq_len=args.seq_len,
        hidden_size=512,
        num_layers=6,
        num_heads=8,
        mlp_ratio=4.0,
        cond_dim=2,
        graph_embed_dim=args.graph_dim,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    if args.use_dummy_data:
        dataloader = create_dummy_dataloader(
            batch_size=args.batch_size,
            length=max(args.batch_size * 4, 32),
            seq_len=args.seq_len,
            vocab_size=args.vocab_size,
            pad_token_id=args.pad_token_id,
            eos_token_id=args.eos_token_id,
            graph_dim=args.graph_dim,
        )
    else:
        raise RuntimeError("Please provide a custom DataLoader or run with --use-dummy-data for a smoke test.")

    graph_key = "graph_emb" if args.graph_dim is not None else None

    for epoch in range(1, args.epochs + 1):
        avg_loss = train_epoch(
            model,
            dataloader,
            optimizer,
            device,
            timesteps=args.timesteps,
            mask_token_id=args.mask_token_id,
            pad_token_id=args.pad_token_id,
            cond_drop_prob=args.cond_drop_prob,
            amp=device.type == "cuda",
            schedule_type=args.schedule_type,
            graph_key=graph_key,
        )
        print(f"epoch {epoch}: loss={avg_loss:.4f}")


if __name__ == "__main__":
    main()
