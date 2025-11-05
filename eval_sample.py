import argparse
from typing import Optional

import torch

from model import DiscreteCondDenoiser
from sampling import sample_sequences
from utils.norm import CondNormalizer
from utils.vocab import decode, load_vocab


def _load_model(
    checkpoint_path: str,
    device: torch.device,
    vocab_size: int,
    seq_len: int,
    hidden_size: int,
    num_layers: int,
    num_heads: int,
    mlp_ratio: float,
    graph_dim: Optional[int],
) -> DiscreteCondDenoiser:
    state = torch.load(checkpoint_path, map_location=device)
    config = {}
    state_dict = state
    if isinstance(state, dict) and "state_dict" in state:
        state_dict = state["state_dict"]
        config = state.get("config", {})

    model = DiscreteCondDenoiser(
        vocab_size=config.get("vocab_size", vocab_size),
        max_seq_len=config.get("max_seq_len", seq_len),
        hidden_size=config.get("hidden_size", hidden_size),
        num_layers=config.get("num_layers", num_layers),
        num_heads=config.get("num_heads", num_heads),
        mlp_ratio=config.get("mlp_ratio", mlp_ratio),
        cond_dim=config.get("cond_dim", 2),
        graph_embed_dim=config.get("graph_embed_dim", graph_dim),
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample ABC command sequences from a trained model")
    parser.add_argument("--checkpoint", required=True, help="Path to the trained model checkpoint")
    parser.add_argument("--vocab", required=True, help="Path to the vocabulary file")
    parser.add_argument("--delay", type=float, required=True, help="Normalized delay value")
    parser.add_argument("--area", type=float, required=True, help="Normalized area value")
    parser.add_argument("--mask-id", type=int, required=True)
    parser.add_argument("--pad-id", type=int, required=True)
    parser.add_argument("--eos-id", type=int, default=None)
    parser.add_argument("--timesteps", type=int, default=16)
    parser.add_argument("--cfg-scale", type=float, default=5.0)
    parser.add_argument("--topk", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--mlp-ratio", type=float, default=4.0)
    parser.add_argument("--seq-len", type=int, default=25)
    parser.add_argument("--graph-dim", type=int, default=None)
    parser.add_argument("--normalizer", type=str, default=None, help="Path to saved normalizer stats")
    parser.add_argument("--graph-emb", type=str, default=None, help="Path to a graph embedding tensor")
    args = parser.parse_args()

    device = torch.device(args.device)
    _, itos = load_vocab(args.vocab)
    vocab_size = len(itos)

    model = _load_model(
        checkpoint_path=args.checkpoint,
        device=device,
        vocab_size=vocab_size,
        seq_len=args.seq_len,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        graph_dim=args.graph_dim,
    )

    normalizer: Optional[CondNormalizer] = None
    if args.normalizer is not None:
        normalizer = CondNormalizer.load(args.normalizer, device=device)

    cond_vec = torch.tensor([[args.delay, args.area]], dtype=torch.float32, device=device)
    if normalizer is not None:
        cond_vec = normalizer.normalize(cond_vec)

    graph_emb = None
    if args.graph_emb is not None:
        graph_tensor = torch.load(args.graph_emb, map_location=device)
        if graph_tensor.ndim == 1:
            graph_tensor = graph_tensor.unsqueeze(0)
        graph_emb = graph_tensor.to(device)

    sampled = sample_sequences(
        model=model,
        vocab_size=vocab_size,
        mask_id=args.mask_id,
        pad_id=args.pad_id,
        eos_id=args.eos_id,
        cond_vec=cond_vec,
        timesteps=args.timesteps,
        cfg_scale=args.cfg_scale,
        topk=args.topk,
        device=args.device,
        graph_emb=graph_emb,
    )

    decoded = decode(sampled[0].tolist(), itos)
    print(decoded)


if __name__ == "__main__":
    main()
