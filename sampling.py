from typing import Optional

import torch
import torch.nn.functional as F

from utils.sched import gamma_schedule_cosine


@torch.no_grad()
def sample_sequences(
    model,
    vocab_size: int,
    mask_id: int,
    pad_id: int,
    eos_id: Optional[int],
    cond_vec: torch.FloatTensor,
    timesteps: int = 16,
    cfg_scale: float = 5.0,
    topk: int = 1,
    device: str = "cuda",
    graph_emb: Optional[torch.FloatTensor] = None,
) -> torch.LongTensor:
    if cond_vec.ndim != 2:
        raise ValueError("cond_vec must have shape [B, C]")

    model.eval()
    device = torch.device(device)
    cond_vec = cond_vec.to(device)
    if graph_emb is not None:
        graph_emb = graph_emb.to(device)
    batch_size = cond_vec.size(0)
    seq_len = getattr(model, "max_seq_len", None)
    if seq_len is None:
        raise AttributeError("model must define max_seq_len attribute")

    sequences = torch.full((batch_size, seq_len), mask_id, dtype=torch.long, device=device)

    schedule = gamma_schedule_cosine(timesteps)
    mask_schedule = schedule.to(device)
    seq_len_tensor = torch.full((batch_size,), seq_len, dtype=torch.long, device=device)

    for step_idx in range(timesteps):
        step = timesteps - step_idx
        step_tensor = torch.full((batch_size,), step, dtype=torch.long, device=device)

        cond_logits = model(sequences, step_tensor, cond_vec, graph_emb=graph_emb)
        uncond_logits = model(
            sequences,
            step_tensor,
            torch.zeros_like(cond_vec),
            graph_emb=torch.zeros_like(graph_emb) if graph_emb is not None else None,
        )
        logits = uncond_logits + cfg_scale * (cond_logits - uncond_logits)

        mask_positions = sequences.eq(mask_id)
        if not mask_positions.any():
            break

        frac_to_keep = mask_schedule[step_idx]
        target_mask = torch.clamp(
            torch.ceil(frac_to_keep * seq_len_tensor.float()), min=0, max=seq_len
        ).to(torch.long)

        for b in range(batch_size):
            mask_indices = torch.nonzero(mask_positions[b], as_tuple=False).squeeze(1)
            if mask_indices.numel() == 0:
                continue

            current_mask = mask_indices.numel()
            target = min(target_mask[b].item(), current_mask)
            fill_count = current_mask - target
            if fill_count <= 0:
                continue

            logits_b = logits[b, mask_indices, :]
            topk_val = min(topk, vocab_size)
            values, indices = torch.topk(logits_b, k=topk_val, dim=-1)
            confidence = values[:, 0]
            ranked = torch.argsort(confidence, descending=True)
            chosen = ranked[:fill_count]
            selected_positions = mask_indices[chosen]

            if topk_val == 1:
                tokens = indices[chosen, 0]
            else:
                probs = F.softmax(values[chosen], dim=-1)
                sampled = torch.multinomial(probs, num_samples=1)
                tokens = indices[chosen, :].gather(1, sampled).squeeze(1)

            sequences[b, selected_positions] = tokens

    # Fill remaining masks with argmax tokens
    mask_positions = sequences.eq(mask_id)
    if mask_positions.any():
        step_tensor = torch.ones((batch_size,), dtype=torch.long, device=device)
        logits = model(sequences, step_tensor, cond_vec, graph_emb=graph_emb)
        top_tokens = torch.argmax(logits, dim=-1)
        sequences = torch.where(mask_positions, top_tokens, sequences)

    if eos_id is not None:
        # Ensure tokens after EOS become PAD
        for b in range(batch_size):
            eos_positions = torch.nonzero(sequences[b] == eos_id, as_tuple=False)
            if eos_positions.numel() > 0:
                first_eos = eos_positions[0].item()
                sequences[b, first_eos + 1 :] = pad_id

    return sequences
