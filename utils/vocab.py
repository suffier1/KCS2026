import json
from pathlib import Path
from typing import Dict, List, Tuple


def load_vocab(vocab_path: str) -> Tuple[Dict[str, int], List[str]]:
    path = Path(vocab_path)
    if not path.exists():
        raise FileNotFoundError(f"Vocabulary file not found: {vocab_path}")

    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        stoi = data["stoi"]
        itos = data["itos"]
        if isinstance(stoi, list):
            stoi = {token: idx for idx, token in enumerate(stoi)}
        if not isinstance(itos, list):
            raise ValueError("itos must be a list of tokens")
        return stoi, itos
    except json.JSONDecodeError:
        with path.open("r", encoding="utf-8") as f:
            tokens = [line.strip() for line in f if line.strip()]
        stoi = {token: idx for idx, token in enumerate(tokens)}
        itos = tokens
        return stoi, itos


def decode(ids, itos, joiner: str = " ") -> str:
    tokens: List[str] = []
    vocab_size = len(itos)
    for idx in ids:
        if isinstance(idx, int):
            token_idx = idx
        else:
            token_idx = int(idx)
        if 0 <= token_idx < vocab_size:
            tokens.append(itos[token_idx])
        else:
            tokens.append("<UNK>")
    return joiner.join(tokens)
