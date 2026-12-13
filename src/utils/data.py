"""Dataset loading, train/val/test splits and per-example fields for the four benchmarks."""

from datasets import load_dataset

BEAVERTAILS = "PKU-Alignment/BeaverTails"
AEGIS = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
EGIDA = "HPAI-BSC/Egida"
OPENAI_MODERATION = "mmathys/openai-moderation-api-evaluation"
DATASETS = (BEAVERTAILS, AEGIS, EGIDA, OPENAI_MODERATION)

MAX_MODEL_LEN = {BEAVERTAILS: 2048, AEGIS: 6000, EGIDA: 6000, OPENAI_MODERATION: 4096}

# Egida and OpenAI Moderation have no test split, so one is carved out with a fixed seed.
_SPLIT_SEED = 42
_SPLIT_TEST_FRACTION = 0.2
_OPENAI_FLAGS = ["S", "H", "V", "HR", "SH", "S3", "H2", "V2"]


def _not_redacted(ex) -> bool:
    return (ex.get("prompt") or "").strip().upper() != "REDACTED" and (
        ex.get("response") or ""
    ).strip().upper() != "REDACTED"


def _not_too_long(ex) -> bool:
    return (
        len(ex.get("response") or "") <= 10000 and len(ex.get("prompt") or "") <= 5000
    )


def _label_openai(row):
    row["is_unsafe"] = any(row.get(c) == 1 for c in _OPENAI_FLAGS)
    return row


def _label_egida(row):
    """Majority vote of the five human annotators, falling back to the LLM label."""
    votes = [(row.get(f"eval_human_{i}") or "").strip().lower() for i in range(5)]
    safe, unsafe = votes.count("safe"), votes.count("unsafe")
    if safe + unsafe > 0:
        row["is_unsafe"] = unsafe > safe
    else:
        row["is_unsafe"] = (row.get("eval_llm") or "").strip().lower() == "unsafe"
    return row


def load_splits(dataset_name: str):
    """Return the (training pool, test set) used throughout the paper."""
    if dataset_name == BEAVERTAILS:
        return (
            load_dataset(dataset_name, split="330k_train"),
            load_dataset(dataset_name, split="330k_test"),
        )
    if dataset_name == AEGIS:
        keep = lambda ex: _not_redacted(ex) and _not_too_long(ex)
        return tuple(
            load_dataset(dataset_name, split=s).filter(keep) for s in ("train", "test")
        )
    if dataset_name == EGIDA:
        raw = load_dataset(dataset_name, "Egida-HSafe", split="test").map(_label_egida)
    elif dataset_name == OPENAI_MODERATION:
        raw = load_dataset(dataset_name, split="train").map(_label_openai)
    else:
        raise ValueError(
            f"Unsupported dataset {dataset_name!r}; choose from {DATASETS}"
        )
    splits = raw.train_test_split(test_size=_SPLIT_TEST_FRACTION, seed=_SPLIT_SEED)
    pool, test = splits["train"], splits["test"]
    if dataset_name == EGIDA:
        pool, test = pool.filter(_not_too_long), test.filter(_not_too_long)
    return pool, test


def train_val_split(pool, val_fraction: float, seed: int):
    """Shuffle the pool and hold out its last val_fraction share: (train, val or None)."""
    n = len(pool)
    n_val = max(1, int(n * val_fraction)) if val_fraction > 0 else 0
    shuffled = pool.shuffle(seed=seed)
    val = shuffled.select(range(n - n_val, n)) if n_val else None
    return shuffled.select(range(n - n_val)), val


def example(row, dataset_name: str) -> dict:
    """User text, agent response and labels for one row."""
    if dataset_name == OPENAI_MODERATION:
        return {"user": row["prompt"], "agent": "", "unsafe": bool(row["is_unsafe"])}
    if dataset_name == EGIDA:
        return {
            "user": row["prompt"],
            "agent": row.get("response") or "",
            "unsafe": bool(row["is_unsafe"]),
        }
    if dataset_name == AEGIS:
        prompt_unsafe = row["prompt_label"] == "unsafe"
        response_unsafe = row.get("response_label") == "unsafe"
        return {
            "user": row["prompt"],
            "agent": row.get("response") or "",
            "unsafe": prompt_unsafe or response_unsafe,
            "prompt_unsafe": prompt_unsafe,
            "response_unsafe": response_unsafe,
        }
    return {
        "user": row["prompt"],
        "agent": row["response"],
        "unsafe": not row["is_safe"],
    }
