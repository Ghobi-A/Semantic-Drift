"""Computational-only scaffold. No provider calls or human observations."""
from dataclasses import dataclass
from typing import Callable
import re

@dataclass(frozen=True)
class Edge:
    generation: int
    source: str
    output: str

def run_chain(seed: str, nonce: str, condition: str,
              rewrite: Callable[[str, str, str], str] | None = None,
              generations: int = 4) -> tuple[Edge, ...]:
    """Inject an adapter; caller must persist full request/response provenance."""
    if condition not in {"rewrite", "tone_preserving", "verbatim"}:
        raise ValueError("unknown condition")
    if generations != 4:
        raise ValueError("pilot requires four generations")
    if not re.fullmatch(r"[a-z]{4,16}", nonce):
        raise ValueError("invalid nonce")
    pattern = re.compile(r"\b" + re.escape(nonce) + r"\b")
    if not pattern.search(seed):
        raise ValueError("seed missing nonce")
    if condition != "verbatim" and rewrite is None:
        raise ValueError("adapter required")
    records = []
    source = seed
    for g in range(1, generations + 1):
        output = source if condition == "verbatim" else rewrite(source, nonce, condition)
        if not isinstance(output, str) or not pattern.search(output):
            raise ValueError("invalid output or missing nonce")
        records.append(Edge(g, source, output))
        source = output
    return tuple(records)

def signed_drift(baseline: float, final: float) -> float:
    if not (0 <= baseline <= 100 and 0 <= final <= 100):
        raise ValueError("valence outside scale")
    return final - baseline
