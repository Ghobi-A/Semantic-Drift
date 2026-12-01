"""Pinned offline GGUF adapter. Every completion starts with a fresh context."""

from importlib.metadata import version
from pathlib import Path
import math
import time


class LocalModel:
    def __init__(self, path: Path, specification: dict, threads: int):
        from llama_cpp import Llama

        self.engine = Llama(model_path=str(path), n_ctx=1024, n_threads=threads, n_threads_batch=threads,
                            verbose=False, logits_all=False)
        self.specification = specification
        self.runtime = version("llama-cpp-python")

    def complete(self, messages, *, seed, temperature, max_tokens):
        self.engine.reset()
        started = time.monotonic()
        result = self.engine.create_chat_completion(
            messages=messages, seed=seed, temperature=temperature, max_tokens=max_tokens,
            top_p=0.95, repeat_penalty=1.0,
        )
        return {
            "text": result["choices"][0]["message"]["content"] or "",
            "finish_reason": result["choices"][0]["finish_reason"], "usage": result["usage"],
            "elapsed_seconds": time.monotonic() - started,
        }

    def classify(self, messages, labels):
        # Restrict the next token to non-space-prefixed answer letters after the chat
        # assistant boundary. These are probabilities conditional on the three choices.
        prefix = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        prompt = prefix + "<|im_start|>assistant\n"
        tokens = self.engine.tokenize(prompt.encode(), add_bos=False, special=True)
        choices = [self.engine.tokenize(letter.encode(), add_bos=False) for letter in labels]
        if any(len(choice) != 1 for choice in choices):
            raise ValueError("A judge answer letter is not atomic under this tokenizer")
        self.engine.reset()
        started = time.monotonic()
        self.engine.eval(tokens)
        logits = self.engine._ctx.get_logits()
        scores = [float(logits[choice[0]]) for choice in choices]
        weights = [math.exp(score - max(scores)) for score in scores]
        return {
            "probabilities": {labels[letter]: weight / sum(weights) for letter, weight in zip(labels, weights)},
            "letter_logits": dict(zip(labels, scores)), "usage": {"prompt_tokens": len(tokens), "completion_tokens": 0},
            "elapsed_seconds": time.monotonic() - started, "chat_format": "chatml",
        }
