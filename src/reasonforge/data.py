"""Tokenization, synthetic verifiable reasoning data, and HF streaming loaders.

Provides:
- ``ReasonForgeTokenizer``: Wraps a Hugging Face ``AutoTokenizer`` or falls back to
  a zero-download deterministic byte-level tokenizer for offline CPU runs. Always
  registers ReasonForge control/reasoning special tokens.
- ``SyntheticCodeLogicDataset``: Generates diverse, verifiable Python code,
  arithmetic, and boolean-logic reasoning traces formatted with
  ``<think>...</think><answer>...</answer>``. Supports both pretraining (full LM)
  and Stage-2 SFT (assistant-only loss masking).
- ``pack_sequences``: Document packing helper for Stage-1 pretraining.
- ``HFStreamingDataset``: Optional Hugging Face ``datasets`` streaming loader for
  real GPU runs (FineWeb-Edu, Python-Edu, StarCoder, OpenR1-Math, OpenThoughts).
"""

from __future__ import annotations

import logging
import random
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset, IterableDataset

logger = logging.getLogger(__name__)

# Canonical control & reasoning tokens shared across ReasonForge training/eval.
SPECIAL_TOKENS: Tuple[str, ...] = (
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|user|>",
    "<|assistant|>",
    "<|system|>",
    "<|end_turn|>",
    "<think>",
    "</think>",
    "<verify>",
    "<answer>",
    "</answer>",
    "<|code|>",
    "<|/code|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
)


class ReasonForgeTokenizer:
    """Unified tokenizer interface for ReasonForge.

    Uses a Hugging Face ``AutoTokenizer`` when ``name_or_path`` is provided and
    loadable, or a lightweight offline byte-level tokenizer otherwise (zero
    downloads, lossless UTF-8, deterministic special token IDs).
    """

    def __init__(
        self,
        name_or_path: Optional[str] = None,
        local_files_only: bool = False,
    ) -> None:
        self.special_tokens = list(SPECIAL_TOKENS)
        self._hf_tok: Any = None
        self.backend: str = "byte"

        if name_or_path is not None and name_or_path.lower() not in ("byte", "offline", "none"):
            try:
                from transformers import AutoTokenizer

                tok = AutoTokenizer.from_pretrained(name_or_path, local_files_only=local_files_only)
                added = tok.add_special_tokens(
                    {
                        "additional_special_tokens": [
                            t for t in self.special_tokens if t not in tok.get_vocab()
                        ]
                    }
                )
                if tok.pad_token is None:
                    if "<|pad|>" in tok.get_vocab():
                        tok.pad_token = "<|pad|>"
                    elif tok.eos_token is not None:
                        tok.pad_token = tok.eos_token
                if tok.bos_token is None and "<|bos|>" in tok.get_vocab():
                    tok.bos_token = "<|bos|>"
                if tok.eos_token is None and "<|eos|>" in tok.get_vocab():
                    tok.eos_token = "<|eos|>"
                self._hf_tok = tok
                self.backend = "hf"
                if added > 0:
                    logger.info("Added %d ReasonForge special tokens to %s", added, name_or_path)
            except Exception as exc:
                logger.warning(
                    "Falling back to offline byte-level tokenizer (failed to load %r: %s)",
                    name_or_path,
                    exc,
                )

        if self.backend == "byte":
            self._tok_to_id: Dict[str, int] = {tok: i for i, tok in enumerate(self.special_tokens)}
            self._id_to_tok: Dict[int, str] = {i: tok for i, tok in enumerate(self.special_tokens)}
            self._byte_offset: int = len(self.special_tokens)
            # Compile regex matching any special token literally before byte encoding.
            escaped = sorted((re.escape(t) for t in self.special_tokens), key=len, reverse=True)
            self._special_re = re.compile("(" + "|".join(escaped) + ")")

    @property
    def vocab_size(self) -> int:
        if self.backend == "hf":
            return len(self._hf_tok)
        return self._byte_offset + 256

    def token_to_id(self, token: str) -> int:
        if self.backend == "hf":
            tid = self._hf_tok.convert_tokens_to_ids(token)
            if tid is None or tid < 0:
                raise KeyError(f"Token {token!r} not in HF tokenizer vocab")
            return int(tid)
        if token in self._tok_to_id:
            return self._tok_to_id[token]
        raise KeyError(f"Token {token!r} not in byte tokenizer special tokens")

    @property
    def pad_token_id(self) -> int:
        if self.backend == "hf":
            return int(self._hf_tok.pad_token_id)
        return self._tok_to_id["<|pad|>"]

    @property
    def bos_token_id(self) -> int:
        if self.backend == "hf":
            return int(self._hf_tok.bos_token_id if self._hf_tok.bos_token_id is not None else self.token_to_id("<|bos|>"))
        return self._tok_to_id["<|bos|>"]

    @property
    def eos_token_id(self) -> int:
        if self.backend == "hf":
            return int(self._hf_tok.eos_token_id if self._hf_tok.eos_token_id is not None else self.token_to_id("<|eos|>"))
        return self._tok_to_id["<|eos|>"]

    @property
    def think_start_id(self) -> int:
        return self.token_to_id("<think>")

    @property
    def think_end_id(self) -> int:
        return self.token_to_id("</think>")

    @property
    def verify_id(self) -> int:
        return self.token_to_id("<verify>")

    @property
    def answer_start_id(self) -> int:
        return self.token_to_id("<answer>")

    @property
    def answer_end_id(self) -> int:
        return self.token_to_id("</answer>")

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        if self.backend == "hf":
            ids = list(self._hf_tok.encode(text, add_special_tokens=False))
        else:
            ids: List[int] = []
            for part in self._special_re.split(text):
                if not part:
                    continue
                if part in self._tok_to_id:
                    ids.append(self._tok_to_id[part])
                else:
                    ids.extend(self._byte_offset + b for b in part.encode("utf-8"))
        if add_bos:
            ids = [self.bos_token_id] + ids
        if add_eos:
            ids = ids + [self.eos_token_id]
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        if self.backend == "hf":
            return str(self._hf_tok.decode(list(ids), skip_special_tokens=skip_special_tokens))

        out_parts: List[str] = []
        byte_buf = bytearray()

        def flush_bytes() -> None:
            if byte_buf:
                out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in ids:
            tid_int = int(tid)
            if tid_int in self._id_to_tok:
                flush_bytes()
                if not skip_special_tokens:
                    out_parts.append(self._id_to_tok[tid_int])
            elif self._byte_offset <= tid_int < self._byte_offset + 256:
                byte_buf.append(tid_int - self._byte_offset)
        flush_bytes()
        return "".join(out_parts)

    def format_sft_example(
        self,
        prompt: str,
        thought: str,
        answer: str,
    ) -> Tuple[List[int], List[int]]:
        """Encode a prompt + ``<think>...</think><answer>...</answer>`` completion.

        Returns ``(input_ids, labels)`` where prompt tokens have label ``-100``
        (assistant-only loss masking).
        """
        prompt_text = f"<|user|>\n{prompt}\n<|end_turn|>\n<|assistant|>\n"
        completion_text = f"<think>\n{thought}\n</think>\n<answer>\n{answer}\n</answer><|eos|>"
        prompt_ids = [self.bos_token_id] + self.encode(prompt_text)
        completion_ids = self.encode(completion_text)
        input_ids = prompt_ids + completion_ids
        labels = [-100] * len(prompt_ids) + completion_ids
        return input_ids, labels

    def sync_config(self, config: Any) -> Any:
        """Optionally update special token IDs on a ``ReasonForgeConfig`` instance."""
        for attr, getter in (
            ("pad_token_id", lambda: self.pad_token_id),
            ("bos_token_id", lambda: self.bos_token_id),
            ("eos_token_id", lambda: self.eos_token_id),
            ("think_start_token", lambda: self.think_start_id),
            ("think_end_token", lambda: self.think_end_id),
            ("answer_start_token", lambda: self.answer_start_id),
            ("answer_end_token", lambda: self.answer_end_id),
        ):
            if hasattr(config, attr):
                setattr(config, attr, getter())
        return config


@dataclass
class VerifiableTask:
    """A single verifiable reasoning/coding task for SFT or GRPO RL."""

    task_id: str
    task_type: str  # "math" | "logic" | "code"
    prompt: str
    thought: str
    answer: str
    expected_answer: str
    test_code: Optional[str] = None


def _gen_arithmetic_task(rng: random.Random, idx: int) -> VerifiableTask:
    kind = rng.choice(["two_step", "linear", "mod_pow", "sum_range"])
    if kind == "two_step":
        a, b, c = rng.randint(5, 60), rng.randint(2, 25), rng.randint(2, 12)
        op1 = rng.choice(["+", "-", "*"])
        if op1 == "+":
            mid = a + b
            s1 = f"{a} + {b} = {mid}"
        elif op1 == "-":
            mid = a - b
            s1 = f"{a} - {b} = {mid}"
        else:
            a, b = rng.randint(3, 19), rng.randint(2, 12)
            mid = a * b
            s1 = f"{a} * {b} = {mid}"
        op2 = rng.choice(["+", "-"])
        if op2 == "+":
            ans = mid + c
            s2 = f"{mid} + {c} = {ans}"
        else:
            ans = mid - c
            s2 = f"{mid} - {c} = {ans}"
        prompt = f"Compute ({a} {op1} {b}) {op2} {c}. Show reasoning and give the final integer."
        thought = f"Step 1: Evaluate the parentheses: {s1}.\nStep 2: Apply the remaining operation: {s2}."
    elif kind == "linear":
        x = rng.randint(-15, 25)
        a = rng.randint(2, 12)
        b = rng.randint(-20, 30)
        rhs = a * x + b
        ans = x
        sign = "+" if b >= 0 else "-"
        prompt = f"Solve for x: {a}x {sign} {abs(b)} = {rhs}"
        thought = (
            f"Subtract {b} from both sides: {a}x = {rhs} - ({b}) = {rhs - b}.\n"
            f"Divide by {a}: x = {rhs - b} / {a} = {ans}."
        )
    elif kind == "mod_pow":
        base = rng.randint(2, 9)
        exp = rng.randint(2, 4)
        mod = rng.randint(3, 11)
        val = base ** exp
        ans = val % mod
        prompt = f"What is {base}^{exp} mod {mod}?"
        thought = f"Compute {base}^{exp} = {val}.\nThen take remainder modulo {mod}: {val} mod {mod} = {ans}."
    else:
        start = rng.randint(1, 10)
        end = start + rng.randint(3, 10)
        nums = list(range(start, end + 1))
        ans = sum(nums)
        prompt = f"Find the sum of all integers from {start} to {end} inclusive."
        thought = (
            f"Count n = {end} - {start} + 1 = {len(nums)}.\n"
            f"Use arithmetic series formula: n * (first + last) / 2 = {len(nums)} * ({start} + {end}) / 2 = {ans}."
        )

    return VerifiableTask(
        task_id=f"math_{idx}",
        task_type="math",
        prompt=prompt,
        thought=thought,
        answer=str(ans),
        expected_answer=str(ans),
    )


def _gen_logic_task(rng: random.Random, idx: int) -> VerifiableTask:
    kind = rng.choice(["bool_expr", "bitwise", "parity", "implies"])
    if kind == "bool_expr":
        p, q, r = rng.choice([True, False]), rng.choice([True, False]), rng.choice([True, False])
        sub = p and (not q)
        ans = sub or r
        prompt = f"Evaluate the boolean expression: ({p} and (not {q})) or {r}. Reply with True or False."
        thought = (
            f"Step 1: not {q} is {not q}.\n"
            f"Step 2: {p} and {not q} is {sub}.\n"
            f"Step 3: {sub} or {r} is {ans}."
        )
        ans_str = str(ans)
    elif kind == "bitwise":
        a, b = rng.randint(1, 31), rng.randint(1, 31)
        op = rng.choice(["&", "|", "^"])
        if op == "&":
            ans = a & b
        elif op == "|":
            ans = a | b
        else:
            ans = a ^ b
        prompt = f"Compute the bitwise operation {a} {op} {b} in decimal."
        thought = (
            f"Convert to binary: {a} = {bin(a)}, {b} = {bin(b)}.\n"
            f"Apply '{op}': {bin(a)} {op} {bin(b)} = {bin(ans)} = {ans}."
        )
        ans_str = str(ans)
    elif kind == "parity":
        xs = [rng.randint(1, 20) for _ in range(rng.randint(3, 5))]
        total = sum(xs)
        ans_str = "even" if total % 2 == 0 else "odd"
        prompt = f"Is the sum of {xs} even or odd? Answer with 'even' or 'odd'."
        thought = (
            f"Sum the elements: {' + '.join(map(str, xs))} = {total}.\n"
            f"Since {total} % 2 == {total % 2}, the sum is {ans_str}."
        )
    else:
        a, b = rng.choice([True, False]), rng.choice([True, False])
        ans = (not a) or b
        prompt = f"If A = {a} and B = {b}, what is the truth value of (A implies B)?"
        thought = (
            f"By definition, (A implies B) is equivalent to (not A) or B.\n"
            f"(not {a}) or {b} = {not a} or {b} = {ans}."
        )
        ans_str = str(ans)

    return VerifiableTask(
        task_id=f"logic_{idx}",
        task_type="logic",
        prompt=prompt,
        thought=thought,
        answer=ans_str,
        expected_answer=ans_str,
    )


_CODE_TEMPLATES: Tuple[Dict[str, str], ...] = (
    {
        "prompt": "Write a Python function `add_even(nums)` that returns the sum of all even integers in `nums`.",
        "thought": "Iterate over `nums`, keep values where `x % 2 == 0`, and sum them.",
        "answer": "def add_even(nums):\n    return sum(x for x in nums if x % 2 == 0)",
        "test": "assert add_even([1, 2, 3, 4]) == 6\nassert add_even([1, 3, 5]) == 0\nassert add_even([]) == 0",
    },
    {
        "prompt": "Write a Python function `is_palindrome(s)` that returns True if string `s` reads the same forwards and backwards (case-insensitive).",
        "thought": "Lowercase the string and compare it to its reverse `s[::-1]`.",
        "answer": "def is_palindrome(s):\n    s = s.lower()\n    return s == s[::-1]",
        "test": "assert is_palindrome('Racecar') is True\nassert is_palindrome('hello') is False\nassert is_palindrome('') is True",
    },
    {
        "prompt": "Write a Python function `factorial(n)` that returns n! for non-negative integer `n`.",
        "thought": "Use an iterative loop from 2 to n multiplying an accumulator initialized to 1.",
        "answer": "def factorial(n):\n    res = 1\n    for i in range(2, n + 1):\n        res *= i\n    return res",
        "test": "assert factorial(0) == 1\nassert factorial(1) == 1\nassert factorial(5) == 120",
    },
    {
        "prompt": "Write a Python function `max_diff(nums)` returning the maximum minus minimum value, or 0 if `nums` is empty.",
        "thought": "Guard against empty lists, then compute `max(nums) - min(nums)`.",
        "answer": "def max_diff(nums):\n    if not nums:\n        return 0\n    return max(nums) - min(nums)",
        "test": "assert max_diff([3, 1, 9, 4]) == 8\nassert max_diff([7]) == 0\nassert max_diff([]) == 0",
    },
    {
        "prompt": "Write a Python function `count_vowels(s)` returning the number of vowels (a, e, i, o, u, case-insensitive) in `s`.",
        "thought": "Define vowel set `aeiou` and count matching lowercased characters.",
        "answer": "def count_vowels(s):\n    vowels = set('aeiou')\n    return sum(1 for ch in s.lower() if ch in vowels)",
        "test": "assert count_vowels('ReasonForge') == 5\nassert count_vowels('xyz') == 0\nassert count_vowels('AEIOU') == 5",
    },
    {
        "prompt": "Write a Python function `gcd(a, b)` using the Euclidean algorithm.",
        "thought": "Repeatedly replace `(a, b)` with `(b, a % b)` until `b == 0`, then return `abs(a)`.",
        "answer": "def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return abs(a)",
        "test": "assert gcd(12, 18) == 6\nassert gcd(7, 13) == 1\nassert gcd(0, 5) == 5",
    },
    {
        "prompt": "Write a Python function `flatten_once(nested)` that flattens a list of lists by one level.",
        "thought": "Use a nested list comprehension iterating over each sublist and then each item.",
        "answer": "def flatten_once(nested):\n    return [item for sub in nested for item in sub]",
        "test": "assert flatten_once([[1, 2], [3], [], [4, 5]]) == [1, 2, 3, 4, 5]\nassert flatten_once([]) == []",
    },
    {
        "prompt": "Write a Python function `reverse_words(s)` that reverses the order of whitespace-separated words in `s`.",
        "thought": "Split on whitespace, reverse the list of words, and join with a single space.",
        "answer": "def reverse_words(s):\n    return ' '.join(s.split()[::-1])",
        "test": "assert reverse_words('hello world') == 'world hello'\nassert reverse_words('  a  b c ') == 'c b a'",
    },
)


def _gen_code_task(rng: random.Random, idx: int) -> VerifiableTask:
    tpl = rng.choice(_CODE_TEMPLATES)
    return VerifiableTask(
        task_id=f"code_{idx}",
        task_type="code",
        prompt=tpl["prompt"],
        thought=tpl["thought"],
        answer=tpl["answer"],
        expected_answer=tpl["answer"],
        test_code=tpl["test"],
    )


def generate_verifiable_tasks(
    num_tasks: int = 256,
    seed: int = 42,
    weights: Tuple[float, float, float] = (0.4, 0.3, 0.3),
) -> List[VerifiableTask]:
    """Generate a deterministic list of verifiable (math, logic, code) tasks."""
    rng = random.Random(seed)
    generators = [_gen_arithmetic_task, _gen_logic_task, _gen_code_task]
    tasks: List[VerifiableTask] = []
    for i in range(num_tasks):
        gen = rng.choices(generators, weights=weights, k=1)[0]
        tasks.append(gen(rng, i))
    return tasks


def pack_sequences(
    token_lists: Sequence[Sequence[int]],
    seq_len: int,
    eos_token_id: int,
    pad_token_id: int,
    drop_last: bool = False,
) -> List[List[int]]:
    """Pack variable-length token sequences into fixed-length chunks."""
    buffer: List[int] = []
    packed: List[List[int]] = []
    for toks in token_lists:
        buffer.extend(toks)
        if not toks or toks[-1] != eos_token_id:
            buffer.append(eos_token_id)
        while len(buffer) >= seq_len:
            packed.append(buffer[:seq_len])
            buffer = buffer[seq_len:]
    if buffer and not drop_last:
        pad_len = seq_len - len(buffer)
        packed.append(buffer + [pad_token_id] * pad_len)
    return packed


class SyntheticCodeLogicDataset(Dataset):
    """Offline synthetic dataset of Python code, arithmetic, and logic traces.

    Supports:
    - ``mode="pretrain"``: packs full ``prompt + <think>...</think><answer>...</answer>``
      documents into fixed ``seq_len`` windows for next-token LM pretraining.
    - ``mode="sft"``: keeps one task per example with assistant-only loss masking
      (prompt tokens receive label ``-100``).
    """

    def __init__(
        self,
        tokenizer: ReasonForgeTokenizer,
        seq_len: int = 256,
        num_samples: int = 512,
        mode: str = "pretrain",
        seed: int = 42,
    ) -> None:
        super().__init__()
        if mode not in ("pretrain", "sft"):
            raise ValueError(f"mode must be 'pretrain' or 'sft', got {mode!r}")
        self.tokenizer = tokenizer
        self.seq_len = int(seq_len)
        self.mode = mode
        self.seed = int(seed)
        self.tasks: List[VerifiableTask] = generate_verifiable_tasks(num_tasks=num_samples, seed=seed)

        self._items: List[Tuple[List[int], List[int]]] = []
        if mode == "pretrain":
            docs = [
                tokenizer.encode(
                    f"Problem: {t.prompt}\n<think>\n{t.thought}\n</think>\n<answer>\n{t.answer}\n</answer>",
                    add_bos=True,
                    add_eos=True,
                )
                for t in self.tasks
            ]
            # Repeat if needed so we always expose at least num_samples packed chunks.
            chunks = pack_sequences(
                docs,
                seq_len=self.seq_len,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
            while len(chunks) < max(1, min(num_samples, 32)):
                chunks.extend(chunks)
            for chunk in chunks:
                labels = [
                    tok if tok != tokenizer.pad_token_id else -100
                    for tok in chunk
                ]
                self._items.append((chunk, labels))
        else:
            pad_id = tokenizer.pad_token_id
            for t in self.tasks:
                inp, lab = tokenizer.format_sft_example(t.prompt, t.thought, t.answer)
                if len(inp) > self.seq_len:
                    inp = inp[: self.seq_len]
                    lab = lab[: self.seq_len]
                elif len(inp) < self.seq_len:
                    pad_n = self.seq_len - len(inp)
                    inp = inp + [pad_id] * pad_n
                    lab = lab + [-100] * pad_n
                self._items.append((inp, lab))

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        inp, lab = self._items[idx]
        return {
            "input_ids": torch.tensor(inp, dtype=torch.long),
            "labels": torch.tensor(lab, dtype=torch.long),
        }


# Default Hugging Face Stage-1 pretraining mix aligned with ARCHITECTURE_DECISION.md.
DEFAULT_HF_PRETRAIN_MIX: List[Dict[str, Any]] = [
    {"name": "HuggingFaceFW/fineweb-edu", "config": "sample-10BT", "field": "text", "weight": 0.40},
    {"name": "HuggingFaceTB/smollm-corpus", "config": "python-edu", "field": "text", "weight": 0.35},
    {"name": "HuggingFaceTB/finemath", "config": "finemath-4plus", "field": "text", "weight": 0.15},
    {"name": "open-thoughts/OpenThoughts-114k", "config": None, "field": "conversations", "weight": 0.10},
]


class HFStreamingDataset(IterableDataset):
    """Optional Hugging Face streaming dataset with weighted mixing & sequence packing."""

    def __init__(
        self,
        tokenizer: ReasonForgeTokenizer,
        seq_len: int = 2048,
        sources: Optional[List[Dict[str, Any]]] = None,
        split: str = "train",
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.seq_len = int(seq_len)
        self.sources = sources or list(DEFAULT_HF_PRETRAIN_MIX)
        self.split = split
        self.seed = int(seed)

    def _extract_text(self, row: Dict[str, Any], field: str) -> str:
        val = row.get(field)
        if isinstance(val, str):
            return val
        if isinstance(val, list):
            parts = []
            for item in val:
                if isinstance(item, dict):
                    parts.append(str(item.get("value") or item.get("content") or ""))
                else:
                    parts.append(str(item))
            return "\n".join(p for p in parts if p)
        return str(row.get("text", ""))

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                "HFStreamingDataset requires the `datasets` package. "
                "Install it with `pip install datasets` or use --data-source synthetic."
            ) from exc

        rng = random.Random(self.seed)
        iterators: List[Tuple[Iterator[Any], str, float]] = []
        weights: List[float] = []

        for src in self.sources:
            ds = load_dataset(
                src["name"],
                src.get("config"),
                split=self.split,
                streaming=True,
            )
            iterators.append((iter(ds), src.get("field", "text"), float(src.get("weight", 1.0))))
            weights.append(float(src.get("weight", 1.0)))

        eos_id = self.tokenizer.eos_token_id
        buffer: List[int] = []
        indices = list(range(len(iterators)))

        while True:
            idx = rng.choices(indices, weights=weights, k=1)[0]
            it, field, _ = iterators[idx]
            try:
                row = next(it)
            except StopIteration:
                src = self.sources[idx]
                ds = load_dataset(
                    src["name"],
                    src.get("config"),
                    split=self.split,
                    streaming=True,
                )
                it = iter(ds)
                iterators[idx] = (it, field, weights[idx])
                row = next(it)

            text = self._extract_text(row, field)
            if not text:
                continue
            tokens = self.tokenizer.encode(text, add_bos=False, add_eos=True)
            buffer.extend(tokens)
            if buffer[-1] != eos_id:
                buffer.append(eos_id)

            while len(buffer) >= self.seq_len:
                chunk = buffer[: self.seq_len]
                buffer = buffer[self.seq_len :]
                t = torch.tensor(chunk, dtype=torch.long)
                yield {"input_ids": t, "labels": t.clone()}
