"""Curated executable Python, math, and symbolic logic evaluation suite for ReasonForge.

Provides:
- Self-contained evaluation tasks across easy/medium/hard difficulties
- Safe extraction helpers: ``extract_code``, ``extract_answer``, ``check_format_compliance``
- Timeout-bounded subprocess test runner: ``run_python_tests``
- Unified evaluator: ``evaluate_completion``
- Unbiased HumanEval estimator: ``compute_pass_at_k``
- Deterministic held-out code + math + logic validation texts for perplexity benchmarking
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EvalTask:
    """Single evaluation task for code execution, math, or symbolic logic."""

    task_id: str
    category: str  # "code" | "math" | "logic"
    difficulty: str  # "easy" | "medium" | "hard"
    prompt: str
    expected_answer: str | None = None
    test_code: str | None = None
    entry_point: str | None = None
    description: str = ""


# ---------------------------------------------------------------------------
# Curated Task Suite (21 tasks: 7 code, 7 math, 7 logic)
# ---------------------------------------------------------------------------

EVAL_TASKS: list[EvalTask] = [
    # --- Code (7) ---
    EvalTask(
        task_id="code_fizzbuzz_sum",
        category="code",
        difficulty="easy",
        entry_point="fizzbuzz_sum",
        description="Sum of positive integers below n divisible by 3 or 5.",
        prompt=(
            "Write a Python function `fizzbuzz_sum(n: int) -> int` that returns the sum "
            "of all non-negative integers strictly less than `n` that are divisible by 3 or 5. "
            "Return 0 if `n <= 0`."
        ),
        test_code=textwrap.dedent(
            """
            assert fizzbuzz_sum(0) == 0
            assert fizzbuzz_sum(-5) == 0
            assert fizzbuzz_sum(10) == 23
            assert fizzbuzz_sum(20) == 78
            assert fizzbuzz_sum(100) == 2318
            assert fizzbuzz_sum(1000) == 233168
            """
        ).strip(),
    ),
    EvalTask(
        task_id="code_is_palindrome",
        category="code",
        difficulty="easy",
        entry_point="is_palindrome",
        description="Alphanumeric case-insensitive palindrome check.",
        prompt=(
            "Write a Python function `is_palindrome(s: str) -> bool` that returns True if `s` "
            "is a palindrome when considering only alphanumeric characters and ignoring case."
        ),
        test_code=textwrap.dedent(
            """
            assert is_palindrome("") is True
            assert is_palindrome("A man, a plan, a canal: Panama") is True
            assert is_palindrome("race a car") is False
            assert is_palindrome("0P") is False
            assert is_palindrome("12321") is True
            assert is_palindrome("No 'x' in Nixon") is True
            """
        ).strip(),
    ),
    EvalTask(
        task_id="code_two_sum",
        category="code",
        difficulty="easy",
        entry_point="two_sum",
        description="Return sorted pair of indices whose values sum to target.",
        prompt=(
            "Write a Python function `two_sum(nums: list[int], target: int) -> list[int]` "
            "that returns the two distinct indices `[i, j]` with `i < j` such that "
            "`nums[i] + nums[j] == target`. Assume exactly one solution exists."
        ),
        test_code=textwrap.dedent(
            """
            assert two_sum([2, 7, 11, 15], 9) == [0, 1]
            assert two_sum([3, 2, 4], 6) == [1, 2]
            assert two_sum([3, 3], 6) == [0, 1]
            assert two_sum([-3, 4, 3, 90], 0) == [0, 2]
            """
        ).strip(),
    ),
    EvalTask(
        task_id="code_balanced_parens",
        category="code",
        difficulty="medium",
        entry_point="is_balanced",
        description="Check balanced (), [], {} brackets.",
        prompt=(
            "Write a Python function `is_balanced(s: str) -> bool` that checks whether "
            "all brackets `()`, `[]`, and `{}` in `s` are properly nested and balanced. "
            "Ignore non-bracket characters."
        ),
        test_code=textwrap.dedent(
            """
            assert is_balanced("") is True
            assert is_balanced("()[]{}") is True
            assert is_balanced("([{}])") is True
            assert is_balanced("([)]") is False
            assert is_balanced("((()") is False
            assert is_balanced("a+(b*[c-{d/e}])") is True
            assert is_balanced("}") is False
            """
        ).strip(),
    ),
    EvalTask(
        task_id="code_merge_intervals",
        category="code",
        difficulty="medium",
        entry_point="merge_intervals",
        description="Merge overlapping closed intervals.",
        prompt=(
            "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` "
            "that merges all overlapping intervals (including touching endpoints like `[1,4]` and `[4,5]`) "
            "and returns them sorted by start."
        ),
        test_code=textwrap.dedent(
            """
            assert merge_intervals([]) == []
            assert merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]
            assert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]
            assert merge_intervals([[5, 7], [1, 3], [2, 6]]) == [[1, 7]]
            assert merge_intervals([[2, 3], [2, 2], [3, 3], [1, 3]]) == [[1, 3]]
            """
        ).strip(),
    ),
    EvalTask(
        task_id="code_lis",
        category="code",
        difficulty="medium",
        entry_point="lis_length",
        description="Length of longest strictly increasing subsequence.",
        prompt=(
            "Write a Python function `lis_length(nums: list[int]) -> int` that returns the "
            "length of the longest strictly increasing subsequence in `nums`."
        ),
        test_code=textwrap.dedent(
            """
            assert lis_length([]) == 0
            assert lis_length([10, 9, 2, 5, 3, 7, 101, 18]) == 4
            assert lis_length([0, 1, 0, 3, 2, 3]) == 4
            assert lis_length([7, 7, 7, 7]) == 1
            assert lis_length([5, 4, 3, 2, 1]) == 1
            assert lis_length([1, 2, 3, 4, 5]) == 5
            """
        ).strip(),
    ),
    EvalTask(
        task_id="code_eval_rpn",
        category="code",
        difficulty="hard",
        entry_point="eval_rpn",
        description="Evaluate Reverse Polish Notation with truncation toward zero.",
        prompt=(
            "Write a Python function `eval_rpn(tokens: list[str]) -> int` that evaluates "
            "an arithmetic expression in Reverse Polish Notation supporting `+`, `-`, `*`, `/` "
            "where division truncates toward zero."
        ),
        test_code=textwrap.dedent(
            """
            assert eval_rpn(["2", "1", "+", "3", "*"]) == 9
            assert eval_rpn(["4", "13", "5", "/", "+"]) == 6
            assert eval_rpn(["10", "6", "9", "3", "+", "-11", "*", "/", "*", "17", "+", "5", "+"]) == 22
            assert eval_rpn(["-7", "3", "/"]) == -2
            assert eval_rpn(["42"]) == 42
            """
        ).strip(),
    ),
    # --- Math (7) ---
    EvalTask(
        task_id="math_linear_eq",
        category="math",
        difficulty="easy",
        expected_answer="7",
        description="Solve a single-variable linear equation.",
        prompt="Solve for x: 3x + 7 = 28. Give only the final number inside <answer>...</answer>.",
    ),
    EvalTask(
        task_id="math_arith_series",
        category="math",
        difficulty="easy",
        expected_answer="625",
        description="Sum of the first 25 positive odd integers.",
        prompt="What is the sum of the first 25 positive odd integers (1 + 3 + 5 + ... + 49)?",
    ),
    EvalTask(
        task_id="math_modular_pow",
        category="math",
        difficulty="medium",
        expected_answer="10",
        description="Modular exponentiation.",
        prompt="Compute (7^5) mod 11. Give only the integer result.",
    ),
    EvalTask(
        task_id="math_gcd_lcm",
        category="math",
        difficulty="medium",
        expected_answer="78",
        description="Combine LCM and GCD of two integers.",
        prompt="What is lcm(18, 24) + gcd(18, 24)? Give only the integer result.",
    ),
    EvalTask(
        task_id="math_combinatorics",
        category="math",
        difficulty="medium",
        expected_answer="46",
        description="Difference of binomial coefficients.",
        prompt="Compute C(8, 3) - C(5, 2), where C(n, k) is the binomial coefficient. Give only the integer result.",
    ),
    EvalTask(
        task_id="math_recurrence",
        category="math",
        difficulty="hard",
        expected_answer="169",
        description="Evaluate a 2nd-order linear recurrence at n=6.",
        prompt=(
            "A sequence is defined by a_0 = 1, a_1 = 2, and a_n = 2 * a_{n-1} + a_{n-2} for n >= 2. "
            "What is a_6? Give only the integer result."
        ),
    ),
    EvalTask(
        task_id="math_diophantine_count",
        category="math",
        difficulty="hard",
        expected_answer="4",
        description="Count positive integer solutions to a linear Diophantine equation.",
        prompt=(
            "How many pairs of strictly positive integers (x, y) satisfy 2x + 3y = 30? "
            "Give only the integer count."
        ),
    ),
    # --- Logic (7) ---
    EvalTask(
        task_id="logic_prop_eval",
        category="logic",
        difficulty="easy",
        expected_answer="True",
        description="Evaluate a propositional logic expression.",
        prompt=(
            "Evaluate the boolean expression: ((True and False) or (not False and True)). "
            "Answer with True or False."
        ),
    ),
    EvalTask(
        task_id="logic_modus_tollens",
        category="logic",
        difficulty="easy",
        expected_answer="False",
        description="Apply modus tollens.",
        prompt=(
            "Premises: (1) If the server is healthy, then all tests pass. "
            "(2) Not all tests pass. "
            "Is the statement 'The server is healthy' True or False? Answer with True or False."
        ),
    ),
    EvalTask(
        task_id="logic_xor_chain",
        category="logic",
        difficulty="medium",
        expected_answer="0",
        description="Evaluate a multi-term XOR expression.",
        prompt="Evaluate the bitwise XOR expression: (1 ^ 0) ^ (1 ^ 1) ^ 1. Answer with 0 or 1.",
    ),
    EvalTask(
        task_id="logic_order_puzzle",
        category="logic",
        difficulty="medium",
        expected_answer="B",
        description="Linear ordering deduction with 4 elements.",
        prompt=(
            "Four tasks A, B, C, D run in order (1st to 4th): "
            "A runs before B; C runs immediately after B; D runs before A. "
            "Which task runs 3rd? Answer with a single letter."
        ),
    ),
    EvalTask(
        task_id="logic_knights_knaves",
        category="logic",
        difficulty="medium",
        expected_answer="knave",
        description="Classic 2-person knight/knave puzzle.",
        prompt=(
            "On an island, knights always tell the truth and knaves always lie. "
            "Alice says: 'At least one of us is a knave.' "
            "Bob says nothing. What is Bob? Answer with 'knight' or 'knave'."
        ),
    ),
    EvalTask(
        task_id="logic_sat_count",
        category="logic",
        difficulty="hard",
        expected_answer="2",
        description="Count satisfying assignments of a 3-SAT-like formula.",
        prompt=(
            "How many truth assignments to (A, B, C) satisfy the formula "
            "(A or B) and (not A or C) and (not B or not C)? "
            "Give only the integer count."
        ),
    ),
    EvalTask(
        task_id="logic_syllogism_truth",
        category="logic",
        difficulty="hard",
        expected_answer="False",
        description="Multi-step implication chain with negation.",
        prompt=(
            "Given: P -> Q, Q -> R, R -> not S, and S is True. "
            "Is P True or False? Answer with True or False."
        ),
    ),
]


def get_eval_tasks(
    categories: list[str] | None = None,
    difficulties: list[str] | None = None,
    limit: int | None = None,
) -> list[EvalTask]:
    """Return filtered evaluation tasks."""
    tasks = list(EVAL_TASKS)
    if categories:
        cat_set = {c.lower() for c in categories}
        tasks = [t for t in tasks if t.category.lower() in cat_set]
    if difficulties:
        diff_set = {d.lower() for d in difficulties}
        tasks = [t for t in tasks if t.difficulty.lower() in diff_set]
    if limit is not None and limit > 0:
        tasks = tasks[:limit]
    return tasks


# ---------------------------------------------------------------------------
# Held-out deterministic validation corpus (for PPL / NLL benchmarking)
# ---------------------------------------------------------------------------

VALIDATION_TEXTS: list[str] = [
    textwrap.dedent(
        """
        def binary_search(arr: list[int], target: int) -> int:
            lo, hi = 0, len(arr) - 1
            while lo <= hi:
                mid = lo + (hi - lo) // 2
                if arr[mid] == target:
                    return mid
                elif arr[mid] < target:
                    lo = mid + 1
                else:
                    hi = mid - 1
            return -1
        """
    ).strip(),
    textwrap.dedent(
        """
        def topological_sort(n: int, edges: list[tuple[int, int]]) -> list[int]:
            adj = [[] for _ in range(n)]
            indeg = [0] * n
            for u, v in edges:
                adj[u].append(v)
                indeg[v] += 1
            queue = [i for i in range(n) if indeg[i] == 0]
            order = []
            while queue:
                node = queue.pop(0)
                order.append(node)
                for nxt in adj[node]:
                    indeg[nxt] -= 1
                    if indeg[nxt] == 0:
                        queue.append(nxt)
            return order if len(order) == n else []
        """
    ).strip(),
    textwrap.dedent(
        """
        <think>
        To solve 4x - 5 = 19, add 5 to both sides to get 4x = 24.
        Then divide both sides by 4 to obtain x = 6.
        Checking: 4 * 6 - 5 = 24 - 5 = 19. Correct.
        </think>
        <answer>6</answer>
        """
    ).strip(),
    textwrap.dedent(
        """
        <think>
        We are given: if A then B, if B then C, and C is false.
        By modus tollens on (B -> C) and (not C), we infer not B.
        By modus tollens on (A -> B) and (not B), we infer not A.
        Therefore A must be False.
        </think>
        <answer>False</answer>
        """
    ).strip(),
    textwrap.dedent(
        """
        def dijkstra(graph: dict[int, list[tuple[int, int]]], start: int) -> dict[int, int]:
            import heapq
            dist = {start: 0}
            pq = [(0, start)]
            while pq:
                d, u = heapq.heappop(pq)
                if d > dist.get(u, float("inf")):
                    continue
                for v, w in graph.get(u, []):
                    nd = d + w
                    if nd < dist.get(v, float("inf")):
                        dist[v] = nd
                        heapq.heappush(pq, (nd, v))
            return dist
        """
    ).strip(),
    textwrap.dedent(
        """
        Theorem: Every integer n > 1 has a prime factorization that is unique up to ordering.
        Proof sketch: Existence follows by strong induction on n. If n is prime we are done;
        otherwise n = a * b with 1 < a, b < n, and both factors decompose into primes.
        Uniqueness follows from Euclid's lemma: if a prime p divides a * b, then p divides a or b.
        """
    ).strip(),
]


def get_validation_texts() -> list[str]:
    """Return the deterministic held-out code + math + logic validation texts."""
    return list(VALIDATION_TEXTS)


# ---------------------------------------------------------------------------
# Extraction & Format Checking
# ---------------------------------------------------------------------------

_THINK_RE = re.compile(r"<think>(.*?)</think>", flags=re.DOTALL | re.IGNORECASE)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", flags=re.DOTALL | re.IGNORECASE)
_CODE_TAG_RE = re.compile(r"<\|code\|>(.*?)<\|/code\|>", flags=re.DOTALL | re.IGNORECASE)
_FENCED_PY_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")


def check_format_compliance(text: str) -> bool:
    """Return True if ``text`` has well-formed ``<think>...</think>`` tags."""
    if not text:
        return False
    opens = len(re.findall(r"<think>", text, flags=re.IGNORECASE))
    closes = len(re.findall(r"</think>", text, flags=re.IGNORECASE))
    if opens != 1 or closes != 1:
        return False
    match = _THINK_RE.search(text)
    if match is None:
        return False
    # Ensure </think> appears after <think> and trace is non-empty
    return bool(match.group(1).strip())


def strip_think_block(text: str) -> str:
    """Remove any ``<think>...</think>`` section before extracting final output."""
    if not text:
        return ""
    # Handle properly closed blocks
    cleaned = _THINK_RE.sub("", text)
    # Handle unclosed <think> if model hit token budget
    if re.search(r"<think>", cleaned, flags=re.IGNORECASE):
        idx = re.search(r"<think>", cleaned, flags=re.IGNORECASE).start()
        cleaned = cleaned[:idx]
    return cleaned.strip()


def extract_code(text: str) -> str:
    """Extract Python source code from a model completion."""
    body = strip_think_block(text)
    if not body:
        return ""

    # 1. Explicit <|code|> ... <|/code|> tags
    m = _CODE_TAG_RE.search(body)
    if m:
        return m.group(1).strip()

    # 2. Markdown fenced code blocks (prefer last block containing def/class/import)
    blocks = [b.strip() for b in _FENCED_PY_RE.findall(body) if b.strip()]
    if blocks:
        for blk in reversed(blocks):
            if "def " in blk or "class " in blk or "return " in blk:
                return blk
        return blocks[-1]

    # 3. <answer>...</answer> wrapping raw code
    m = _ANSWER_RE.search(body)
    if m:
        inner = m.group(1).strip()
        if inner:
            return inner

    # 4. Fallback: find first `def ` line and take through end
    lines = body.splitlines()
    for i, line in enumerate(lines):
        if line.lstrip().startswith(("def ", "import ", "from ")):
            return "\n".join(lines[i:]).strip()

    return body.strip()


def extract_answer(text: str) -> str:
    """Extract the final scalar/string answer from a model completion."""
    body = strip_think_block(text)
    if not body:
        return ""

    # 1. Explicit <answer>...</answer>
    matches = _ANSWER_RE.findall(body)
    if matches:
        return matches[-1].strip().strip(".,;:`'\"")

    # 2. LaTeX \boxed{...}
    boxed = _BOXED_RE.findall(body)
    if boxed:
        return boxed[-1].strip().strip(".,;:`'\"")

    # 3. GSM8K-style #### answer
    m = re.search(r"####\s*([^\n]+)", body)
    if m:
        return m.group(1).strip().strip(".,;:`'\"")

    # 4. "Final Answer:" or "Answer:"
    m = re.search(r"(?:final\s+answer|answer)\s*[:=]\s*([^\n]+)", body, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip().strip(".,;:`'\"")

    # 5. Last non-empty line, cleaned
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    if not lines:
        return ""
    last = lines[-1].strip(".,;:`'\" ")
    # If the last line is a short sentence ending with a number or bool, take last token
    tokens = last.split()
    if len(tokens) > 3:
        candidate = tokens[-1].strip(".,;:`'\"")
        return candidate
    return last


def _normalize_answer(ans: str) -> str:
    """Normalize answers for robust exact-match comparison."""
    s = ans.strip().lower()
    s = s.strip(".,;:`'\"()[]{}")
    # Remove numeric formatting commas e.g. 1,000 -> 1000
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
        s = s.replace(",", "")
    # Canonicalize numeric floats like 7.0 -> 7
    try:
        val = float(s)
        if math.isfinite(val) and val.is_integer():
            return str(int(val))
        return str(val)
    except ValueError:
        pass
    return s


# ---------------------------------------------------------------------------
# Safe Timeout-Bounded Python Subprocess Test Runner
# ---------------------------------------------------------------------------


def _make_preexec_limits(timeout: float):
    """Build a POSIX resource-limit hook for isolated code execution."""
    if os.name != "posix":
        return None

    def _limit() -> None:
        import resource

        cpu_secs = max(1, math.ceil(timeout) + 1)
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_secs, cpu_secs))
        except (ValueError, OSError):
            pass
        # 512 MB virtual memory cap (gentle enough for Python startup)
        mem_bytes = 512 * 1024 * 1024
        try:
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        except (ValueError, OSError):
            pass

    return _limit


def run_python_tests(code: str, tests: str, timeout: float = 3.0) -> dict[str, Any]:
    """Execute generated Python code and unit-test assertions in an isolated subprocess.

    Returns a dictionary: ``{passed, error, stdout, stderr, timed_out}``.
    """
    if not code or not code.strip():
        return {
            "passed": False,
            "error": "empty_code",
            "stdout": "",
            "stderr": "",
            "timed_out": False,
        }

    # Combine candidate code + unit tests
    full_script = f"{code.rstrip()}\n\n{tests.strip()}\n"
    env = {"PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1"}

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", full_script],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            preexec_fn=_make_preexec_limits(timeout),
        )
        passed = proc.returncode == 0
        error = None
        if not passed:
            stderr = proc.stderr.strip()
            error = stderr.splitlines()[-1] if stderr else f"exit_code_{proc.returncode}"
        return {
            "passed": passed,
            "error": error,
            "stdout": proc.stdout[:1000],
            "stderr": proc.stderr[:1000],
            "timed_out": False,
        }
    except subprocess.TimeoutExpired:
        return {
            "passed": False,
            "error": f"timeout_after_{timeout}s",
            "stdout": "",
            "stderr": "",
            "timed_out": True,
        }
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "passed": False,
            "error": f"{type(exc).__name__}: {exc}",
            "stdout": "",
            "stderr": "",
            "timed_out": False,
        }


# ---------------------------------------------------------------------------
# Unified Evaluation & pass@k Estimator
# ---------------------------------------------------------------------------


def evaluate_completion(
    task: EvalTask,
    text: str,
    timeout: float = 3.0,
) -> dict[str, Any]:
    """Evaluate a model completion against ``task``.

    Returns:
        ``{"passed": bool, "score": float, "error": str | None, "format_ok": bool, "extracted": str}``
    """
    format_ok = check_format_compliance(text)

    if task.category == "code":
        code = extract_code(text)
        res = run_python_tests(code, task.test_code or "", timeout=timeout)
        return {
            "passed": bool(res["passed"]),
            "score": 1.0 if res["passed"] else 0.0,
            "error": res["error"],
            "format_ok": format_ok,
            "extracted": code,
        }

    # Math or logic exact-match
    extracted = extract_answer(text)
    expected = task.expected_answer or ""
    passed = bool(extracted) and (_normalize_answer(extracted) == _normalize_answer(expected))
    error = None if passed else f"expected={expected!r}, got={extracted!r}"
    return {
        "passed": passed,
        "score": 1.0 if passed else 0.0,
        "error": error,
        "format_ok": format_ok,
        "extracted": extracted,
    }


def compute_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator from Chen et al. (2021, HumanEval).

    Args:
        n: Total number of samples generated for a problem.
        c: Number of correct samples.
        k: Target k (requires ``1 <= k <= n``).
    """
    if n <= 0 or k <= 0:
        return 0.0
    k = min(k, n)
    if n - c < k:
        return 1.0
    # 1 - prod_{i=0}^{k-1} (n - c - i) / (n - i)
    num_log = 1.0
    for i in range(k):
        num_log *= (n - c - i) / (n - i)
    return float(max(0.0, min(1.0, 1.0 - num_log)))
