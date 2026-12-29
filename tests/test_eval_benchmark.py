"""Tests for eval_tasks suite, pass@k estimator, timeout safety, and benchmark CLI."""

from __future__ import annotations

import json

import pytest

from reasonforge import benchmark
from reasonforge.eval_tasks import (
    compute_pass_at_k,
    evaluate_completion,
    get_eval_tasks,
    run_python_tests,
)

CODE_REFERENCE_SOLUTIONS = {
    "code_fizzbuzz_sum": "def fizzbuzz_sum(n):\n    return sum(i for i in range(n) if i % 3 == 0 or i % 5 == 0)\n",
    "code_is_palindrome": (
        "def is_palindrome(s):\n"
        "    cleaned = ''.join(ch.lower() for ch in s if ch.isalnum())\n"
        "    return cleaned == cleaned[::-1]\n"
    ),
    "code_two_sum": (
        "def two_sum(nums, target):\n"
        "    seen = {}\n"
        "    for i, x in enumerate(nums):\n"
        "        if target - x in seen:\n"
        "            return [seen[target - x], i]\n"
        "        seen[x] = i\n"
        "    return []\n"
    ),
    "code_balanced_parens": (
        "def is_balanced(s):\n"
        "    pairs = {')': '(', ']': '[', '}': '{'}\n"
        "    stack = []\n"
        "    for ch in s:\n"
        "        if ch in '([{':\n"
        "            stack.append(ch)\n"
        "        elif ch in pairs:\n"
        "            if not stack or stack.pop() != pairs[ch]:\n"
        "                return False\n"
        "    return not stack\n"
    ),
    "code_merge_intervals": (
        "def merge_intervals(intervals):\n"
        "    if not intervals:\n"
        "        return []\n"
        "    out = []\n"
        "    for s, e in sorted(intervals):\n"
        "        if out and s <= out[-1][1]:\n"
        "            out[-1][1] = max(out[-1][1], e)\n"
        "        else:\n"
        "            out.append([s, e])\n"
        "    return out\n"
    ),
    "code_lis": (
        "import bisect\n"
        "def lis_length(nums):\n"
        "    tails = []\n"
        "    for x in nums:\n"
        "        i = bisect.bisect_left(tails, x)\n"
        "        if i == len(tails):\n"
        "            tails.append(x)\n"
        "        else:\n"
        "            tails[i] = x\n"
        "    return len(tails)\n"
    ),
    "code_eval_rpn": (
        "def eval_rpn(tokens):\n"
        "    stack = []\n"
        "    for tok in tokens:\n"
        "        if tok in {'+', '-', '*', '/'}:\n"
        "            b, a = stack.pop(), stack.pop()\n"
        "            if tok == '+': stack.append(a + b)\n"
        "            elif tok == '-': stack.append(a - b)\n"
        "            elif tok == '*': stack.append(a * b)\n"
        "            else: stack.append(int(a / b))\n"
        "        else:\n"
        "            stack.append(int(tok))\n"
        "    return stack[0]\n"
    ),
}


def test_all_21_eval_tasks_pass_reference_solutions() -> None:
    tasks = get_eval_tasks()
    assert len(tasks) == 21
    for task in tasks:
        if task.category == "code":
            code = CODE_REFERENCE_SOLUTIONS[task.task_id]
            ref_text = f"<think>Reference solution.</think>\n<answer>\n```python\n{code}```\n</answer>"
        else:
            ref_text = f"<think>Reference solution.</think>\n<answer>{task.expected_answer}</answer>"
        res = evaluate_completion(task, ref_text, timeout=3.0)
        assert res["passed"], f"Task {task.task_id} failed reference solution: {res}"
        assert res["format_ok"], f"Task {task.task_id} format check failed"


def test_compute_pass_at_k_unbiased() -> None:
    assert compute_pass_at_k(5, 0, 1) == pytest.approx(0.0)
    assert compute_pass_at_k(5, 5, 1) == pytest.approx(1.0)
    assert compute_pass_at_k(5, 1, 1) == pytest.approx(0.2)
    assert compute_pass_at_k(5, 1, 5) == pytest.approx(1.0)
    # 1 - C(n-c, k) / C(n, k) = 1 - C(3,2)/C(5,2) = 1 - 3/10 = 0.7
    assert compute_pass_at_k(5, 2, 2) == pytest.approx(0.7)


def test_run_python_tests_timeout_safety() -> None:
    res = run_python_tests("def f():\n    while True: pass\n", "f()", timeout=0.5)
    assert res["passed"] is False
    assert "time" in (res["error"] or "").lower()


def test_benchmark_fast_produces_valid_json_and_md(tmp_path) -> None:
    out_json = tmp_path / "bench.json"
    out_md = tmp_path / "bench.md"
    rc = benchmark.main(
        [
            "--presets",
            "tiny",
            "--loops",
            "1,2",
            "--fast",
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
        ]
    )
    assert rc == 0
    assert out_json.exists() and out_md.exists()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert "models" in payload and len(payload["models"]) >= 1
    md = out_md.read_text(encoding="utf-8")
    assert "ReasonForge" in md and "|" in md
