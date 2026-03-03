"""Micro-HumanEval: self-contained coding problems for the nano-slime benchmark.

Each problem asks the model to write a short Python function. Evaluation runs the
model's code + unit-test assertions inside a real Docker container (or subprocess
in dry-run mode). Container startup provides genuine 1–3 s of I/O latency — exactly
the bottleneck nano-slime's async architecture is designed to hide.
"""

from __future__ import annotations

import random
import subprocess
import time
from dataclasses import dataclass
from typing import Optional

try:
    import docker
except ImportError:
    docker = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Problem bank
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Problem:
    task_id: str
    prompt: str
    test_code: str
    entry_point: str


PROBLEMS: list[Problem] = [
    Problem(
        task_id="fibonacci",
        prompt=(
            "Write a Python function called fibonacci(n) that returns the nth "
            "Fibonacci number (0-indexed). fibonacci(0)=0, fibonacci(1)=1.\n\n"
            "def fibonacci(n):\n"
        ),
        test_code=(
            "assert fibonacci(0) == 0\n"
            "assert fibonacci(1) == 1\n"
            "assert fibonacci(5) == 5\n"
            "assert fibonacci(10) == 55\n"
        ),
        entry_point="fibonacci",
    ),
    Problem(
        task_id="factorial",
        prompt=(
            "Write a Python function called factorial(n) that returns n! "
            "(n factorial). factorial(0)=1.\n\n"
            "def factorial(n):\n"
        ),
        test_code=(
            "assert factorial(0) == 1\n"
            "assert factorial(1) == 1\n"
            "assert factorial(5) == 120\n"
            "assert factorial(10) == 3628800\n"
        ),
        entry_point="factorial",
    ),
    Problem(
        task_id="is_prime",
        prompt=(
            "Write a Python function called is_prime(n) that returns True if n "
            "is a prime number, False otherwise. n >= 0.\n\n"
            "def is_prime(n):\n"
        ),
        test_code=(
            "assert is_prime(2) == True\n"
            "assert is_prime(3) == True\n"
            "assert is_prime(4) == False\n"
            "assert is_prime(17) == True\n"
            "assert is_prime(1) == False\n"
            "assert is_prime(0) == False\n"
        ),
        entry_point="is_prime",
    ),
    Problem(
        task_id="reverse_string",
        prompt=(
            "Write a Python function called reverse_string(s) that returns the "
            "reversed version of string s.\n\n"
            "def reverse_string(s):\n"
        ),
        test_code=(
            'assert reverse_string("hello") == "olleh"\n'
            'assert reverse_string("") == ""\n'
            'assert reverse_string("a") == "a"\n'
            'assert reverse_string("racecar") == "racecar"\n'
        ),
        entry_point="reverse_string",
    ),
    Problem(
        task_id="max_element",
        prompt=(
            "Write a Python function called max_element(lst) that returns the "
            "maximum element in a non-empty list of integers.\n\n"
            "def max_element(lst):\n"
        ),
        test_code=(
            "assert max_element([1, 2, 3]) == 3\n"
            "assert max_element([5]) == 5\n"
            "assert max_element([-1, -5, -2]) == -1\n"
            "assert max_element([0, 0, 0]) == 0\n"
        ),
        entry_point="max_element",
    ),
    Problem(
        task_id="sum_list",
        prompt=(
            "Write a Python function called sum_list(lst) that returns the sum "
            "of all elements in a list of integers. Return 0 for empty list.\n\n"
            "def sum_list(lst):\n"
        ),
        test_code=(
            "assert sum_list([1, 2, 3]) == 6\n"
            "assert sum_list([]) == 0\n"
            "assert sum_list([-1, 1]) == 0\n"
            "assert sum_list([100]) == 100\n"
        ),
        entry_point="sum_list",
    ),
    Problem(
        task_id="count_vowels",
        prompt=(
            "Write a Python function called count_vowels(s) that returns the "
            "number of vowels (a, e, i, o, u, case-insensitive) in string s.\n\n"
            "def count_vowels(s):\n"
        ),
        test_code=(
            'assert count_vowels("hello") == 2\n'
            'assert count_vowels("AEIOU") == 5\n'
            'assert count_vowels("xyz") == 0\n'
            'assert count_vowels("") == 0\n'
        ),
        entry_point="count_vowels",
    ),
    Problem(
        task_id="is_palindrome",
        prompt=(
            "Write a Python function called is_palindrome(s) that returns True "
            "if string s is a palindrome, False otherwise.\n\n"
            "def is_palindrome(s):\n"
        ),
        test_code=(
            'assert is_palindrome("racecar") == True\n'
            'assert is_palindrome("hello") == False\n'
            'assert is_palindrome("") == True\n'
            'assert is_palindrome("a") == True\n'
            'assert is_palindrome("abba") == True\n'
        ),
        entry_point="is_palindrome",
    ),
    Problem(
        task_id="flatten",
        prompt=(
            "Write a Python function called flatten(lst) that takes a list of "
            "lists and returns a single flat list with all elements.\n\n"
            "def flatten(lst):\n"
        ),
        test_code=(
            "assert flatten([[1, 2], [3, 4]]) == [1, 2, 3, 4]\n"
            "assert flatten([[], [1]]) == [1]\n"
            "assert flatten([]) == []\n"
            "assert flatten([[1], [2], [3]]) == [1, 2, 3]\n"
        ),
        entry_point="flatten",
    ),
    Problem(
        task_id="remove_duplicates",
        prompt=(
            "Write a Python function called remove_duplicates(lst) that returns "
            "a new list with duplicates removed, preserving order.\n\n"
            "def remove_duplicates(lst):\n"
        ),
        test_code=(
            "assert remove_duplicates([1, 2, 2, 3]) == [1, 2, 3]\n"
            "assert remove_duplicates([]) == []\n"
            "assert remove_duplicates([1, 1, 1]) == [1]\n"
            "assert remove_duplicates([3, 2, 1]) == [3, 2, 1]\n"
        ),
        entry_point="remove_duplicates",
    ),
    Problem(
        task_id="gcd",
        prompt=(
            "Write a Python function called gcd(a, b) that returns the greatest "
            "common divisor of two positive integers a and b.\n\n"
            "def gcd(a, b):\n"
        ),
        test_code=(
            "assert gcd(12, 8) == 4\n"
            "assert gcd(7, 13) == 1\n"
            "assert gcd(100, 25) == 25\n"
            "assert gcd(1, 1) == 1\n"
        ),
        entry_point="gcd",
    ),
    Problem(
        task_id="power",
        prompt=(
            "Write a Python function called power(base, exp) that returns base "
            "raised to the power exp. exp is a non-negative integer.\n\n"
            "def power(base, exp):\n"
        ),
        test_code=(
            "assert power(2, 0) == 1\n"
            "assert power(2, 10) == 1024\n"
            "assert power(3, 3) == 27\n"
            "assert power(5, 1) == 5\n"
        ),
        entry_point="power",
    ),
    Problem(
        task_id="char_frequency",
        prompt=(
            "Write a Python function called char_frequency(s) that returns a "
            "dictionary mapping each character to its count in string s.\n\n"
            "def char_frequency(s):\n"
        ),
        test_code=(
            'assert char_frequency("aab") == {"a": 2, "b": 1}\n'
            'assert char_frequency("") == {}\n'
            'assert char_frequency("xyz") == {"x": 1, "y": 1, "z": 1}\n'
        ),
        entry_point="char_frequency",
    ),
    Problem(
        task_id="list_intersection",
        prompt=(
            "Write a Python function called intersection(a, b) that returns a "
            "sorted list of elements present in both lists a and b (no duplicates).\n\n"
            "def intersection(a, b):\n"
        ),
        test_code=(
            "assert intersection([1, 2, 3], [2, 3, 4]) == [2, 3]\n"
            "assert intersection([], [1, 2]) == []\n"
            "assert intersection([1, 1, 2], [1, 1]) == [1]\n"
        ),
        entry_point="intersection",
    ),
    Problem(
        task_id="abs_value",
        prompt=(
            "Write a Python function called abs_value(x) that returns the "
            "absolute value of number x.\n\n"
            "def abs_value(x):\n"
        ),
        test_code=(
            "assert abs_value(-5) == 5\n"
            "assert abs_value(3) == 3\n"
            "assert abs_value(0) == 0\n"
        ),
        entry_point="abs_value",
    ),
    Problem(
        task_id="even_odd",
        prompt=(
            'Write a Python function called even_odd(n) that returns "even" if '
            'n is even, "odd" if n is odd.\n\n'
            "def even_odd(n):\n"
        ),
        test_code=(
            'assert even_odd(2) == "even"\n'
            'assert even_odd(3) == "odd"\n'
            'assert even_odd(0) == "even"\n'
            'assert even_odd(-1) == "odd"\n'
        ),
        entry_point="even_odd",
    ),
    Problem(
        task_id="celsius_to_fahrenheit",
        prompt=(
            "Write a Python function called celsius_to_fahrenheit(c) that "
            "converts a temperature from Celsius to Fahrenheit. F = C * 9/5 + 32.\n\n"
            "def celsius_to_fahrenheit(c):\n"
        ),
        test_code=(
            "assert celsius_to_fahrenheit(0) == 32\n"
            "assert celsius_to_fahrenheit(100) == 212\n"
            "assert celsius_to_fahrenheit(-40) == -40\n"
        ),
        entry_point="celsius_to_fahrenheit",
    ),
    Problem(
        task_id="merge_sorted",
        prompt=(
            "Write a Python function called merge_sorted(a, b) that merges two "
            "sorted lists into a single sorted list.\n\n"
            "def merge_sorted(a, b):\n"
        ),
        test_code=(
            "assert merge_sorted([1, 3, 5], [2, 4, 6]) == [1, 2, 3, 4, 5, 6]\n"
            "assert merge_sorted([], [1, 2]) == [1, 2]\n"
            "assert merge_sorted([1], []) == [1]\n"
            "assert merge_sorted([], []) == []\n"
        ),
        entry_point="merge_sorted",
    ),
    Problem(
        task_id="title_case",
        prompt=(
            "Write a Python function called title_case(s) that converts a "
            "string to title case (first letter of each word capitalized).\n\n"
            "def title_case(s):\n"
        ),
        test_code=(
            'assert title_case("hello world") == "Hello World"\n'
            'assert title_case("") == ""\n'
            'assert title_case("python is fun") == "Python Is Fun"\n'
        ),
        entry_point="title_case",
    ),
    Problem(
        task_id="binary_search",
        prompt=(
            "Write a Python function called binary_search(lst, target) that "
            "returns the index of target in sorted list lst, or -1 if not found.\n\n"
            "def binary_search(lst, target):\n"
        ),
        test_code=(
            "assert binary_search([1, 3, 5, 7, 9], 5) == 2\n"
            "assert binary_search([1, 3, 5, 7, 9], 4) == -1\n"
            "assert binary_search([], 1) == -1\n"
            "assert binary_search([1], 1) == 0\n"
        ),
        entry_point="binary_search",
    ),
]


# ---------------------------------------------------------------------------
# Evaluation result
# ---------------------------------------------------------------------------

@dataclass
class EvalResult:
    reward: float
    failure_reason: str  # "SUCCESS" | "MODEL_FAILURE" | "ENV_CRASH"
    elapsed: float       # wall-clock seconds for this evaluation


# ---------------------------------------------------------------------------
# Prompt generation
# ---------------------------------------------------------------------------

def generate_prompt(rng: random.Random | None = None) -> tuple[str, Problem]:
    """Pick a random problem, return (prompt_string, problem)."""
    rng = rng or random.Random()
    problem = rng.choice(PROBLEMS)
    return problem.prompt, problem


# ---------------------------------------------------------------------------
# Test script assembly (shared by Docker and subprocess evaluation)
# ---------------------------------------------------------------------------

def _build_test_script(completion: str, problem: Problem) -> str:
    """Build a self-contained Python test script.

    Uses exec() with the model's code as a string literal so the outer script
    is always syntactically valid — even when the model generates garbage.
    The unittest harness adds authentic overhead (~0.5-1s for Python startup +
    imports + test discovery), matching real SWE-bench-style evaluation.
    """
    # Indent each test assertion line for the unittest method body
    test_lines = problem.test_code.strip().split("\n")
    indented_tests = "\n".join(f"        {line}" for line in test_lines)

    return (
        "import sys\n"
        "import unittest\n"
        "import io\n"
        "import traceback\n"
        "\n"
        "# Execute the model's code in a namespace\n"
        "_ns = {}\n"
        "try:\n"
        f"    exec({repr(completion)}, _ns)\n"
        "except Exception:\n"
        "    pass  # Code may be invalid; tests will fail on NameError\n"
        "\n"
        "# Inject defined functions into module scope for test assertions\n"
        "globals().update(_ns)\n"
        "\n"
        "class TestSolution(unittest.TestCase):\n"
        "    def test_correctness(self):\n"
        f"{indented_tests}\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    runner = unittest.TextTestRunner(stream=io.StringIO(), verbosity=0)\n"
        "    result = runner.run(unittest.TestLoader().loadTestsFromTestCase(TestSolution))\n"
        "    sys.exit(0 if result.wasSuccessful() else 1)\n"
    )


# ---------------------------------------------------------------------------
# Docker-based evaluation (real latency)
# ---------------------------------------------------------------------------

_docker_client = None

def _get_docker() -> docker.DockerClient:
    global _docker_client
    if _docker_client is None:
        _docker_client = docker.from_env()
    return _docker_client


def docker_evaluate(
    completion: str,
    problem: Problem,
    docker_image: str = "python:3.11-slim",
) -> EvalResult:
    """Run completion + unit tests inside a Docker container.

    The test script is always syntactically valid (uses exec() for model code),
    so the container always starts Python properly and runs the full unittest
    harness. Container startup + Python init + imports + test discovery gives
    authentic 0.5-2s of latency per evaluation.
    """
    if docker is None:
        raise RuntimeError(
            "docker package not installed; use subprocess_evaluate or install docker"
        )

    t0 = time.perf_counter()
    client = _get_docker()
    script = _build_test_script(completion, problem)

    try:
        client.containers.run(
            docker_image,
            command=["python", "-c", script],
            remove=True,
            network_disabled=True,
            mem_limit="128m",
            stdout=True,
            stderr=True,
        )
        elapsed = time.perf_counter() - t0
        return EvalResult(reward=1.0, failure_reason="SUCCESS", elapsed=elapsed)

    except docker.errors.ContainerError:
        elapsed = time.perf_counter() - t0
        return EvalResult(reward=0.0, failure_reason="MODEL_FAILURE", elapsed=elapsed)

    except (docker.errors.APIError, docker.errors.DockerException) as e:
        elapsed = time.perf_counter() - t0
        return EvalResult(reward=0.0, failure_reason="ENV_CRASH", elapsed=elapsed)


# ---------------------------------------------------------------------------
# Subprocess-based evaluation (dry-run mode, no Docker)
# ---------------------------------------------------------------------------

def subprocess_evaluate(
    completion: str,
    problem: Problem,
) -> EvalResult:
    """Evaluate using a local subprocess (for dry-run / CI without Docker).

    Uses the same unittest harness as Docker eval, just without the container.
    Naturally takes 0.3-0.8s per evaluation (Python startup + imports).
    """
    t0 = time.perf_counter()
    script = _build_test_script(completion, problem)

    try:
        result = subprocess.run(
            ["python", "-c", script],
            capture_output=True,
            timeout=10,
        )
        elapsed = time.perf_counter() - t0
        if result.returncode == 0:
            return EvalResult(reward=1.0, failure_reason="SUCCESS", elapsed=elapsed)
        return EvalResult(reward=0.0, failure_reason="MODEL_FAILURE", elapsed=elapsed)

    except (subprocess.TimeoutExpired, Exception):
        elapsed = time.perf_counter() - t0
        return EvalResult(reward=0.0, failure_reason="ENV_CRASH", elapsed=elapsed)

