"""The result of one check, shared by every module that runs checks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CheckResult:
    """The name, result and short detail of one check.

    `passed` is True or False for checks with a pass condition, and None for
    values that are only reported.
    """

    name: str
    passed: bool | None
    detail: str = ""

    def __str__(self) -> str:
        status = {True: "PASS", False: "FAIL", None: "INFO"}[self.passed]
        return f"{status}  {self.name}" + (f"  ({self.detail})" if self.detail else "")


def failed(results: list[CheckResult]) -> list[CheckResult]:
    """The checks that failed."""
    return [r for r in results if r.passed is False]


def assert_all_pass(results: list[CheckResult], what: str) -> list[CheckResult]:
    """Raise an error listing every failed check, so nothing runs on faulty data."""
    bad = failed(results)
    if bad:
        raise AssertionError(f"{what}: check failed:\n" + "\n".join(str(r) for r in bad))
    return results
