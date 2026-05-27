from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MutationResult:
    ran: bool
    score: float
    killed: int
    survived: int
    total: int
    skip_reason: str = ""

    @property
    def skipped(self) -> bool:
        return not self.ran

    @property
    def passed(self) -> bool:
        """True when killed-ratio meets the 80 % threshold from the SRS."""
        return self.ran and self.score >= 0.80

    def summary(self) -> str:
        if not self.ran:
            return f"Mutation testing skipped: {self.skip_reason}"
        return (
            f"Mutation score: {self.score:.0%} "
            f"({self.killed} killed / {self.survived} survived / {self.total} total)"
        )


@dataclass(frozen=True)
class CoverageResult:
    ran: bool
    coverage_pct: float
    skip_reason: str = ""

    @property
    def skipped(self) -> bool:
        return not self.ran

    @property
    def passed(self) -> bool:
        return self.ran and self.coverage_pct >= 85.0

    def summary(self) -> str:
        if not self.ran:
            return f"Coverage skipped: {self.skip_reason}"
        return f"Coverage: {self.coverage_pct:.1f}%"


class MutationRunner:
    """Wraps mutmut for Python mutation testing (optional, config-gated)."""

    def run(self, project_root: str | Path, timeout: int = 300) -> MutationResult:
        mutmut = shutil.which("mutmut")
        if not mutmut:
            return MutationResult(
                ran=False, score=0.0, killed=0, survived=0, total=0,
                skip_reason="mutmut is not installed (pip install mutmut)",
            )
        pytest = shutil.which("pytest") or shutil.which("python")
        if not pytest:
            return MutationResult(
                ran=False, score=0.0, killed=0, survived=0, total=0,
                skip_reason="No test runner found for mutation testing",
            )

        try:
            subprocess.run(
                [mutmut, "run", "--paths-to-mutate", ".", "--runner", "pytest"],
                cwd=str(project_root),
                capture_output=True,
                timeout=timeout,
            )
            result_proc = subprocess.run(
                [mutmut, "results"],
                cwd=str(project_root),
                capture_output=True,
                text=True,
                timeout=30,
            )
            return self._parse_results(result_proc.stdout + result_proc.stderr)
        except subprocess.TimeoutExpired:
            return MutationResult(
                ran=False, score=0.0, killed=0, survived=0, total=0,
                skip_reason=f"mutmut timed out after {timeout}s",
            )
        except Exception as exc:
            return MutationResult(
                ran=False, score=0.0, killed=0, survived=0, total=0,
                skip_reason=f"mutmut error: {exc}",
            )

    def _parse_results(self, output: str) -> MutationResult:
        killed = survived = total = 0
        for line in output.splitlines():
            line_lower = line.lower()
            if "killed" in line_lower:
                killed += self._extract_int(line)
            elif "survived" in line_lower:
                survived += self._extract_int(line)
        total = killed + survived
        score = (killed / total) if total > 0 else 0.0
        return MutationResult(ran=True, score=score, killed=killed, survived=survived, total=total)

    def _extract_int(self, text: str) -> int:
        import re
        nums = re.findall(r"\d+", text)
        return int(nums[0]) if nums else 0


class CoverageRunner:
    """Runs pytest with coverage via pytest-cov (optional)."""

    def run(self, project_root: str | Path, timeout: int = 120) -> CoverageResult:
        pytest = shutil.which("pytest")
        if not pytest:
            return CoverageResult(ran=False, coverage_pct=0.0, skip_reason="pytest not found")

        try:
            proc = subprocess.run(
                [pytest, "--cov=.", "--cov-report=term-missing", "-q"],
                cwd=str(project_root),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return self._parse_coverage(proc.stdout + proc.stderr)
        except subprocess.TimeoutExpired:
            return CoverageResult(ran=False, coverage_pct=0.0, skip_reason=f"pytest-cov timed out after {timeout}s")
        except Exception as exc:
            return CoverageResult(ran=False, coverage_pct=0.0, skip_reason=f"pytest-cov error: {exc}")

    def _parse_coverage(self, output: str) -> CoverageResult:
        import re
        # Look for "TOTAL  ... XX%"
        match = re.search(r"TOTAL\s+\d+\s+\d+\s+(\d+)%", output)
        if match:
            return CoverageResult(ran=True, coverage_pct=float(match.group(1)))
        # Fallback: look for any coverage % line
        match = re.search(r"(\d+)%", output)
        if match:
            return CoverageResult(ran=True, coverage_pct=float(match.group(1)))
        return CoverageResult(ran=False, coverage_pct=0.0, skip_reason="Could not parse coverage output")
