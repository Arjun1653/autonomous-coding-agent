from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

from pydantic import BaseModel, Field

from coding_agent.nodes.final_reviewer import FinalReview
from coding_agent.nodes.reviewer import ReviewReport
from coding_agent.nodes.tester import VerificationSummary
from coding_agent.orchestrator.state import TaskSpec


class DeliverySummary(BaseModel):
    task: str
    mode: str
    status: str
    iterations: int
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    changed_files: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    bundle_path: Path | None = None
    final_review: FinalReview | None = None


class DelivererNode:
    def run(
        self,
        task: TaskSpec,
        iterations: int,
        verification: VerificationSummary,
        review_report: ReviewReport,
        changed_files: list[str] | None = None,
    ) -> DeliverySummary:
        notes: list[str] = []
        if verification.passed:
            notes.append("Test/static-analysis checks passed.")
        else:
            notes.append("Test/static-analysis checks did not fully pass or were skipped.")
        if review_report.skipped:
            notes.append("Review skipped by request: " + ", ".join(review_report.skipped))
        if review_report.passed and not review_report.skipped:
            notes.append("All four review passes passed.")
        elif not review_report.passed:
            notes.append("One or more review passes failed.")
        return DeliverySummary(
            task=task.raw_input,
            mode=task.mode.value,
            status="passed" if verification.passed and review_report.passed else "failed",
            iterations=iterations,
            changed_files=changed_files or [],
            notes=notes,
        )

    def package(
        self,
        delivery: DeliverySummary,
        project_root: Path,
        output_dir: Path,
        session_id: str,
        diffs: list[str],
        verification: VerificationSummary,
        audit_report: Path | None = None,
    ) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        destination = output_dir / f"delivery-{session_id}.zip"
        temporary = NamedTemporaryFile(dir=output_dir, suffix=".tmp", delete=False)
        temporary.close()
        staging = Path(temporary.name)
        try:
            with ZipFile(staging, "w", compression=ZIP_DEFLATED) as bundle:
                candidates = {project_root / name for name in delivery.changed_files}
                candidates.update(project_root.glob("README*"))
                for directory in ("tests", "test", "docs"):
                    candidates.update((project_root / directory).rglob("*"))
                for path in sorted(candidates):
                    resolved = path.resolve()
                    if path.is_symlink() or not resolved.is_relative_to(project_root) or not path.is_file():
                        continue
                    relative = path.relative_to(project_root)
                    if any(part.startswith(".") or part == "__pycache__" for part in relative.parts):
                        continue
                    if path.suffix.lower() in {".pyc", ".pem", ".key", ".pfx", ".p12"}:
                        continue
                    bundle.write(path, f"project/{relative.as_posix()}")
                bundle.writestr("delivery.json", delivery.model_dump_json(indent=2))
                bundle.writestr("verification.json", verification.model_dump_json(indent=2))
                if delivery.final_review:
                    bundle.writestr("final-review.json", delivery.final_review.model_dump_json(indent=2))
                bundle.writestr("changes.diff", "\n".join(diffs))
                if not any(name.casefold().startswith("project/readme") for name in bundle.namelist()):
                    changed = "\n".join(f"- `{path}`" for path in delivery.changed_files) or "No code changes."
                    checks = "\n".join(f"- `{check.name}`" for check in verification.tests if not check.skipped)
                    bundle.writestr("project/README.md", f"# Delivery\n\n{delivery.task}\n\n## Changes\n\n{changed}\n\n## Tests run\n\n{checks}\n")
                if audit_report:
                    bundle.write(audit_report, "audit.md")
            staging.replace(destination)
        finally:
            staging.unlink(missing_ok=True)
        return destination

