"""Check newly declared public Python and npm dependencies against OSV."""

from __future__ import annotations

import json
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

import requests
from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version
from pydantic import BaseModel, ConfigDict, Field


class DependencyAuditError(ValueError):
    """The proposed patch could not pass its pre-write dependency check."""


@dataclass(frozen=True, order=True)
class Dependency:
    ecosystem: str
    name: str
    specification: str
    version: str = ""


class _Advisory(BaseModel):
    id: str = Field(min_length=1)


class _Match(BaseModel):
    model_config = ConfigDict(extra="forbid")
    vulns: list[_Advisory] = Field(default_factory=list)
    next_page_token: str = ""


class _Batch(BaseModel):
    results: list[_Match]


def _python_dependency(raw: str) -> Dependency:
    req = Requirement(raw)
    if req.url:
        raise InvalidRequirement("direct reference")
    pins = [s.version for s in req.specifier if s.operator == "==" and "*" not in s.version]
    return Dependency("PyPI", canonicalize_name(req.name), str(req.specifier), next(iter(pins), ""))


_NPM_VERSION = re.compile(r"^[=v]?(\d+\.\d+\.\d+(?:-[\w.-]+)?(?:\+[\w.-]+)?)$")
_NPM_NAME = re.compile(r"^(?:@[\w.-]+/)?[\w.-]+$")


def _npm_dependency(name: str, spec: str) -> Dependency | None:
    if spec.startswith("npm:"):
        target = re.fullmatch(r"npm:((?:@[\w.-]+/)?[\w.-]+)(?:@(.*))?", spec)
        if not target:
            return None
        name, spec = target[1], target[2] or "*"
    if not _NPM_NAME.fullmatch(name) or re.search(r"[:/\\]", spec):
        return None
    match = _NPM_VERSION.fullmatch(spec.strip())
    return Dependency("npm", name, spec, match[1] if match else "")


def _requirements_file(path: Path) -> bool:
    return path.suffix.lower() in {".txt", ".in"} and (
        path.stem.lower().startswith("requirements") or "requirements" in (part.lower() for part in path.parts)
    )


def is_dependency_file(path: Path) -> bool:
    return _requirements_file(path) or path.name.lower() in {
        "pyproject.toml", "package.json", "uv.lock", "poetry.lock", "package-lock.json", "npm-shrinkwrap.json",
    }


def _declarations(path: Path, source: str) -> tuple[set[Dependency], set[str]]:
    deps: set[Dependency] = set()
    unsupported: set[str] = set()
    if not source.strip():
        return deps, unsupported
    python_reqs = []
    if _requirements_file(path):
        for line in re.sub(r"\\\r?\n", " ", source).splitlines():
            line = re.split(r"(?:^|\s)#", line, maxsplit=1)[0].strip()
            if line:
                python_reqs.append(re.split(r"\s+--hash[=\s]", line, maxsplit=1)[0])
    elif path.name.lower() == "pyproject.toml":
        data = tomllib.loads(source)
        project = data.get("project", {})
        groups = [project.get("dependencies", []), data.get("build-system", {}).get("requires", [])]
        groups.extend(project.get("optional-dependencies", {}).values())
        groups.extend(data.get("dependency-groups", {}).values())
        for group in groups:
            if not isinstance(group, list):
                raise ValueError("expected a dependency list")
            python_reqs.extend(req for req in group if not isinstance(req, dict))
        poetry = data.get("tool", {}).get("poetry", {})
        poetry_groups = [poetry.get("dependencies", {}), poetry.get("dev-dependencies", {})]
        poetry_groups.extend(group.get("dependencies", {}) for group in poetry.get("group", {}).values())
        for group in poetry_groups:
            for name, value in group.items():
                if name.lower() == "python":
                    continue
                spec = value.get("version") if isinstance(value, dict) else value
                if not isinstance(spec, str) or re.search(r"[:/\\]", spec):
                    unsupported.add(str((name, value)))
                    continue
                try:
                    version = str(Version(spec))
                except InvalidVersion:
                    version = ""
                deps.add(Dependency("PyPI", canonicalize_name(name), spec, version))
    elif path.name.lower() == "package.json":
        data = json.loads(source)
        for group in ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies"):
            for name, spec in data.get(group, {}).items():
                dep = _npm_dependency(name, spec)
                if dep:
                    deps.add(dep)
                else:
                    unsupported.add(f"{name} {spec}")
    elif path.name.lower() in {"uv.lock", "poetry.lock"}:
        for entry in tomllib.loads(source).get("package", []):
            # Local and VCS projects may share names with unrelated registry packages.
            origin = entry.get("source", {})
            if origin and "registry" not in origin and origin.get("type") != "legacy":
                unsupported.add(str(entry["name"]))
                continue
            version = entry["version"]
            deps.add(Dependency("PyPI", canonicalize_name(entry["name"]), "==" + version, version))
    elif path.name.lower() in {"package-lock.json", "npm-shrinkwrap.json"}:
        data = json.loads(source)
        if "packages" in data:
            entries = [
                (entry.get("name") or location.rsplit("node_modules/", 1)[1], entry)
                for location, entry in data["packages"].items()
                if "node_modules/" in location and not entry.get("link")
            ]
        else:
            entries = list(data.get("dependencies", {}).items())
        while entries:
            name, entry = entries.pop()
            if "packages" not in data:
                entries.extend(entry.get("dependencies", {}).items())
            dep = _npm_dependency(name, entry.get("version", ""))
            if dep and dep.version:
                deps.add(dep)
            else:
                unsupported.add(name)
    for raw in python_reqs:
        try:
            deps.add(_python_dependency(raw))
        except InvalidRequirement:
            unsupported.add(raw)
    return deps, unsupported


def _query_osv(queries: list[dict]) -> list[_Match]:
    try:
        response = requests.post("https://api.osv.dev/v1/querybatch", json={"queries": queries}, timeout=15)
        response.raise_for_status()
        matches = _Batch.model_validate(response.json()).results
        if len(matches) != len(queries):
            raise ValueError("missing package results")
        return matches
    except (requests.RequestException, ValueError) as exc:
        raise DependencyAuditError("OSV dependency check incomplete. Retry when the service is available.") from exc


def audit_dependencies(changes: dict[Path, tuple[str | None, str]]) -> list[str]:
    """Return advisory notes for ranges and unsupported declarations. Reject affected pins."""
    added: set[Dependency] = set()
    notes: list[str] = []
    for path, (before, after) in changes.items():
        if before == after:
            continue
        try:
            new, new_unknown = _declarations(path, after)
        except (ValueError, AttributeError, TypeError, KeyError) as exc:
            raise DependencyAuditError(f"Cannot read dependency declarations in {path}: {type(exc).__name__}") from exc
        try:
            old, old_unknown = _declarations(path, before or "")
        except (ValueError, AttributeError, TypeError, KeyError):
            # A patch repairing a broken manifest must check every resulting declaration.
            old, old_unknown = set(), set()
        added.update(new - old)
        if new_unknown - old_unknown:
            notes.append(f"{path}: unverified dependency source or directive; review manually.")

    dependencies = sorted(added)
    for offset in range(0, len(dependencies), 100):
        batch = dependencies[offset:offset + 100]
        queries = []
        for dep in batch:
            query = {"package": {"ecosystem": dep.ecosystem, "name": dep.name}}
            if dep.version:
                query["version"] = dep.version
            queries.append(query)
        matches = _query_osv(queries)
        blocked = []
        for dep, query, match in zip(batch, queries, matches, strict=True):
            tokens = set()
            while not match.vulns and match.next_page_token:
                if match.next_page_token in tokens:
                    raise DependencyAuditError(f"Incomplete OSV result for {dep.name}; retry the dependency check.")
                tokens.add(match.next_page_token)
                match, = _query_osv([{**query, "page_token": match.next_page_token}])
            if not match.vulns:
                continue
            ids = ", ".join(v.id for v in match.vulns[:5])
            if dep.version:
                blocked.append(f"{dep.ecosystem} {dep.name} {dep.version}: {ids}")
            else:
                notes.append(f"{dep.ecosystem} {dep.name} {dep.specification or '(unpinned)'}: "
                             f"advisories exist ({ids}); check the resolved version.")
        if blocked:
            raise DependencyAuditError("Dependency patch rejected by OSV. " + "; ".join(blocked))
    return notes
