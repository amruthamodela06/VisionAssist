"""Keeps requirements.lock consistent with requirements.txt."""

from __future__ import annotations

from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

_BACKEND_DIR = Path(__file__).resolve().parents[1]
_REQUIREMENTS = _BACKEND_DIR / "requirements.txt"
_LOCK = _BACKEND_DIR / "requirements.lock"

_REGENERATE_HINT = (
    "Regenerate it with scripts/update_requirements_lock.sh (see CONTRIBUTING.md)."
)


def _requirement_lines(path: Path) -> list[str]:
    lines = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if line:
            lines.append(line)
    return lines


@pytest.fixture(scope="module")
def direct_requirements() -> list[Requirement]:
    if not _REQUIREMENTS.is_file():
        pytest.skip("requirements.txt is not available (for example inside the Docker image).")
    return [Requirement(line) for line in _requirement_lines(_REQUIREMENTS)]


@pytest.fixture(scope="module")
def locked_versions() -> dict[str, Version]:
    if not _LOCK.is_file():
        pytest.fail(f"requirements.lock is missing. {_REGENERATE_HINT}")
    versions: dict[str, Version] = {}
    for line in _requirement_lines(_LOCK):
        name, separator, version = line.partition("==")
        assert separator and version, f"Lock entries must be exact pins, got {line!r}."
        key = canonicalize_name(name)
        assert key not in versions, f"{name} is pinned more than once in requirements.lock."
        versions[key] = Version(version)
    return versions


def test_every_lock_entry_is_an_exact_pin(locked_versions: dict[str, Version]) -> None:
    assert locked_versions, "requirements.lock has no pinned packages."


def test_lock_pins_every_direct_dependency_within_its_range(
    direct_requirements: list[Requirement], locked_versions: dict[str, Version]
) -> None:
    problems = []
    for requirement in direct_requirements:
        locked = locked_versions.get(canonicalize_name(requirement.name))
        if locked is None:
            problems.append(f"{requirement.name} is not pinned")
        elif not requirement.specifier.contains(locked, prereleases=True):
            problems.append(f"{requirement.name}=={locked} is outside {requirement.specifier}")

    assert not problems, (
        "requirements.lock is out of date with requirements.txt: "
        + "; ".join(problems)
        + f". {_REGENERATE_HINT}"
    )


def test_lock_uses_cpu_only_torch(locked_versions: dict[str, Version]) -> None:
    for package in ("torch", "torchvision"):
        version = locked_versions.get(package)
        assert version is not None, f"{package} is not pinned in requirements.lock."
        assert version.local == "cpu", f"{package}=={version} is not a CPU-only build."


def test_opencv_builds_share_one_version(locked_versions: dict[str, Version]) -> None:
    """opencv-python and opencv-contrib-python both install the cv2 package."""
    contrib = locked_versions.get("opencv-contrib-python")
    plain = locked_versions.get("opencv-python")
    assert contrib is not None and plain is not None
    assert plain == contrib, (
        f"opencv-python=={plain} and opencv-contrib-python=={contrib} would install "
        "different OpenCV builds into the same cv2 package."
    )
