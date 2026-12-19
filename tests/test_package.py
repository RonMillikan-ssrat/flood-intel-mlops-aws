"""Phase 0 smoke tests: the package installs and imports.

These look trivial, but they catch real failures: a broken build config,
a missing `src/` layout entry, or an install that silently picks up a stale copy.
"""

import re

import floodintel


def test_package_imports() -> None:
    assert floodintel.__name__ == "floodintel"


def test_version_is_semver() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+", floodintel.__version__)


def test_package_is_installed_from_src() -> None:
    # Guards against importing a copy shadowed outside the src/ layout.
    assert "src/floodintel" in floodintel.__file__.replace("\\", "/")
