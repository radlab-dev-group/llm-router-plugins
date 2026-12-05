"""
What the built archives have to carry, read back out of the archives.

``twine check --strict`` reads the metadata - the name, the version, the long
description rendered from the README - and never the file list, so it passes a
distribution that lost every resource MANIFEST.in asks for.  Two things live in
that file and cannot be said in metadata: the five JSONs the package loads its
shipped configuration from, and the ``.version`` file ``setup.py`` reads for the
version it stamps into both archives.  A distribution missing either installs
cleanly, imports cleanly, and fails at the first config load on the machine that
unpacked it - one step further from the commit that caused it than this is.

Nothing else in the repository looks at what was built.
``tests/test_package_dependencies.py`` walks the checkout, not the archive, and
the test suite runs against a working tree, so a resource that only reached the
sdist by accident would never show up as a failure anywhere.

The five files are listed rather than globbed on purpose: the question is whether
*these* arrived, not whether some JSON did.  A resource added under
``resources/`` is added here in the same commit.

Run with:
    python -m build
    python3 scripts/packaging/check_archive.py
"""

import pathlib
import sys
import tarfile
import zipfile
from typing import Dict, List, Set, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]

RESOURCES = (
    "llm_router_plugins/resources/knowledge/agentic_knowledge.json",
    "llm_router_plugins/resources/routing/agentic_routing_claude_code.json",
    "llm_router_plugins/resources/routing/agentic_routing_codex.json",
    "llm_router_plugins/resources/routing/semantic_biencoder.json",
    "llm_router_plugins/resources/routing/simple_semantic.json",
)

# setup.py reads this file for the version, so it has to be in the sdist for
# anyone building from it; the wheel carries the version in its metadata instead.
REQUIRED: Dict[str, Tuple[str, ...]] = {
    "sdist": (*RESOURCES, ".version"),
    "wheel": RESOURCES,
}


def _kind_of(archive: pathlib.Path) -> str:
    if archive.suffixes[-2:] == [".tar", ".gz"]:
        return "sdist"
    if archive.suffix == ".whl":
        return "wheel"
    raise ValueError(f"not an sdist or a wheel: {archive}")


def _names_of(archive: pathlib.Path, kind: str) -> Set[str]:
    if kind == "sdist":
        with tarfile.open(archive) as tar:
            # Every member sits under <name>-<version>/; the prefix comes off so
            # one set of paths serves both archives.
            return {
                member.name.split("/", 1)[1]
                for member in tar.getmembers()
                if "/" in member.name
            }
    with zipfile.ZipFile(archive) as wheel:
        return set(wheel.namelist())


def _report(archive: pathlib.Path, kind: str) -> List[str]:
    names = _names_of(archive, kind)
    required = REQUIRED[kind]
    absent = [name for name in required if name not in names]

    print(archive.name)
    print(f"  {kind}, {len(names)} entries")
    for name in required:
        print(f"  {'ok   ' if name in names else 'MISS '}  {name}")
    return absent


def main() -> int:
    """Print what each archive carries and return the number missing."""
    dist = REPO_ROOT / "dist"
    archives = sorted(dist.glob("*.tar.gz")) + sorted(dist.glob("*.whl"))
    if not archives:
        print(f"No sdist or wheel under {dist}; run `python -m build` first.")
        return 1

    missing: List[Tuple[str, str]] = []
    for archive in archives:
        kind = _kind_of(archive)
        missing.extend((archive.name, name) for name in _report(archive, kind))
        print()

    if missing:
        print(f"{len(missing)} required file(s) missing:")
        for archive_name, name in missing:
            print(f"  {archive_name}: {name}")
        return len(missing)

    print(f"All {len(archives)} archives carry what MANIFEST.in promises.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
