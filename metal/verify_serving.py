"""Run upstream's serving-profile tests on the selected real Python package."""
import argparse
import os
from pathlib import Path
import sys

from scripts.build import current
from scripts.core import DEFAULT_WORK, PROJECT, VARIANTS, stock
from scripts.runtime import TURBO_ENV, load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=("official", *VARIANTS))
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    args = parser.parse_args()
    test = PROJECT.parent / "tests/test_glimmer_serving_profiles.py"
    if not test.is_file():
        parser.error("The upstream serving-profile test is missing")

    work = args.work.expanduser().resolve()
    package = stock() if args.variant == "official" else current(work, args.variant)[0]
    for name in TURBO_ENV:
        os.environ.pop(name, None)
    if args.variant == "turbo":
        os.environ.update(TURBO_ENV)
    os.environ.update(HF_HUB_OFFLINE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    load(package)
    sys.path.insert(1, str(work / "test-deps"))
    try:
        import pytest
    except ModuleNotFoundError:
        parser.error("Install the optional test dependencies described in docs/recheck.md")
    raise SystemExit(pytest.main(["-q", "-p", "no:cacheprovider", str(test)]))


if __name__ == "__main__":
    main()
