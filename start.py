"""Run from an extracted kit, even without pip."""

import sys
from pathlib import Path

if __name__ == "__main__":
    if sys.version_info < (3, 10):
        raise SystemExit("Install Python 3.10 or later first.")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from fewerevals.cli import main

    raise SystemExit(main())
