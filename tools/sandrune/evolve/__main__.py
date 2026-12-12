"""Entry point for python3 -m tools.sandrune.evolve."""

import sys

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
