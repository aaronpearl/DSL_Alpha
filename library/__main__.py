"""Command line entry point: `python -m library <command>`.

python -m library show                  top alphas by search fitness
python -m library show --accepted       those that cleared validation
python -m library show --rejections     which gate stopped the rest
python -m library show --alpha <hash>   one alpha in full
python -m library prune --dry-run       what would be collapsed as duplicates
python -m library prune                 collapse them
python -m library validate              score stored alphas out of sample
python -m library reset                 empty the library
python -m library migrate               apply schema changes as the owner role
python -m library roles                 create the read-only dashboard role
"""

from __future__ import annotations

import sys


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return
    command, sys.argv = sys.argv[1], [f"python -m library {sys.argv[1]}", *sys.argv[2:]]
    if command == "show":
        from .show import main as run
    elif command == "prune":
        from .prune import main as run
    elif command == "validate":
        from .validate import main as run
    elif command == "reset":
        from .reset import main as run
    elif command == "migrate":
        from .migrate import main as run
    elif command == "roles":
        from .roles import main as run
    else:
        print(f"unknown command {command!r}\n{__doc__}")
        return
    run()


if __name__ == "__main__":
    main()
