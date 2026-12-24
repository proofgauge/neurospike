"""Allow `python -m neurospike`."""

from neurospike.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
