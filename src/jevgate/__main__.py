"""Command-line entry point for `python -m jevgate`."""

import argparse

from jevgate import __version__


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m jevgate",
        description="Decision routing and verification for AI agent workflows.",
    )
    parser.add_argument("--version", action="version", version=f"jevgate {__version__}")
    parser.parse_args()


if __name__ == "__main__":
    main()
