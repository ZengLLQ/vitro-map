"""Allow invoking VitroMap via ``python -m vitro_map``."""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
