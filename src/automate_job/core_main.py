"""Entry point of the core (nucleo): `vagamatch-nucleo`.

Reads the local token from VAGAMATCH_TOKEN and the port from VAGAMATCH_CORE_PORT (default
8765). Always binds to 127.0.0.1: the core is only reachable from this machine.
"""

from __future__ import annotations

import os
import sys

HOST = "127.0.0.1"
DEFAULT_PORT = 8765


def main() -> int:
    token = os.environ.get("VAGAMATCH_TOKEN", "")
    if not token:
        print(
            "VAGAMATCH_TOKEN is not set. The GUI sets it when it starts the core; to run the "
            "core by hand, set it to any random string first.",
            file=sys.stderr,
        )
        return 2
    port = int(os.environ.get("VAGAMATCH_CORE_PORT") or DEFAULT_PORT)

    import uvicorn

    from .core_api import create_app

    uvicorn.run(create_app(token), host=HOST, port=port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
