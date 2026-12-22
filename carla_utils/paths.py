"""Per-user output paths.

Every script writes under ``runs/<user>/`` so that two people can run the same
script without overwriting each other's results. The user name comes from
``CARLA_USER`` (set by the ``carla`` entry point) or from the operating-system
account.

The shared dataset is read-only for everyone except its owner; derived outputs
(metrics, leakage reports, closed-loop runs, training) go here instead.
"""

from __future__ import annotations

import getpass
import os
from pathlib import Path


def user_name() -> str:
    """Name used for the per-user output directory."""
    return os.environ.get("CARLA_USER") or getpass.getuser()


def run_root() -> Path:
    """Per-user root for all generated artifacts: ``runs/<user>``."""
    return Path("runs") / user_name()


def run_dir(name: str) -> Path:
    """Creates and returns ``runs/<user>/<name>``.

    The directory is private to the user: another account cannot read or
    overwrite the results, even though ``runs/`` itself is shared.
    """
    root = run_root()
    root.mkdir(parents=True, exist_ok=True)
    try:
        root.chmod(0o700)
    except OSError:
        pass
    path = root / name
    path.mkdir(parents=True, exist_ok=True)
    try:
        path.chmod(0o700)
    except OSError:
        pass
    return path
