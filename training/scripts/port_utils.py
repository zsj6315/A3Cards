"""Pick a free TCP port for the local model service.

Windows reserves large dynamic port ranges for WSL/Hyper-V (and they change
across reboots), so the fixed ports the training docs mention can be
unavailable. Binding to port 0 and asking the OS for a free port avoids the
whole class of "address already in use" failures.
"""

from __future__ import annotations

import socket


def pick_free_port(host: str = "127.0.0.1") -> int:
    """Return a port that is free right now on ``host``."""

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def resolve_port(port: int, host: str = "127.0.0.1") -> int:
    """Return ``port`` when it is positive, otherwise pick a free one."""

    return port if port > 0 else pick_free_port(host)
