"""Cross-platform advisory file locking (fcntl on POSIX, msvcrt on Windows)."""

from __future__ import annotations

import os
import sys

if sys.platform == "win32":
    import msvcrt

    LOCK_EX = 1
    LOCK_NB = 2
    LOCK_UN = 4

    def flock(fd: int, operation: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        if operation & LOCK_UN:
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        elif operation & LOCK_NB:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
else:
    import fcntl

    LOCK_EX = fcntl.LOCK_EX
    LOCK_NB = fcntl.LOCK_NB
    LOCK_UN = fcntl.LOCK_UN
    flock = fcntl.flock

__all__ = ["LOCK_EX", "LOCK_NB", "LOCK_UN", "flock"]
