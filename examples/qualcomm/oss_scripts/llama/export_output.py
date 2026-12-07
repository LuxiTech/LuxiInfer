# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Publish complete artifact directories; keep interrupted attempts recoverable."""

import errno
import fcntl
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def run_lock(destination, *, inside_bundle=False):
    destination = Path(destination).resolve()
    lock_path = (
        destination / ".export.run.lock"
        if inside_bundle
        else destination.parent / f".{destination.name}.run.lock"
    )
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Another process owns run {destination}") from error
        yield


def _restore_export(destination, backup):
    journal = backup / "files.json"
    if journal.is_file():
        entries = json.loads(journal.read_text())
        if any(
            not name or name in {".", ".."} or Path(name).name != name
            for name in entries
        ):
            raise ValueError(f"Invalid export rollback entries in {journal}")
        discarded = backup / "discarded"
        discarded.mkdir(exist_ok=True)
        for name, existed in entries.items():
            previous = backup / "previous" / name
            live = destination / name
            if os.path.lexists(previous) or not existed:
                if os.path.lexists(live):
                    live.rename(discarded / name)
                if existed:
                    previous.rename(live)
        journal.unlink()
    if backup.is_dir():
        shutil.rmtree(backup)


@contextmanager
def staged_export(destination, stale_names):
    """Stage generated files while the caller holds the bundle's run lock."""
    destination = Path(destination).resolve()
    backup = destination / ".export-rollback"
    _restore_export(destination, backup)
    with tempfile.TemporaryDirectory(prefix=".export-", dir=destination) as temporary:
        working = Path(temporary) / "bundle"
        working.mkdir()
        yield working
        names = set(stale_names) | {entry.name for entry in working.iterdir()}
        previous = backup / "previous"
        previous.mkdir(parents=True)
        entries = {name: os.path.lexists(destination / name) for name in sorted(names)}
        journal = Path(temporary) / "files.json"
        journal.write_text(json.dumps(entries))
        journal.rename(backup / journal.name)
        try:
            for name, existed in entries.items():
                if existed:
                    (destination / name).rename(previous / name)
            for entry in working.iterdir():
                entry.rename(destination / entry.name)
        except BaseException:
            _restore_export(destination, backup)
            raise
        (backup / journal.name).unlink()
        shutil.rmtree(backup)


@contextmanager
def read_export(directory, *, exclusive=False):
    directory = Path(directory).resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"Model bundle does not exist: {directory}")
    lock_path = directory / ".export.run.lock"
    try:
        lock = lock_path.open("a")
    except OSError as error:
        if error.errno not in {errno.EACCES, errno.EPERM, errno.EROFS}:
            raise
        try:
            lock = lock_path.open("r")
        except FileNotFoundError:
            # A copied bundle can be mounted on a read-only filesystem.
            lock = None
    try:
        lock_mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        if lock is not None:
            fcntl.flock(lock, lock_mode)
        backup = directory / ".export-rollback"
        if (backup / "files.json").is_file():
            if lock is None or lock.mode != "a":
                raise RuntimeError(f"Cannot recover interrupted export in {directory}")
            fcntl.flock(lock, fcntl.LOCK_EX)
            _restore_export(directory, backup)
            fcntl.flock(lock, lock_mode)
        yield
    finally:
        if lock is not None:
            lock.close()
