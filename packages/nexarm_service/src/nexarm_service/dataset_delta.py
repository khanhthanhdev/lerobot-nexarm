# Copyright 2026 The NexArm authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); see the LICENSE file at the repo root.

"""Update a transferred dataset copy by sending only the files that changed.

The sender packs the changed files plus a manifest: the SHA-256 of every file the finished dataset must
have. The receiver takes the files that were not sent from its current copy, drops the ones the manifest
does not name, and hashes the result before it is installed. The manifest comes from the network, so it is
checked like an archive.
"""

import hashlib
import json
import os
import re
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from nexarm_service.archive import DEFAULT_MAX_BYTES, ArchiveError, pack
from nexarm_service.dataset_store import TRANSFER_MARKER

# The manifest travels in the marker's place: that name is never dataset content, and the receiver
# overwrites it when it installs the copy.
_MARKER = f"meta/{TRANSFER_MARKER}"
_MAX_MANIFEST_BYTES = 64 * 1024**2
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


def _sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def file_hashes(root: Path) -> dict[str, str]:
    """SHA-256 of every file under ``root`` by its POSIX path, without the transfer marker."""
    names = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ArchiveError(f"links and devices are not transferred: {path.relative_to(root)}")
        name = path.relative_to(root).as_posix()
        if path.is_file() and name != _MARKER:
            names.append(name)
    # hashlib releases the GIL, so threads hash in parallel and leave the event loop responsive.
    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        return dict(zip(names, pool.map(lambda name: _sha256(root / name), names), strict=True))


def _link_or_copy(source: Path, destination: Path) -> None:
    """Hard-link where the filesystem allows it. Nothing may write to ``destination`` in place afterwards."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def pack_changes(root: Path, files: dict[str, str], changed: list[str], scratch: Path) -> Path:
    """Pack the ``changed`` files of ``root`` and the manifest ``files`` into an archive under ``scratch``."""
    staging = scratch / f"changes-{uuid.uuid4().hex}"
    try:
        for name in changed:
            _link_or_copy(root / name, staging / name)
        manifest = staging / _MARKER
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(files), encoding="utf-8")
        return pack(staging, scratch)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _read_manifest(path: Path) -> dict[str, str]:
    if not path.is_file() or path.stat().st_size > _MAX_MANIFEST_BYTES:
        raise ArchiveError("the archive has no usable manifest")
    try:
        files = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ArchiveError("the manifest is not valid JSON") from exc
    if not isinstance(files, dict):
        raise ArchiveError("the manifest is not an object")
    for name, digest in files.items():
        pure = PurePosixPath(name)
        if (
            not pure.parts
            or pure.is_absolute()
            or str(pure) != name  # "a//b", "./a", "a/"
            or ".." in pure.parts
            or any(ch in name for ch in ("\\", ":", "\x00"))  # Windows separators, drives and streams
        ):
            raise ArchiveError(f"unsafe path in manifest: {name!r}")
        if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            raise ArchiveError(f"invalid hash in manifest for {name!r}")
    return files


def add_unchanged(current: Path, incoming: Path) -> None:
    """Complete ``incoming`` (an extracted ``pack_changes`` archive) from ``current`` and verify every file.

    Raises ``ArchiveError`` unless ``incoming`` ends up with exactly the files the manifest names.
    """
    files = _read_manifest(incoming / _MARKER)
    current = current.resolve()
    total = 0
    for name in files:
        destination = incoming / name
        if not destination.exists():
            source = current / name
            if source.resolve() != source or not source.is_file():  # missing, or reached through a link
                raise ArchiveError(f"not sent and not in the current copy: {name!r}")
            _link_or_copy(source, destination)
        total += destination.stat().st_size
        if total > DEFAULT_MAX_BYTES:
            raise ArchiveError("the dataset is larger than the allowed size")
    # Hash what will be installed, not what an earlier listing said about it.
    if file_hashes(incoming) != files:
        raise ArchiveError("the files do not match the manifest")
