"""Offline bootstrap for SAPIEN's optional PhysX GPU runtime.

The cluster GPU workers intentionally have no outbound network access.  SAPIEN
otherwise tries to download this library from GitHub on first use.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil


_VERSION = "105.1-physx-5.3.1.patch0"
_SHA256 = "4c582a16509a71faf5592fe9708586dfcc7ab61ae932eabc1ddd81f290818706"
_DEFAULT_ARTIFACT = Path(
    "${MOTION_ROOT}/baseline/"
    f"artifacts/sapien-physx/{_VERSION}/libPhysXGpu_64.so"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_offline_physx_gpu() -> Path | None:
    """Install the verified shared PhysX library into SAPIEN's user cache.

    Returns ``None`` outside the project cluster, where the shared artifact is
    unavailable and SAPIEN's normal installation behavior should be retained.
    """

    source = Path(os.environ.get("TASK_CAUSAL_PHYSX_ARTIFACT", _DEFAULT_ARTIFACT))
    if not source.is_file():
        return None
    if _sha256(source) != _SHA256:
        raise RuntimeError(f"shared PhysX artifact failed checksum validation: {source}")

    target_dir = Path.home() / ".sapien" / "physx" / _VERSION
    target = target_dir / "libPhysXGpu_64.so"
    target_dir.mkdir(parents=True, exist_ok=True)
    if target.is_file() and _sha256(target) == _SHA256:
        return target

    # Copy to a process-specific temporary file and atomically publish it. This
    # is safe when several matched methods start on the same worker together.
    temporary = target_dir / f".{target.name}.{os.getpid()}.tmp"
    try:
        shutil.copyfile(source, temporary)
        if _sha256(temporary) != _SHA256:
            raise RuntimeError(f"copied PhysX cache failed checksum validation: {temporary}")
        os.replace(temporary, target)
        target.chmod(0o644)
    finally:
        temporary.unlink(missing_ok=True)
    return target
