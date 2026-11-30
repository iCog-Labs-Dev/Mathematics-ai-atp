"""Fail closed on missing or altered files in the selected serving release."""

import hashlib
import json
import sys
from pathlib import Path

REPO = "iCogLabs-Dev/Lean-Proof-Search-Checkpoints"
REVISION = "1a48c749c9b2ec4b0f20d087998569243198db92"
VERSION = "v1.0.3"
MANIFEST_SHA256 = "bafeb8c930ac1d6837e12afc5dc3f06ccfc589bc3efaa9c7605028cdc04e1223"


def verify_release(root):
    root = Path(root).resolve(strict=True)
    raw = (root / "release.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("The serving release manifest differs from the pinned v1.0.3 release.")
    manifest = json.loads(raw)
    if manifest["version"] != VERSION:
        raise ValueError("The serving release version differs.")
    for name, expected in manifest["files"].items():
        path = (root / name).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Invalid serving release path: {name}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if path.stat().st_size != expected["size"] or digest.hexdigest() != expected["sha256"]:
            raise ValueError(f"Serving release file differs: {name}")
    return manifest


if __name__ == "__main__":
    verify_release(sys.argv[1])
