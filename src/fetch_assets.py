"""Retrieve revision-pinned study assets and verify their archived checksums."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import time
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "experiments" / "arc-challenge-pilot"


def sha256(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def fetch(entry, directory, offline):
    relative = Path(entry["name"])
    url = urlparse(entry["url"])
    if (relative.is_absolute() or ".." in relative.parts or url.scheme != "https"
            or url.netloc != "huggingface.co" or entry["revision"] not in url.path.split("/")):
        raise ValueError(f"Invalid asset manifest entry: {entry['name']}")
    target = directory / relative
    expected_size = entry["bytes"]
    expected_digest = entry["sha256"]

    def verify(path):
        if path.stat().st_size != expected_size or sha256(path) != expected_digest:
            raise ValueError(f"Size or SHA-256 mismatch: {path}")

    if target.is_file():
        verify(target)
        print(f"Verified {target}")
        return
    if offline:
        raise FileNotFoundError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    if not partial.exists() or partial.stat().st_size != expected_size:
        for attempt in range(3):
            result = subprocess.run(
                ["curl", "--fail", "--location", "--silent", "--show-error",
                 "--proto", "=https", "--proto-redir", "=https",
                 "--connect-timeout", "20", "--speed-time", "90", "--speed-limit", "512",
                 "--continue-at", "-", "--output", str(partial), entry["url"]],
                check=False,
            )
            if result.returncode == 0:
                break
            if attempt == 2:
                result.check_returncode()
            time.sleep(2)
    verify(partial)
    partial.replace(target)
    print(f"Downloaded and verified {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", choices=("dataset", "model", "all"), default="all")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache" / "assets")
    parser.add_argument("--offline", action="store_true", help="verify cached assets")
    args = parser.parse_args()
    selected = ("dataset", "model") if args.assets == "all" else (args.assets,)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    with (args.cache_dir / ".asset-fetch.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        for kind in selected:
            manifest = json.loads((RECORD / f"{kind}-sources.json").read_bytes())
            for entry in manifest:
                fetch(entry, args.cache_dir / kind, args.offline)


if __name__ == "__main__":
    main()
