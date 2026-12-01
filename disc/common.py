"""Shared paths, pinned dependency loading, and atomic stage outputs."""

from contextlib import contextmanager
import fcntl
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def blob_sha(value):
    return hashlib.sha256(value).hexdigest()


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def check_sha(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"{path}: SHA-256 {actual}, expected {expected}")
    return actual


@contextmanager
def atomic_path(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".write-") as room:
        temporary = Path(room) / path.name
        yield temporary
        temporary.replace(path)


def save(path, value):
    with atomic_path(path) as temp:
        temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@contextmanager
def stage_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def protocol():
    return read(CONFIGS / "protocol.json")


def specification(domain):
    return read(CONFIGS / f"{domain}.json")


def install_upstream(path):
    info = protocol()["upstream"]
    with stage_lock(path.parent):
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=path.parent, prefix=".upstream-") as temp:
                clone = Path(temp) / "checkout"
                subprocess.run(["git", "clone", "--quiet", "--no-checkout", info["repository"], str(clone)], check=True)
                subprocess.run(["git", "-C", str(clone), "checkout", "--quiet", "--detach", info["revision"]], check=True)
                verify_upstream(clone)
                clone.rename(path)
        verify_upstream(path)


def verify_upstream(path):
    info = protocol()["upstream"]
    if not path.is_dir():
        raise ValueError(f"Pinned checkout missing at {path}. Run the upstream command first.")
    revision = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if revision != info["revision"]:
        raise ValueError(f"{path}: expected upstream revision {info['revision']}")
    for name, sha in info["files"].items():
        check_sha(path / name, sha)


def load_upstream(path):
    verify_upstream(path)
    path = path.resolve()
    sys.path.insert(0, str(path))
    try:
        util = importlib.import_module("util")
        model = importlib.import_module("model.mtgnn")
        if Path(util.__file__).resolve() != path / "util.py" or Path(model.__file__).resolve() != path / "model/mtgnn.py":
            raise ValueError("A different util or model module is already loaded")
    finally:
        sys.path.pop(0)
    return util, model.gtnet
