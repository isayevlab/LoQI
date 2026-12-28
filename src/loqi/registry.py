"""Released checkpoints and verified local caching."""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
import warnings
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

KILTHUB_DOI = "10.1184/R1/31441570"

ENV_CACHE_DIR = "LOQI_CACHE_DIR"
_CHUNK_SIZE = 1 << 20


@dataclass(frozen=True)
class ModelEntry:
    """Checkpoint URL, expected digest, and matching configuration."""

    url: str
    sha256: str
    config: str


DEFAULT_MODEL = "loqi_flow_v1.1.0"

MODELS: dict[str, ModelEntry] = {
    "loqi_flow_v1.1.0": ModelEntry(
        url="https://drive.usercontent.google.com/download?id=1UOxDPX6u0n6Ij6mvqaT6PVmEREeBjJcS&export=download&confirm=t",
        sha256="0b2acf46d71a84c963d66711ba29d04f788cfd2aa681989236f797de2eb5f9a2",
        config="loqi_flow.yaml",
    ),
    "loqi": ModelEntry(
        url="https://ndownloader.figshare.com/files/62280784",
        sha256="5ebf59836216a4249f5d856c6f3c750d86f9651acfb8745640f13ffaaeb0c007",
        config="loqi.yaml",
    ),
    "loqi_flow": ModelEntry(
        url="https://ndownloader.figshare.com/files/62280790",
        sha256="a6b44c07e80d4d020bdc971fe97da17d127c22164deb4608873cdc6719ece1ba",
        config="loqi_flow.yaml",
    ),
}


def default_cache_dir() -> Path:
    """Use ``LOQI_CACHE_DIR`` or the default ``~/.cache/loqi`` directory."""
    env = os.environ.get(ENV_CACHE_DIR)
    return Path(env).expanduser() if env else Path.home() / ".cache" / "loqi"


def sha256sum(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, dest: str | Path, *, sha256: str | None = None, progress: bool = True) -> Path:
    """Download to a temporary file, verify its digest, then replace the destination.

    Remove the temporary file if the download or verification fails.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f"{dest.name}.", suffix=".part")
    tmp = Path(tmp_name)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "loqi"})
        with os.fdopen(fd, "wb") as fh, urllib.request.urlopen(request) as response:
            length = response.headers.get("Content-Length")
            with tqdm(
                total=int(length) if length else None,
                unit="B",
                unit_scale=True,
                desc=dest.name,
                disable=not progress,
            ) as bar:
                while chunk := response.read(_CHUNK_SIZE):
                    fh.write(chunk)
                    digest.update(chunk)
                    bar.update(len(chunk))
        if sha256 is not None and digest.hexdigest() != sha256:
            raise RuntimeError(
                f"SHA-256 mismatch for {url}: expected {sha256}, got {digest.hexdigest()}. The download was discarded."
            )
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()
    return dest


def checkpoint_path(
    name_or_path: str | Path = DEFAULT_MODEL,
    cache_dir: str | Path | None = None,
    *,
    progress: bool = True,
    force: bool = False,
) -> Path:
    """Resolve a local checkpoint path or cache a registered model.

    Reuse verified files unless force=True. A failed refresh leaves the old file intact.
    """
    name = str(name_or_path)
    if name in MODELS:
        entry = MODELS[name]
        directory = Path(cache_dir).expanduser() if cache_dir is not None else default_cache_dir()
        dest = directory / f"{name}.ckpt"
        if not force and dest.is_file():
            if sha256sum(dest) == entry.sha256:
                return dest
            warnings.warn(f"{dest} does not match the expected SHA-256 digest; downloading it again.", stacklevel=2)
        return download_file(entry.url, dest, sha256=entry.sha256, progress=progress)

    path = Path(name).expanduser()
    if path.is_file():
        return path
    raise FileNotFoundError(f"{name!r} is neither a registered model ({', '.join(MODELS)}) nor an existing file.")
