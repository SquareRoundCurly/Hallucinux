"""Fetch missing pinned SmolLM2 files or verify an existing local copy offline."""

import argparse
import hashlib
import json
import stat
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

from neural_vm.graft_pins import FILES, MODEL_ID, REVISION, SIZES

DEFAULT = Path(__file__).resolve().parents[1] / "artifacts/graft/base"
SOURCE = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}"


class HTTPSRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("refusing a non-HTTPS model redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def verify(path, name):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"{path} must be a regular file")
    if info.st_size != SIZES[name]:
        raise ValueError(f"unexpected file size for {name}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != FILES[name]:
            raise ValueError(f"SHA-256 mismatch for {name}")


def download(path):
    name = path.name
    opener = build_opener(HTTPSRedirect())
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as temp:
        with opener.open(f"{SOURCE}/{name}", timeout=90) as response:
            while block := response.read(1024 * 1024):
                if temp.tell() + len(block) > SIZES[name]:
                    raise ValueError(f"oversized response for {name}")
                temp.write(block)
        temp.close()
        staged = Path(temp.name)
        verify(staged, name)
        # Atomic publication without replacing a file created by another writer.
        path.hardlink_to(staged)


def prepare(directory, *, check):
    if not check:
        directory.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = directory / name
        try:
            verify(path, name)
        except FileNotFoundError:
            if check:
                raise
            download(path)
    return {"model": MODEL_ID, "revision": REVISION, "sha256": FILES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--check", action="store_true", help="never download or modify files")
    args = parser.parse_args()
    try:
        report = prepare(args.output, check=args.check)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Could not prepare pretrained model. {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
