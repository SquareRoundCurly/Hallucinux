"""Fetch missing pinned language files or verify an existing local copy offline."""

import argparse
import hashlib
import json
import stat
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

from neural_vm import graft_qwen_pins as qwen
from neural_vm.graft_pins import FILES, MODEL_ID, REVISION, SIZES

DEFAULT = Path(__file__).resolve().parents[1] / "artifacts/graft/base"


class HTTPSRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("refusing a non-HTTPS model redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def verify(path, name, sizes, files):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"{path} must be a regular file")
    if info.st_size != sizes[name]:
        raise ValueError(f"unexpected file size for {name}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != files[name]:
            raise ValueError(f"SHA-256 mismatch for {name}")


def download(path, source, sizes, files):
    name = path.name
    opener = build_opener(HTTPSRedirect())
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as temp:
        with opener.open(f"{source}/{name}", timeout=90) as response:
            while block := response.read(1024 * 1024):
                if temp.tell() + len(block) > sizes[name]:
                    raise ValueError(f"oversized response for {name}")
                temp.write(block)
        temp.close()
        staged = Path(temp.name)
        verify(staged, name, sizes, files)
        # Atomic publication without replacing a file created by another writer.
        path.hardlink_to(staged)


def prepare(directory, *, check, use_qwen=False):
    model, revision, files, sizes = (
        (qwen.MODEL_ID, qwen.REVISION, qwen.FILES, qwen.SIZES)
        if use_qwen
        else (MODEL_ID, REVISION, FILES, SIZES)
    )
    if not check:
        directory.mkdir(parents=True, exist_ok=True)
    for name in files:
        path = directory / name
        try:
            verify(path, name, sizes, files)
        except FileNotFoundError:
            if check:
                raise
            download(path, f"https://huggingface.co/{model}/resolve/{revision}", sizes, files)
    return {"model": model, "revision": revision, "sha256": files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--qwen", action="store_true", help="use Goal 012 Qwen2.5-0.5B")
    parser.add_argument("--check", action="store_true", help="never download or modify files")
    args = parser.parse_args()
    try:
        default = DEFAULT.parents[1] / "goal012/base" if args.qwen else DEFAULT
        report = prepare(args.output or default, check=args.check, use_qwen=args.qwen)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Could not prepare pretrained model. {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
