"""Exercise the language model installer without a network or pretrained model."""

import hashlib
import importlib.util
import io
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "prepare_graft", Path(__file__).resolve().parents[1] / "scripts/prepare_graft.py"
)
setup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(setup)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    data = b"tiny pinned weights"
    monkeypatch.setattr(setup, "FILES", {"demo": hashlib.sha256(data).hexdigest()})
    monkeypatch.setattr(setup, "SIZES", {"demo": len(data)})
    monkeypatch.setattr(setup, "build_opener", lambda *_: pytest.fail("unexpected network"))
    return tmp_path / "model", data


def respond(monkeypatch, response):
    class Fake:
        def open(self, url, *, timeout):
            assert url == f"https://huggingface.co/{setup.MODEL_ID}/resolve/{setup.REVISION}/demo"
            assert timeout > 0
            return io.BytesIO(response)

    monkeypatch.setattr(setup, "build_opener", lambda *_: Fake())


def test_offline_never_downloads_or_writes(cache):
    path, data = cache
    with pytest.raises(FileNotFoundError):
        setup.prepare(path, check=True)
    assert not path.exists()
    path.mkdir()
    (path / "demo").write_bytes(data)
    assert setup.prepare(path, check=True) == setup.prepare(path, check=False)


def test_install_and_recheck(monkeypatch, cache):
    path, data = cache
    respond(monkeypatch, data)
    report = setup.prepare(path, check=False)
    assert report["revision"] == setup.REVISION
    assert list(path.iterdir()) == [path / "demo"]
    assert (path / "demo").read_bytes() == data
    assert setup.prepare(path, check=True) == report


@pytest.mark.parametrize("kind", ["oversized", "truncated", "wrong hash"])
def test_bad_download_never_published(monkeypatch, cache, kind):
    path, data = cache
    cases = {"oversized": data + b"x", "truncated": data[:-1], "wrong hash": data[::-1]}
    respond(monkeypatch, cases[kind])
    with pytest.raises(ValueError):
        setup.prepare(path, check=False)
    assert not list(path.iterdir())


@pytest.mark.parametrize("symlink", [True, False])
def test_existing_bad_file_and_symlink_are_untouched(cache, symlink):
    path, data = cache
    path.mkdir()
    dest = path / "demo"
    if symlink:
        source = path.parent / "other"
        source.write_bytes(data)
        dest.symlink_to(source)
    else:
        dest.write_bytes(data[::-1])
    with pytest.raises(ValueError):
        setup.prepare(path, check=False)
    assert dest.is_symlink() == symlink
    assert dest.read_bytes() == (data if symlink else data[::-1])


def test_reject_http_downgrade():
    with pytest.raises(ValueError, match="non-HTTPS"):
        setup.HTTPSRedirect().redirect_request(None, None, 302, "", {}, "http://example.test/a")
