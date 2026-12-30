from pathlib import Path

import pytest

from fewerevals import __version__, cli


@pytest.fixture
def wheels(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "__file__", str(tmp_path / "src/fewerevals/cli.py"))
    folder = Path("dist")
    folder.mkdir()
    (folder / "fewerevals-0.1-py3-none-any.whl").write_bytes(b"old")
    return folder / f"fewerevals-{__version__}-py3-none-any.whl"


def test_ci_stages_only_the_current_wheel(wheels):
    wheels.write_bytes(b"current")
    cli.init(Path("evals"), ci=True)
    vendor = Path("evals/vendor")
    assert list(vendor.iterdir()) == [vendor / wheels.name]
    assert (vendor / wheels.name).read_bytes() == b"current"
    workflow = Path(".github/workflows/fewerevals.yml").read_text()
    assert f"evals/vendor/{wheels.name}" in workflow
    assert "__WHEEL__" not in workflow and "__ROOT__" not in workflow


def test_ci_rejects_stale_wheel_before_writing_files(wheels):
    with pytest.raises(ValueError, match="in dist/"):
        cli.init(Path("evals"), ci=True)
    assert not Path("evals").exists()
    assert not Path(".github").exists()
