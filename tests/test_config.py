from pathlib import Path

import pytest

from pocketsign import config


def test_env_roots(monkeypatch, tmp_path):
    monkeypatch.setenv("PS_DATA_ROOT", str(tmp_path / "d"))
    monkeypatch.setenv("PS_OUTPUT_ROOT", str(tmp_path / "o"))
    assert config.data_root() == tmp_path / "d"
    assert config.output_root() == tmp_path / "o"
    assert config.expand_path("${PS_DATA_ROOT}/x.hdf5") == tmp_path / "d" / "x.hdf5"


def test_defaults_are_inside_the_repo(monkeypatch):
    monkeypatch.delenv("PS_DATA_ROOT", raising=False)
    assert config.data_root() == config.REPO_ROOT / "data"


def test_unknown_variable_is_an_error():
    with pytest.raises(KeyError):
        config.expand_vars("${PS_SURELY_NOT_SET_12345}/x")


def test_corpora_and_split_paths(monkeypatch, tmp_path):
    pytest.importorskip("yaml")
    monkeypatch.setenv("PS_DATA_ROOT", str(tmp_path))
    c = config.corpora()
    assert set(c) == {"WLASL100", "MSASL100", "LSP-132", "LSA64"}
    assert {k: v["num_classes"] for k, v in c.items()} == {"WLASL100": 100, "MSASL100": 100, "LSP-132": 132,
                                                             "LSA64": 64}
    assert config.split_path("LSP-132", "test") == tmp_path / "pose96" / "LSP-132" / "combined132-96-Test.hdf5"
    assert config.split_path("WLASL100", "val").name == "WLASL100_96-Val.hdf5"


def test_load_env_file(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    env.write_text("PS_TEST_ONLY_VAR=hello\n# comment\n")
    monkeypatch.delenv("PS_TEST_ONLY_VAR", raising=False)
    config.load_env(env)
    import os

    assert os.environ["PS_TEST_ONLY_VAR"] == "hello"
    monkeypatch.delenv("PS_TEST_ONLY_VAR")
    assert Path(config.POINTS_96_CSV).is_file()
