import pytest

from audio_tool.common import model_store

pytestmark = pytest.mark.network


@pytest.mark.parametrize("name", ["htdemucs", "htdemucs_ft-vocals", "whisper-large-v3"])
def test_download_into_temp_home_verifies(name, tmp_path, monkeypatch):
    monkeypatch.setenv("AUDIO_TOOL_HOME", str(tmp_path))
    path = model_store.download(name, None)
    assert path.is_relative_to(tmp_path)
    assert model_store.verify(name) == []
    assert model_store.ensure_present(name) == path
