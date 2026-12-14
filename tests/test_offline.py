"""Offline runs: tokenizers load from the cached snapshot folder, so transformers does not query
the Hub (it does for tokenizers loaded by Hub id, even when cached: jobs 9397915_0-3)."""

import huggingface_hub

from utils.models import local_if_offline


def test_online_keeps_the_hub_id(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    assert local_if_offline("meta-llama/Llama-Guard-3-1B") == "meta-llama/Llama-Guard-3-1B"
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    assert local_if_offline("meta-llama/Llama-Guard-3-1B") == "meta-llama/Llama-Guard-3-1B"


def test_offline_uses_the_cached_snapshot(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    calls = {}

    def fake(repo, local_files_only):
        calls["args"] = (repo, local_files_only)
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    assert local_if_offline("meta-llama/Llama-Guard-3-1B") == str(tmp_path)
    assert calls["args"] == ("meta-llama/Llama-Guard-3-1B", True)  # never downloads
    assert local_if_offline(str(tmp_path)) == str(tmp_path)  # a local folder stays as it is


def test_offline_without_cache_falls_back_to_the_id(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    def missing(repo, local_files_only):
        raise FileNotFoundError(repo)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", missing)
    assert local_if_offline("org/not-cached") == "org/not-cached"
