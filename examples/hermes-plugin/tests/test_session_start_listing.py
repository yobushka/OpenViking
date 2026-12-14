"""Session-start catalog behavior through the external provider."""

from unittest.mock import Mock

import pytest


def make_provider(external_provider, monkeypatch, config):
    _, provider, _, _ = external_provider("listing")
    monkeypatch.setattr(provider, "_profile_config_and_env", lambda: (config, {}))
    monkeypatch.setattr(provider, "_user_space", lambda *a, **kw: "example")
    client = Mock()
    monkeypatch.setattr(provider, "_client", client)
    monkeypatch.setattr(provider, "_ensure_client", lambda: client)
    monkeypatch.setattr(provider, "_new_client", lambda: client)
    return provider, client


@pytest.mark.parametrize("value", [False, "false"])
def test_skip_listing_preserves_profile(external_provider, monkeypatch, value):
    provider, client = make_provider(external_provider, monkeypatch, {"session_start_listing": value})
    client.get.return_value = "profile text"
    first = provider.prefetch("", session_id="first")
    assert "profile text" in first and "available-memories" not in first
    assert not provider.prefetch("", session_id="first")
    assert provider.prefetch("", session_id="second") == first
    assert [call.args[0] for call in client.get.call_args_list] == ["/api/v1/content/read"] * 2


@pytest.mark.parametrize("config", [{}, {"session_start_listing": True}, {"session_start_listing": "invalid"}])
def test_catalog_by_default(external_provider, monkeypatch, config):
    provider, client = make_provider(external_provider, monkeypatch, config)
    client.get.side_effect = ["profile", [{"name": "preference.md"}], [{"name": "entity.md"}]]
    block = provider.prefetch("", session_id="first")
    assert "<available-memories>" in block
    assert block.index("preference.md") < block.index("entity.md")
    assert [c.args[0] for c in client.get.call_args_list] == ["/api/v1/content/read", "/api/v1/fs/ls", "/api/v1/fs/ls"]


@pytest.mark.parametrize("status", [404, 410])
def test_absent_profile_does_not_suppress_recall(external_provider, monkeypatch, status):
    provider, client = make_provider(external_provider, monkeypatch, {
        "session_start_listing": False, "recall_score_threshold": 0.87,
    })
    missing = RuntimeError("no profile")
    missing.response = Mock(status_code=status)
    client.get.side_effect = missing
    assert provider.prefetch("", session_id="first") == ""
    hits = [{"uri": f"viking://user/example/memories/{score}.md", "score": score,
             "abstract": f"matched {score}"} for score in (0.869, 0.870, 0.871)]
    client.post.return_value = {"memories": hits}
    block = provider.prefetch("test query for recall", session_id="first")
    assert "matched 0.869" not in block
    assert "matched 0.87\n" in block + "\n" and "matched 0.871" in block
    assert client.get.call_count == 1


def test_transient_error_retries_profile(external_provider, monkeypatch):
    provider, client = make_provider(external_provider, monkeypatch, {"session_start_listing": False})
    client.get.side_effect = [TimeoutError(), "profile text"]
    assert not provider.prefetch("", session_id="first")
    assert "profile text" in provider.prefetch("", session_id="first")
    assert client.get.call_count == 2
