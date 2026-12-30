from euresis import dm_think, local_llm


def test_searches_what_it_needs_when_search_phrases_are_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(local_llm, "available", lambda: True)
    monkeypatch.setattr(local_llm, "chat_active", lambda: False)
    monkeypatch.setattr(dm_think.brain, "reason", lambda *a, **k: {
        "thinking": "t", "hypothesis": "GD-1 has a gap from a 1e7 Msun subhalo at 5-10 kpc.",
        "needs": ["GD-1 subhalo mass estimates", "stream velocity dispersion"]})
    asked = []
    monkeypatch.setattr(dm_think, "search_papers", lambda q, n, *a: asked.append(q) or [])
    monkeypatch.setattr(dm_think.time, "sleep", lambda s: None)
    monkeypatch.setattr(dm_think, "THINK", tmp_path / "thinking.md")
    monkeypatch.setattr(dm_think.dm, "log", lambda *a, **k: None)
    st = {"done": {}, "tried": {}}
    e = dm_think.think(st, minutes=5, echo=lambda *a: None)
    assert list(dict.fromkeys(asked)) == ["GD-1 subhalo mass estimates", "stream velocity dispersion"]
    assert e["hypothesis"].startswith("GD-1") and (tmp_path / "thinking.md").exists()
