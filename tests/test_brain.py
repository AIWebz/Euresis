import json

from euresis import brain, local_llm

OLD = ["Dark matter halos have a flat core caused by self-interactions with a sharp transition at a critical radius."]


def test_repeats_and_untestable_ideas_are_caught_by_code():
    rep = {"hypothesis": "Halos have a flat core with a sharp transition at a critical radius, caused by self-interactions."}
    p = " ".join(brain.problems(rep, OLD))
    assert "repeats an earlier idea" in p and "contains no number" in p
    new = {"hypothesis": "Stellar streams inside 20 kpc show more than 3 gaps per stream from subhalos of 1e7 solar masses."}
    assert brain.problems(new, OLD) == []
    assert any("Cusp" in x for x in brain.problems({"hypothesis": "A core with a sharp transition to a cuspy profile at 2 kpc."}, []))
    assert any("competing" in x for x in brain.problems({"hypothesis": "MOND with self-interacting dark matter at 5 kpc."}, []))


def test_near_duplicate_ideas_collapse():
    assert len(brain.distinct(OLD * 5 + ["Warm particles of 3 keV erase dwarf satellites below 1e8 solar masses."])) == 2


def _scripted(replies, seen):
    def complete(role, messages, **kw):
        seen.append(messages[0]["content"])
        return {"text": replies.pop(0)}
    return complete


def test_reason_corrects_a_bad_draft_and_keeps_a_good_one():
    bad, good = {"thinking": "t", "hypothesis": OLD[0]}, {"thinking": "t", "hypothesis": "Warm particles of 3 keV erase satellites below 1e8 suns."}
    seen = []
    r = brain.reason("r", "task", "k", OLD, complete=_scripted([json.dumps(bad), json.dumps(good)], seen))
    assert r["hypothesis"] == good["hypothesis"] and r["draft_problems"] and not r["remaining_problems"]
    assert OLD[0][:100] in seen[0] and "Automatic checks found" in seen[1]
    r = brain.reason("r", "task", "k", OLD, complete=_scripted([json.dumps(good), json.dumps(bad)], []))
    assert r["hypothesis"] == good["hypothesis"]                      # a worse rewrite is rejected
    r = brain.reason("r", "task", "k", OLD, complete=_scripted([json.dumps(good), "no json"], []))
    assert r["hypothesis"] == good["hypothesis"]
    assert brain.reason("r", "task", "k", OLD, complete=_scripted(["no json"], [])) is None


def test_27b_format(monkeypatch):
    monkeypatch.setenv("EURESIS_LOCAL_SIZE", "27b")
    q = [{"role": "user", "content": "q"}]
    assert local_llm.render("S", q, None, think=True).endswith("<|im_start|>assistant\n<think>\n")
    assert local_llm.render("S", q, None, think=False).endswith("<think>\n\n</think>\n\n")
    text = ("hidden thoughts</think>\n\nProving.\n<tool_call>\n<function=prove>\n<parameter=claim>\nx**2 >= 0\n</parameter>\n"
            '<parameter=variables>\n{"x": "Real"}\n</parameter>\n</function>\n</tool_call>')
    visible, calls = local_llm.parse(text)
    assert visible == "Proving."
    assert calls == [{"name": "prove", "arguments": {"claim": "x**2 >= 0", "variables": {"x": "Real"}}}]


def test_default_is_the_fast_model(monkeypatch):
    monkeypatch.delenv("EURESIS_LOCAL_SIZE", raising=False)
    monkeypatch.setattr(local_llm, "_installed", lambda k: k in ("27b", "8b"))
    assert local_llm.size() == "8b"
    monkeypatch.setattr(local_llm, "_installed", lambda k: k == "27b")
    assert local_llm.size() == "27b"


def test_rewrite_keeps_keys_it_does_not_replace():
    bad = {"thinking": "t", "hypothesis": OLD[0], "arxiv_queries": ["sidm clusters"]}
    good = {"thinking": "t", "hypothesis": "Warm particles of 3 keV erase satellites below 1e8 suns."}
    r = brain.reason("r", "task", "k", OLD, complete=_scripted([json.dumps(bad), json.dumps(good)], []))
    assert r["hypothesis"] == good["hypothesis"] and r["arxiv_queries"] == ["sidm clusters"]


def test_busy_mark_is_set_while_writing_and_cleared_after(tmp_path, monkeypatch):
    import os
    monkeypatch.setattr(local_llm, "BUSY", tmp_path / "busy")
    seen = []
    monkeypatch.setattr(local_llm, "load", lambda **kw: object())
    monkeypatch.setattr(local_llm, "_complete", lambda *a: seen.append(local_llm.busy()) or {"text": ""})
    local_llm.complete("s", [{"role": "user", "content": "q"}])
    assert seen == [True] and not (tmp_path / "busy").exists() and not local_llm.busy()
    (tmp_path / "busy").write_text("999999999")                  # a dead process's mark is ignored
    assert not local_llm.busy()
    (tmp_path / "busy").write_text(str(os.getpid()))
    assert local_llm.busy()


def test_a_flawed_draft_gets_its_rewrite_even_when_time_is_short(monkeypatch):
    clock = iter([0, 0, 400, 400, 400, 400, 400])                    # the draft "took" 400 s of a 420 s budget
    monkeypatch.setattr(brain.time, "time", lambda: next(clock))
    bad, good = {"thinking": "t", "hypothesis": OLD[0]}, {"thinking": "t", "hypothesis": "Warm particles of 3 keV erase satellites below 1e8 suns."}
    r = brain.reason("r", "task", "k", OLD, minutes=7, complete=_scripted([json.dumps(bad), json.dumps(good)], []))
    assert r["hypothesis"] == good["hypothesis"]


def test_a_cusp_placed_far_out_is_caught_and_a_central_one_is_not():
    far = {"hypothesis": "Clusters at radii >150 kpc will show a cusp rather than a core, with 0.12 cm2/g."}
    near = {"hypothesis": "Dwarf galaxies at radii < 1 kpc show a cusp of slope 1."}
    assert any("cusp" in p.lower() for p in brain.problems(far, []))
    assert not any("cusp" in p.lower() for p in brain.problems(near, []))
