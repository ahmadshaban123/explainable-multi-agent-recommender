"""The web page counts votes in JavaScript. These tests run that code in Node and compare
every repeat, every subset of agents and every changed sentence with the Python modules."""

import json
import re
import shutil
import subprocess

import pytest

from recommender import analysis32m
from recommender import config as C
from recommender import frontend as F
from recommender import run32m
from recommender.decision import borda, joint_top
from recommender.explain import attribute_shapley, disagreement, explain_cell
from recommender.metrics import rbo

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


@pytest.fixture(scope="module")
def data():
    return F.page_data()


def run_js(code: str, data: dict, tmp_path):
    engine = re.search(r'<script id="engine">(.*?)</script>', F.TEMPLATE.read_text(encoding="utf-8"), re.S)[1]
    script = tmp_path / "check.js"
    script.write_text(f"{engine}\nconst DATA = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n{code}", encoding="utf-8")
    done = subprocess.run(["node", str(script)], input=json.dumps(data), capture_output=True, text=True,
                          encoding="utf-8", check=True)
    return json.loads(done.stdout)


@pytest.fixture(scope="module")
def saved():
    """(user, order, wording) -> condition -> record, and the films of each user."""
    sets = run32m.load_sets()
    users = [i for i, s in enumerate(sets["sets"]) if s["role"] == "experiment"]
    cells: dict = {}
    for r in run32m.Store(run32m.RESULTS_DIR, "experiment", sets).records():
        cells.setdefault((users.index(r["set_idx"]), r["order_idx"], r["wording"]), {})[r["condition"]] = r
    return cells, [{f["movie_id"]: f for f in sets["sets"][i]["candidates"]} for i in users]


def name_of(spec) -> str:
    return "-".join(spec[slot] for slot in C.SLOTS)


def test_the_committed_page_is_current(data):
    assert F.OUT_PATH.read_text(encoding="utf-8") == F.render(data), "run python -m recommender.frontend"


def test_the_page_quotes_the_saved_analysis(data):
    out = json.loads((run32m.RESULTS_DIR / "experiment_analysis.json").read_text(encoding="utf-8"))
    evidence = data["sources"][0]["evidence"]
    assert (evidence["calls"], evidence["valid"], evidence["users"]) == (1440, 1440, 10)
    assert [c["result"] for c in evidence["checks"]] == ["PASS", "PASS", "PASS", "FAIL", "PASS"]
    assert [e["effect"] for e in evidence["effects"]] == [round(out["effects"][s]["mean"], 4) for s in C.SLOTS]


def test_every_saved_answer_is_on_the_page(data, saved):
    cells, _ = saved
    assert len(cells) == 10 * 4 * 2
    for (u, o, w), by_condition in cells.items():
        user = data["sources"][0]["users"][u]
        ids = [f["id"] for f in user["films"]]
        cell = user["answers"][f"{w}{o}"]
        assert len(cell) == len(by_condition) + 1 == 19  # the order and 18 conditions
        for r in by_condition.values():
            spec = r["levels"] or ("neutral" if r["condition"] == "neutral" else None)
            answer = cell[F.persona_code(spec)]
            assert [ids[i] for i in answer["list"]] == r["ranking"]
            assert [ids[i] for i in cell["order"]] == r["order"]
            assert (answer["says"], answer["why"]) == (r["key_trait"], r["rationale"])


@needs_node
def test_votes_credit_and_changes_match_python(data, saved, tmp_path):
    page = run_js("""
    const out = {};
    for (const s of DATA.sources) for (const [u, user] of s.users.entries()) for (const [key, cell] of Object.entries(user.answers)) {
      const id = f => user.films[f].id, start = DATA.agents.map(a => ({ on: true, code: a.code }));
      const joint = tally(ballotsOf(cell, start)), panels = {};
      for (let mask = 1; mask < 16; mask++) {
        const panel = start.map((a, i) => ({ ...a, on: !!(mask >> i & 1) }));
        panels[mask] = tally(ballotsOf(cell, panel)).top.map(id);
      }
      const changes = singleChanges(user, start).map(c => ({ kind: c.kind, agent: c.agent, slot: c.slot, top: tally(ballotsOf(cell, c.panel)).top.map(id) }));
      out[`${u}-${key}`] = {
        order: joint.order.map(f => [id(f), joint.points[f], joint.ranks[f]]), panels, changes,
        credit: credit(ballotsOf(cell, start)),
        parts: DATA.agents.map(a => sentenceParts(cell, a.code)),
        rbo: rbo(cell["0000"].list, cell["1000"].list),
      };
    }
    console.log(JSON.stringify(out));""", data, tmp_path)
    cells, films = saved
    assert len(page) == len(cells) == 80
    for (u, o, w), by_condition in cells.items():
        js = page[f"{u}-{w}{o}"]
        lists = {c: r["ranking"] for c, r in by_condition.items()}
        tie = {m: f["als_score"] for m, f in films[u].items()}
        agents = {a: lists[name_of(C.CONDITIONS[a])] for a in F.AGENTS}
        ranked = borda(agents, tie)
        assert [row[:2] for row in js["order"]] == [[r["movie_id"], r["points"]] for r in ranked]
        for (_, _, ranks), row in zip(js["order"], ranked):
            assert {F.AGENTS[int(i)]: rank for i, rank in ranks.items()} == row["ranks"]
        for mask, top in js["panels"].items():
            some = {a: agents[a] for i, a in enumerate(F.AGENTS) if int(mask) >> i & 1}
            assert top == joint_top(some, tie)

        # the explanation module knows some personas under short names of their own
        named = {name: lists[analysis32m.PERSONAS[code]] for code, name in analysis32m.EXPLAINED.items()}
        assert dict(zip(F.AGENTS, js["credit"])) == pytest.approx(explain_cell(named, films[u])["agent_shapley"])
        assert js["rbo"] == pytest.approx(rbo(named["reference"], named["flip_niche"]))
        for agent, parts in zip(F.AGENTS, js["parts"]):
            assert {C.SLOTS[p["slot"]]: p["part"] for p in parts} == pytest.approx(
                attribute_shapley(named, agent, disagreement))

        kinds = [c["kind"] for c in js["changes"]]
        assert kinds.count("off") == 4 and kinds.count("flip") == 16  # every sentence of every agent has an answer
        for c in js["changes"]:
            changed = dict(agents)
            agent = F.AGENTS[c["agent"]]
            if c["kind"] == "off":
                del changed[agent]
            else:
                spec, slot = dict(C.CONDITIONS[agent]), C.SLOTS[c["slot"]]
                spec[slot] = next(v for v in C.ATTRIBUTES[slot] if v != spec[slot])
                changed[agent] = lists[name_of(spec)]
            assert c["top"] == joint_top(changed, tie)


@needs_node
def test_the_page_shows_the_exact_prompts(data, saved, tmp_path):
    page = run_js("""
    const out = {};
    for (const s of DATA.sources) for (const [u, user] of s.users.entries()) for (const [key, cell] of Object.entries(user.answers))
      for (const code of Object.keys(cell).filter(k => /^[01]+$/.test(k))) out[`${u}-${key}-${code}`] = promptText(s, user, key, code, DATA.slots);
    console.log(JSON.stringify(out));""", data, tmp_path)
    assert len(page) == 10 * 8 * 16
    for (u, o, w), by_condition in saved[0].items():
        for r in by_condition.values():
            if r["levels"]:
                assert page[f"{u}-{w}{o}-{F.persona_code(r['levels'])}"] == r["prompt"]


def test_no_answers_no_page(tmp_path):
    with pytest.raises(SystemExit, match="No answers"):
        F.page_data(tmp_path)


def test_titles_cannot_break_out_of_the_page(data):
    evil = json.loads(json.dumps(data))
    evil["sources"][0]["users"][0]["films"][0]["title"] = "</script><script>alert(1)</script> (1999)"
    assert "</script><script>alert(1)" not in F.render(evil)
