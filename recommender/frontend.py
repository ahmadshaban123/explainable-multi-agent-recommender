"""Build the project's web page from the saved answers.

    python -m recommender.frontend        # writes docs/index.html

The page is one file and needs no server and no model. Every list on it is an answer the
model really gave. When someone switches an agent off or changes one of its sentences, the
page looks up the saved answer for that persona and counts the votes again, with the same
rule as recommender.decision. tests/test_frontend.py checks the page's results against that module.

The page is recommender/frontend.html with the data below in place of its /*DATA*/ marker and the
fonts in place of /*FONTS*/, so it also works offline.
"""

import argparse
import base64
import json
from pathlib import Path

from recommender import config as C
from recommender import run32m
from recommender.prompts import SYSTEM_PROMPT, user_prompt

TEMPLATE = Path(__file__).with_name("frontend.html")
OUT_PATH = C.ROOT / "docs" / "index.html"
FONTS = {"Sofia Sans": "sofia-sans", "Sofia Sans Extra Condensed": "sofia-sans-extra-condensed"}  # OFL licence

# Display order: the two agents that like well-known films, then the two that like little-known ones.
AGENTS = ("reference", "genre_loyalist", "hidden_gem", "deep_cut")

# How each persona sentence is named on the page: row label, then the two levels.
LABELS = {
    "niche": ("Popularity", "well-known", "little-known"),
    "narrow": ("Genres", "many", "few"),
    "novelty": ("New things", "familiar", "different"),
    "colour": ("Favourite colour", "blue", "green"),
}


def persona_code(spec) -> str:
    """'0000' is the Reference; a 1 marks a flipped sentence, in the order of C.SLOTS."""
    if spec is None:
        return "none"
    if spec == "neutral":
        return "neutral"
    return "".join("0" if spec[slot] == C.REFERENCE[slot] else "1" for slot in C.SLOTS)


class _Hole(str):
    """A placeholder that stays as it is where the prompt formats a number."""

    def __format__(self, spec: str) -> str:
        return str(self)


def prompt_template(wording: str, version: str, with_genres: bool = False, ratings: bool = False) -> str:
    """The prompt with {h0}.. for history, {t0}.. for taste, {c0}/{g0}/{n0}.. for the candidates."""
    return user_prompt([{"title": f"{{h{i}}}"} for i in range(C.HISTORY_LEN)],
                       [f"{{t{i}}}" for i in range(len(C.SLOTS))],
                       [{"title": f"{{c{i}}}", "genres": [f"{{g{i}}}"], "n_ratings": _Hole(f"{{n{i}}}")}
                        for i in range(C.N_POPULAR + C.N_LONG_TAIL)],
                       wording, version, ["{genres}"] if with_genres else None, ratings=ratings)


def user_case(cset: dict, runs: list[dict], score: str, title=lambda t: t, genres: str = "") -> dict:
    """One user: history, the 20 films (best recommender score first) and every saved answer."""
    films = sorted(cset["candidates"], key=lambda f: (-f[score], f["movie_id"]))  # = Borda tie-break order
    index = {f["movie_id"]: i for i, f in enumerate(films)}
    answers: dict = {}
    for r in runs:
        if not r["valid"]:
            continue
        cell = answers.setdefault(f"{r['wording']}{r['order_idx']}", {"order": [index[m] for m in r["order"]]})
        spec = r["levels"] or ("neutral" if r["condition"] == "neutral" else None)
        cell[persona_code(spec)] = {"list": [index[m] for m in r["ranking"]],
                                    "says": r["key_trait"], "why": r["rationale"]}
    return {
        "id": int(cset["user_id"]), "genres": genres,
        "history": [title(h["title"]) for h in cset["history"]],
        "films": [{"id": int(f["movie_id"]), "title": title(f["title"]), "genres": f["genres"],
                   "ratings": int(f["n_ratings"]), "pct": round(f["pop_pct"], 1),
                   "popular": f["group"] == "popular"} for f in films],
        "answers": dict(sorted(answers.items())),
    }


def evidence(folder: Path) -> dict | None:
    """The experiment's results the page quotes, from the analysis saved by recommender.analysis32m."""
    path = folder / "experiment_analysis.json"
    if not path.exists():
        return None
    out = json.loads(path.read_text(encoding="utf-8"))
    texts = ("Changing the popularity sentence changes the list more than reshuffling the films does.",
             "Changing the favourite colour does no more than reshuffling the films.",
             "Agents told to like little-known films do pick less popular films.",
             "The reason an agent names is the sentence that moved its list.",
             "Undoing a sentence that an explanation blames moves the list back.")
    results = out["faithfulness"]
    assert len(texts) == len(results), "recommender.analysis32m changed its faithfulness checks"
    return {
        "calls": out["health"]["calls"], "users": out["health"]["users"], "valid": out["health"]["valid"],
        "effects": [{"slot": s, "effect": round(out["effects"][s]["mean"], 4)} for s in C.SLOTS],
        "popularity": {"mainstream": round(out["popularity"]["well-known personas"], 1),
                       "niche": round(out["popularity"]["little-known personas"], 1)},
        "checks": [{"text": text, "result": {True: "PASS", False: "FAIL"}.get(passed, "UNCLEAR"), "evidence": seen}
                   for text, (_, passed, seen) in zip(texts, results)],
    }


def sources(folder: Path = run32m.RESULTS_DIR) -> list[dict]:
    """The experiment's users with every saved answer. Users without any answer are left out."""
    sets, how = run32m.load_sets(), run32m.RUNS["experiment"]
    records = run32m.Store(folder, "experiment", sets).records()
    if not records:
        return []
    users = [user_case(s, mine, "als_score", run32m.tidy_title, ", ".join(run32m.favourite_genres(s)))
             for i, s in enumerate(sets["sets"]) if (mine := [r for r in records if r["set_idx"] == i])]
    return [{
        "id": "experiment", "short": "Similar viewers", "name": "Similar viewers (ALS)",
        "about": "films liked by people with similar ratings, learned from 32 million ratings (ALS).",
        "dataset": "MovieLens 32M", "model": how.model, "of": None,
        "prompts": {w: prompt_template(w, "v2_no_example", how.genres, how.ratings) for w in C.WORDINGS},
        "ratings": how.ratings, "users": users, "evidence": evidence(folder),
    }]


def page_data(folder: Path = run32m.RESULTS_DIR) -> dict:
    found = sources(folder)
    if not found:
        raise SystemExit(f"No answers in {folder}. Run python -m recommender.run32m experiment first.")
    return {
        "system": SYSTEM_PROMPT,
        "slots": [{"id": s, "label": LABELS[s][0], "levels": LABELS[s][1:],
                   "sentences": [C.ATTRIBUTES[s][C.REFERENCE[s]],
                                 next(v for k, v in C.ATTRIBUTES[s].items() if k != C.REFERENCE[s])]}
                  for s in C.SLOTS],
        "agents": [{"id": a, "name": C.DEMO_AGENTS[a], "code": persona_code(C.CONDITIONS[a])} for a in AGENTS],
        "sources": found,
    }


def font_css() -> str:
    faces = []
    for family, name in FONTS.items():
        font = base64.b64encode((TEMPLATE.parent / "fonts" / f"{name}.woff2").read_bytes()).decode()
        faces.append(f"@font-face {{ font-family: '{family}'; font-weight: 1 1000; font-display: swap; "
                     f"src: url(data:font/woff2;base64,{font}) format('woff2'); }}")
    return "\n".join(faces)


def render(data: dict) -> str:
    template = TEMPLATE.read_text(encoding="utf-8")
    assert template.count("/*DATA*/") == template.count("/*FONTS*/") == 1
    # "<" is escaped so that no title or rationale can close the script tag
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace("/*FONTS*/", font_css()).replace("/*DATA*/", payload)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = page_data()
    args.out.write_text(render(data), encoding="utf-8", newline="\n")
    print(f"Saved {args.out} ({args.out.stat().st_size / 1024:.0f} KB): "
          + ", ".join(f"{s['name']} with {len(s['users'])} users and {s['model'].split('/')[-1]}" for s in data["sources"]))


if __name__ == "__main__":
    main()
