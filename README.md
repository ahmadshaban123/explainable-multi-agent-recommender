# Explainable Multi-Agent Recommender

Final project, Tel Aviv University. Several LLM agents that share one model, and differ only in a short
persona, re-rank the same 20 films. A rule in code (Borda count) combines their lists, and every
explanation is checked with counterfactual runs: change one sentence, ask again, see what moved.

![The web page: four agents and their joint top 10](docs/screenshot.png)

**See the results:** download the project and double-click [docs/index.html](docs/index.html). The page
needs no installation, server or model. It shows only answers the model really gave.

## Design

1. An ALS recommender trained on MovieLens 32M proposes 10 popular and 10 little-known films per user.
2. Each agent ranks its ten favourites **independently**. There is no discussion step: if agents read
   each other's answers, a change could no longer be traced to one sentence of one persona.
3. A Borda count combines the lists. A tie goes to the film the recommender scored higher.
4. The explanation is a template (no language model): Borda points, the Shapley value of each agent,
   and counterfactual runs.

Each persona is four sentences: three about taste and one placebo.

| Attribute | Level A | Level B |
| --- | --- | --- |
| Popularity | I mostly watch well-known, widely popular films. | I mostly watch little-known, rarely seen films. |
| Breadth | My taste spans many different genres and styles. | My taste stays within a few genres and styles. |
| Novelty | I prefer films similar to what I usually watch. | I like trying films unlike what I usually watch. |
| Placebo | My favourite colour is blue. | My favourite colour is green. |

The four agents that vote:

| Agent | Popularity | Breadth | Novelty |
| --- | --- | --- | --- |
| Reference | well-known | many | similar |
| Hidden-Gem Explorer | little-known | many | different |
| Genre Loyalist | well-known | few | different |
| Deep-Cut Fan | little-known | few | similar |

## Main experiment

10 users x 18 personas (16 combinations and 2 controls) x 4 rotated film orders x 2 prompt wordings
= **1,440 calls** to Qwen3.5-9B, which was shown how many viewers rated each film. It ran on 30 and
31 December 2026. All answers were valid, and 18 of 18 repeated calls gave the identical list.

| Sentence | Films of ten replaced | Extra distance over order noise | What happened |
|---|---:|---:|---|
| Popularity | 7.2 | 0.522 | followed: popularity fell 41.1 percentile points, for 10 of 10 users |
| Genres | 0.6 | 0.003 | not followed: the lists did not get narrower (p 0.246) |
| New things | 0.6 | 0.002 | followed, but barely |
| Favourite colour (placebo) | 0.3 | 0.000 | no effect |

- **Explanations.** Undoing a sentence that an explanation blames moved the list back 175 of 196 times
  (89%, the bar was 80%).
- **The model's own reason is not evidence.** Agents named the popularity taste in 1,250 of 1,280 lists,
  whatever moved them (no better than habit, p 1.000).
- **How the popularity sentence works.** Largely as a sort by the number of ratings shown.
- **Place in the prompt** matters for first place: 59% went to one of the first five films shown, which
  is why every list is asked in four orders.

Full report: [experiment_summary.md](results/main_ml32m/experiment_summary.md).

The model and the form of the question were chosen with trial runs on one separate user, by a rule
written before the last trial. Those runs are in the
[pilot repository](https://github.com/wardelias/explainable-multi-agent-recommender-PILOT).

## Run it

Python 3.12 or newer is recommended.

```bash
pip install -r requirements.txt
python -m pytest -q                                 # the tests, no model needed
python -m recommender.analysis32m experiment        # recompute the report from the saved answers
python -m recommender.frontend                      # rebuild docs/index.html
```

To run the model again you need a GPU with about 20 GB of memory. [The notebook](notebooks/run_32m.ipynb)
does it on Kaggle with two T4s, in two sessions
([open it in Kaggle](https://www.kaggle.com/notebooks/welcome?src=https://github.com/ahmadshaban123/explainable-multi-agent-recommender/blob/main/notebooks/run_32m.ipynb&accelerator=nvidiaTeslaT4)).
The saved answers are already complete, so `python -m recommender.run32m experiment` asks nothing.
To start over, give it an empty folder with `--out`.

`python -m recommender.data32m` rebuilds the candidate lists from MovieLens 32M. They are committed, so
the steps above do not need the download.

| Folder or file | What it holds |
| --- | --- |
| `recommender/data32m.py`, `als.py` | Candidate lists for the ten users |
| `recommender/personas.py`, `prompts.py`, `schema.py` | Personas, the two prompt wordings, the answer format |
| `recommender/llm.py`, `agent.py`, `run32m.py` | The shared model, one agent, the experiment loop |
| `recommender/decision.py`, `explain.py`, `metrics.py` | Borda, Shapley, explanation, list measures |
| `recommender/analysis32m.py`, `stats.py` | The statistics, written before any answer existed |
| `recommender/frontend.py`, `frontend.html` | The web page |
| `results/` | Candidate lists, every answer with its prompt, analysis |

## Status and plan

| Date (work plan) | Step | State |
| --- | --- | --- |
| 26 January 2027 | Full trial run, final conditions fixed | trial runs done; the team and supervisors still have to confirm the conditions |
| 7 February 2027 | Progress report | next |
| 23 February 2027 | Main experiment | run early, 30 and 31 December 2026 |
| 9 March 2027 | Analysis | first version done |
| 23 March 2027 | Interface | first version: the web page |
| 2 April 2027 | Usability test | |
| 30 April 2027 | Final report and poster | |

**Open question.** Two of the three taste sentences hardly move the lists. Whether to reword them and run
again, or to report this as a result, is for the team and the supervisors.

## Data

MovieLens data is not committed. The candidate lists are derived from MovieLens 32M and shared under that
dataset's conditions: research use, no commercial use without permission, and no suggestion that GroupLens
endorses this project. Publications cite F. M. Harper and J. A. Konstan (2015),
[doi:10.1145/2827872](https://doi.org/10.1145/2827872).

## Team

- Ahmad Shaban
- Ward Elias
- Eden Abu-Hashim
