# explainable-multi-agent-recommender
final project for High Tech
# Explainable Multi-Agent Recommender

A research pilot exploring how AI agents with different recommendation priorities can collaboratively refine movie recommendations and explain their final choices.

## Project Goal

The pilot investigates how agent priorities affect movie selection, agreement, and recommendation explanations.

The planned pipeline uses an Alternating Least Squares (ALS) recommender to generate 20 candidate movies for a user. AI agents then evaluate these candidates and discuss their choices to produce a final list of 10 movies.

## Recommendation Pipeline

1. Prepare MovieLens ratings and movie metadata.
2. Train an ALS recommendation model.
3. Generate the top 20 candidate movies for a selected user.
4. Ask each agent to evaluate the same candidates independently.
5. Run a structured discussion between the agents.
6. Select the final top 10 movies and record the reasoning.
7. Compare the final list with the original ALS ranking and individual agent rankings.

## Agent Roles

The initial pilot considers three agent roles:

| Agent | Main priority |
| --- | --- |
| Neutral | Prioritize alignment with the user's observed preferences. |
| Niche | Favor less popular movies that remain relevant to the user. |
| Novelty | Favor relevant movies that introduce variety beyond the user's viewing history. |

These roles are experimental instructions. Their definitions and scoring rules will be documented before evaluation.

Agents work from the supplied user history, candidate list, and available metadata. The user does not need to participate in the discussion.

## Research Questions

- How do different agent priorities affect movie rankings?
- How does discussion change the agents' initial selections?
- What trade-offs emerge between preference alignment, popularity, and novelty?
- How does the final selection compare with the ALS baseline?
- Are the explanations consistent with the supplied evidence and selection rules?

## Evaluation Plan

The pilot will compare:

- The original ALS top 10.
- Each agent's independent top 10.
- The final top 10 selected after discussion.

Planned evaluation includes:

- Ranking overlap and changes.
- Recommendation accuracy using held-out interactions.
- Item popularity and novelty.
- Diversity within the selected list.
- Explanation consistency and evidence support.
- Model calls, token usage, and runtime.

Exact metrics and experimental settings will be specified before running the evaluation.

## Reproducibility

Each experiment should record:

- Dataset version and data split.
- Selected user IDs and candidate movie IDs.
- ALS parameters and random seed.
- Language model name and generation settings.
- Agent prompts and their versions.
- Initial rankings, discussion messages, and final selections.
- Evaluation results and execution costs.

## Data and Credentials

MovieLens data should be obtained from its official source and used according to its usage terms.

Do not commit API keys, credentials, or private user data. Keep secrets in environment variables and exclude local data files and generated experiment outputs from version control where appropriate.

## Project Status

Initial pilot setup. This README describes the intended design; implementation and experimental results will be added as development progresses.

## Team

- Ahmad Shaban
- Ward Elias
- Eden Abu-Hashim
