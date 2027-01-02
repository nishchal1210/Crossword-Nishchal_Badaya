# News crossword engine that learns

An autonomous creator/player experiment for the dubdub AI engineering internship assignment. Python 3.12, a configurable OpenAI-compatible LLM, deterministic 9×9 crossword beam search, and an auditable online difficulty policy.

## Quickstart

```powershell
git pull origin main
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# Configure .env for your model backend before training.
python -m unittest discover -s tests -v
python -m crossword train
```

Linux/macOS: activate with `source .venv/bin/activate` and copy with `cp .env.example .env`.

The train command runs exactly five rounds (December 20–24, 2026), one day and one puzzle per round. It updates the policy after all three fixed persona plays and saves the results. Use `python -m crossword train --resume` to continue an interrupted run with the same experiment version and model settings.

### Ollama configuration for the submission run

Install Ollama and run `ollama pull qwen3:8b`. Set `OLLAMA_CONTEXT_LENGTH=16384` in the Ollama server environment. The example `.env` uses these settings for both training and evaluation:

```dotenv
GROQ_API_KEY=
LLM_BASE_URL=http://127.0.0.1:11434/v1
CREATOR_MODEL=qwen3:8b
PLAYER_MODEL=qwen3:8b
LLM_REASONING_EFFORT=none
```

Use the port configured for your server. Ollama runs inference locally and avoids hosted API quotas. Turning off reasoning leaves the completion budget available for the JSON response. The creator and player use separate prompts, and the player receives only the allowed reading and puzzle state. Keep the model settings fixed across all rounds and evaluation.

To compare the initial policy (V0) with the frozen five-round policy (V5) before the final evaluation, run:

```bash
python -m crossword preliminary
```

The preliminary comparison defaults to December 26–28, 2026. Override those dates with `--preliminary-dates YYYY-MM-DD YYYY-MM-DD YYYY-MM-DD`. Dates must be distinct from training and final dates. Both policies use the same news, candidates, and player configuration for each date. The command writes to `runs/assignment/preliminary/`, with separate baseline and learned puzzles, source manifests, and a report with per-persona scores, total loss, the percentage of plays in the 5–6 target range, and checker results. The puzzles include source links for manual clue review.

Choose three unseen news dates, including the day before you actually submit. For submission on January 2, 2027, the final run is:

```bash
python -m crossword final --submission-date 2027-01-02 --final-dates 2026-12-29 2026-12-30 2027-01-01
python check_puzzle.py runs/assignment/final/*.json
```

Final evaluates the frozen learned and initial policies with an identical candidate pool and fixed player configuration for each date. The training date, final date, and submission date options are `--train-dates` (5), `--final-dates` (3), and `--submission-date`. To run training and final evaluation together, pass the same date options to `python -m crossword all`. Use the same `--out` directory for training and evaluation when overriding the default.

## Architecture

```text
Date -> publication archive -> verified source snapshot
                                    |
                                    v
                           grounded candidate pool (LLM)
                                    |
       frozen / learned policy -> layout beam search -> valid puzzle
                                    |                    |
                                    |         three isolated persona plays
                                    |                    |
                                    +-- online update <-- actual attempts
```

* News: Guardian public date archives, validated publication metadata, a fixed reading corpus with up to two accessible complete articles per topic. Raw text is only in local ignored cache. Supply an alternative independently verified snapshot using `--news-dir PATH` with YYYY-MM-DD.json files containing objects with id, title, url, published_date, topic and body. Each snapshot needs at least two full articles for each of sports, entertainment and current affairs. Never substitute fake articles if ingestion fails.
* Creator: candidate answers and clues must be attributed to one source and include literal evidence for the answer. The model selects a numbered source passage instead of retyping a quote. Reject nonfitting lengths, duplicates, clue-answer leakage and unverifiable evidence. Log rejection counts per article. If fewer than 24 valid candidates or insufficient source/topic diversity are available, automatically make up to six targeted recovery calls on the same corpus, with real source-derived answer anchors and duplicate exclusions. Fail explicitly if the bounded recovery still cannot establish a valid pool. Human/semantic fact-checking is still needed.
* Geometry: search with perpendicular equal-letter intersections, no same-direction overlap, no side adjacency or unintended runs, exactly eight unique entries in a 9×9 grid. Number in standard reading order. A deterministic beam chooses according to predicted difficulty plus variety and intersection preferences. If the initial layout search exhausts its beam, retry at three and six times the initial width with the same constraints. The official checker validates each puzzle before and after gameplay.
* Player: each persona receives the full article text in its topic and only headlines for other topics, along with clue lengths, coordinates and previously revealed crossing letters. The server holds answers and applies guesses, miss limits (3/4/6), stopping and scoring. The model supplies a confidence rating and one guess per clue; the engine ranks the guesses and replans once after three attempts. Groq GPT-OSS supports strict JSON Schema, so every visible clue ID is required. Portable JSON backends use targeted repair for missing or malformed entries, then at most two individual requests per missing ID; valid earlier guesses are preserved, and persistent technical failures are explicit rather than counted as artificial misses. There is no memory across games or instruction to achieve a desired score.
* Learning: Beta-binomial smoothing estimates success conditional on persona, own-topic access, headline/body level, and familiarity. Only actual guesses update counts; unattempted clues are censored. Selection prefers balanced predicted scores around 5.5 and minimizes expected loss under an independent Bernoulli approximation; this is transparent policy learning, not model fine-tuning. A comparison with the frozen prior uses identical unseen date corpora/candidates.
* Reproducibility: a local cache keyed by model and exact request, frozen configuration checks, source hashes, checkpoints, and an untouched baseline. Hosted model revisions and live publisher content can still change.

## Outputs

```text
runs/assignment/
  training/round-1.json ... round-5.json
  improvement_log.json
  training_state.json
  sources/YYYY-MM-DD.json
  final/final-1.json ... final-3.json
  baseline/baseline-1.json ... baseline-3.json
  evaluation.json
  one_page.md
  usage.json
```

The final report summarizes actual plays. The assignment submission uses the three checked final puzzle JSONs, the generated improvement log, the one-page report, and this repo link. In the submission run, the final clues were reviewed against source articles after the frozen comparison. The edited puzzles were replayed with the same player, and the report records those scores separately. The sample puzzle is a test fixture.

## Limitations

Five training puzzles provide at most 120 attempted-clue observations. Correlated clues, crossing assistance, early abandonment, availability of news articles and LLM background knowledge limit inference. The player is a proxy, not a human. The final loss comparison is paired but only covers three dates. News quality and model JSON reliability are not guaranteed; errors fail loudly instead of constructing pretend results. 
