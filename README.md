# News crossword engine that learns

An autonomous creator/player experiment for the dubdub AI engineering internship assignment. Python 3.12, a configurable OpenAI-compatible LLM, deterministic 9×9 crossword beam search, and an auditable online difficulty policy.

## Quickstart

```powershell
git pull origin main
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env locally: GROQ_API_KEY=your key. Never commit .env.
python -m unittest discover -s tests -v
python -m crossword train
```

Linux/macOS: activate with `source .venv/bin/activate` and copy with `cp .env.example .env`.

The single train command performs exactly five rounds (December 20–24, 2026), one day and one puzzle per round, updates the policy after all three fixed persona plays, and logs results. A resumed interrupted run uses `python -m crossword train --resume`. Only resume checkpoints from the identical experiment version and model configuration; an older version requires restarting all five rounds. API keys remain local or in GitHub Actions secrets. For Ollama, configure LLM_BASE_URL and CREATOR_MODEL/PLAYER_MODEL in .env; keep them unchanged for the entire experiment. The default models are Groq GPT-OSS 120B (creator) and GPT-OSS 20B (fixed player), to separate generator and solver and reduce pressure on a single free-tier quota. Rate limits may require resuming after the daily reset.

On January 3, 2027, after January 2 news is available, run:

```bash
python -m crossword final
python check_puzzle.py runs/assignment/final/*.json
```

Final evaluates the frozen learned creator and frozen initial policy on December 29, December 30 and January 2 news, with an identical candidate pool and identical player configuration. It does **not** learn from held-out scores. To run both phases consecutively once all dates exist: `python -m crossword all`. Dates are configurable using `--train-dates` (5), `--final-dates` (3), and `--submission-date`. Dates must be distinct, and the final set must include the day before submission.

### GitHub Actions

Add `GROQ_API_KEY` as a repository Actions secret. The experiment runs on a push affecting the engine and supports manual workflow dispatch. Download the `crossword-results` artifact from the run page. For final evaluation, select "Run workflow", choose `final` and provide the successful training run ID (also used to resume incomplete training runs). The workflow restores that run's artifact and uploads the new results. It never uploads raw article bodies or LLM prompt caches. Manual runs and training may consume free API quota; no fabricated fallback scores.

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

The final report is generated only from actual runs; no claim of improvement until evaluation completes. Send the three final JSON files, improvement log, one-page report and this repository link (after reviewing results). Sample fixture is only for structural tests, never training or evaluation.

## Limitations

Five training puzzles provide at most 120 attempted-clue observations. Correlated clues, crossing assistance, early abandonment, availability of news articles and LLM background knowledge limit inference. The player is a proxy, not a human. The final loss comparison is paired but only covers three dates. News quality and model JSON reliability are not guaranteed; errors fail loudly instead of constructing pretend results. 
