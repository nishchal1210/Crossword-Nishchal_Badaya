"""CLI: five training rounds, frozen held-out evaluation, and machine-generated report."""
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path
import argparse
import hashlib
import json

from check_puzzle import check
from .news import load_news, manifest
from .candidates import build_candidates
from .grid import build_robust, render
from .player import all_plays
from .policy import Policy, loss
from .llm import LLM

EXPERIMENT_VERSION="v3-structured-player"

TRAIN=["2026-12-20","2026-12-21","2026-12-22","2026-12-23","2026-12-24"]
FINAL=["2026-12-29","2026-12-30","2027-01-02"]

def dump(path,x):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(x,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    temp.replace(path)

def read(path): return json.loads(Path(path).read_text(encoding="utf-8"))

def create_and_play(llm,policy,pool,news,pid,day,width):
    ps=build_robust(pool,policy,width=width)
    puzzle,by_id=render(ps,pool,news,pid,day)
    # Structural validation before any external player call (placeholder plays
    # used only for validation, never saved or scored as real attempts).
    structural=puzzle|{"plays":[{"persona":p,"attempts":[],"words_solved":0,"gave_up":False} for p in ("sports_fan","entertainment_fan","current_affairs_fan")]}
    if errors:=check(structural): raise RuntimeError(errors)
    puzzle["plays"]=all_plays(llm,puzzle,news)
    if errors:=check(puzzle): raise RuntimeError(errors)
    return puzzle,by_id

def scores(puzzle): return {g["persona"]:g["words_solved"] for g in puzzle["plays"]}
def total_loss(puzzle): return sum(loss(s) for s in scores(puzzle).values())
def policy_hash(policy): return hashlib.sha256(json.dumps(asdict(policy),sort_keys=True).encode()).hexdigest()

def training(args,llm,out):
    checkpoint=out/"training_state.json"
    if args.resume and checkpoint.exists():
        state=read(checkpoint)
        if state.get("experiment_version") != EXPERIMENT_VERSION:
            raise ValueError("Checkpoint uses a different player version; restart all five rounds for fair evaluation")
        if state["dates"]!=args.train_dates or state["models"]!=llm.models or state["beam_width"]!=args.beam_width:
            raise ValueError("Resume configuration differs from saved experiment")
        policy=Policy(**state["policy"]); log=state["log"]
    else:
        policy=Policy(); log=[]
    for index, day in enumerate(args.train_dates,1):
        if index<=len(log): continue
        print(f"Training {index}/5: {day}",flush=True)
        news=load_news(day,supplied=args.news_dir)
        pool=build_candidates(llm,news)
        puzzle,by_id=create_and_play(llm,policy,pool,news,f"train-{index}",day,args.beam_width)
        dump(out/"training"/f"round-{index}.json",puzzle)
        dump(out/"sources"/f"{day}.json",manifest(news))
        update=policy.update(puzzle["plays"],by_id)
        log.append({"round":index,"news_date":day,"scores":scores(puzzle),"loss":total_loss(puzzle),
                    "selected_features":{wid:{"topic":c.topic,"level":c.level,"familiarity":c.familiarity} for wid,c in by_id.items()},
                    "change":update})
        dump(out/"improvement_log.json",log)
        dump(checkpoint,{"experiment_version":EXPERIMENT_VERSION,"dates":args.train_dates,"models":llm.models,"beam_width":args.beam_width,"policy":asdict(policy),"log":log})
        print(f"Scores: {scores(puzzle)}, loss={total_loss(puzzle)}",flush=True)
    return policy

def evaluate(args,llm,out,policy):
    frozen=policy_hash(policy)
    comparisons=[]
    for index,day in enumerate(args.final_dates,1):
        print(f"Held-out {index}/3: {day}",flush=True)
        news=load_news(day,supplied=args.news_dir)
        pool=build_candidates(llm,news)
        final,_=create_and_play(llm,policy,pool,news,f"final-{index}",day,args.beam_width)
        dump(out/"final"/f"final-{index}.json",final)
        base,_=create_and_play(llm,Policy(),pool,news,f"baseline-{index}",day,args.beam_width)
        dump(out/"baseline"/f"baseline-{index}.json",base)
        dump(out/"sources"/f"{day}.json",manifest(news))
        comparisons.append({"date":day,"baseline":scores(base),"learned":scores(final),
                            "baseline_loss":total_loss(base),"learned_loss":total_loss(final)})
    assert frozen==policy_hash(policy)
    base_loss=sum(r["baseline_loss"] for r in comparisons)
    final_loss=sum(r["learned_loss"] for r in comparisons)
    dump(out/"evaluation.json",{"experiment_version":EXPERIMENT_VERSION,"dates":args.final_dates,"models":llm.models,"frozen_policy_sha256":frozen,
                                "comparisons":comparisons,"baseline_total_loss":base_loss,"learned_total_loss":final_loss})
    rows="\n".join(f"| {r['date']} | {list(r['baseline'].values())} | {list(r['learned'].values())} | {r['baseline_loss']} → {r['learned_loss']} |" for r in comparisons)
    verdict="improved" if final_loss<base_loss else "did not improve" if final_loss==base_loss else "performed worse"
    report=f"""# Crossword engine — methodology and results

**Objective.** Each of three fixed news-reader personas should solve 5–6 of eight clues. Loss is distance from that interval, summed over personas.

**Design.** News is collected from publication-date-verified public articles. A language model proposes grounded clue candidates. Exact-letter and adjacency constraints are enforced by beam search rather than asking an LLM to invent the grid. The player sees its topic's full articles, all other headlines, clue text, lengths and legitimately revealed letters, never solution fields. After three attempted clues it may re-rank the remaining clues. A miss streak terminates the session as required.

**Learning.** A persistent Beta-binomial model learns probabilities for persona × own/other topic × headline/body × familiarity from actual guesses. Five days update those counts automatically; unseen days use the frozen policy. Candidate selection minimizes predicted difficulty loss plus soft diversity/geometry terms. No unattempted clues are counted as failures. The model and candidate generation configuration stay fixed. We rejected free-form prompt rewriting (hard to audit) and neural fine-tuning (too little data).

**Results.** Persona order: sports, entertainment, current affairs.

| Date | Baseline scores | Learned scores | Total loss |
|---|---|---|---|
{rows}

On these three dates, the learned policy **{verdict}**: aggregate loss {base_loss} → {final_loss}. This is a small paired experiment, not statistical proof of generalization. The sampling and learning model are intentionally simple.

**Limitations.** Synthetic players have perfect access to their reading text, model prior knowledge, no genuine attention or frustration, only one replan and a deterministic stop rule. Feature labels are imperfect; crossing assistance and abandonment make independent Bernoulli probabilities approximate. Public-source article extraction and literal evidence checks do not prove semantic clue correctness. Human playtesting and independent factual audits are next steps.
"""
    (out/"one_page.md").write_text(report,encoding="utf-8")
    print(f"Held-out loss: {base_loss} -> {final_loss}",flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["train","final","all"])
    parser.add_argument("--train-dates",nargs=5,default=TRAIN)
    parser.add_argument("--final-dates",nargs=3,default=FINAL)
    parser.add_argument("--submission-date",default="2027-01-03")
    parser.add_argument("--out",default="runs/assignment")
    parser.add_argument("--news-dir",help="Optional locally prepared date-specific JSON article snapshots")
    parser.add_argument("--beam-width",type=int,default=55)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    for day in args.train_dates+args.final_dates: date.fromisoformat(day)
    if len(set(args.train_dates+args.final_dates))!=8: parser.error("Dates must be distinct")
    if args.mode!="train" and (date.fromisoformat(args.submission_date)-timedelta(days=1)).isoformat() not in args.final_dates:
        parser.error("Final dates must include the day before submission")
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    llm=LLM()
    if args.mode in ("train","all"):
        policy=training(args,llm,out)
    else:
        state=read(out/"training_state.json")
        if state.get("experiment_version") != EXPERIMENT_VERSION:
            raise ValueError("Checkpoint uses a different player version; train with the current implementation first")
        if len(state["log"])!=5 or set(state["dates"]) & set(args.final_dates): raise ValueError("Incomplete or contaminated training")
        if state["models"]!=llm.models or state["beam_width"]!=args.beam_width:
            raise ValueError("Frozen experiment configuration differs")
        policy=Policy(**state["policy"])
    if args.mode in ("final","all"): evaluate(args,llm,out,policy)
    dump(out/"usage.json",{"calls":llm.calls,"cache_hits":llm.hits,"reported_tokens":llm.tokens})

if __name__=="__main__": main()
