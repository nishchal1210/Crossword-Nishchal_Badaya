"""Bounded beam search: crossword layout is a discrete constraint problem, not an LLM task."""
from dataclasses import dataclass
from collections import Counter

SIZE=9
DIRS=((0,1),(1,0))

@dataclass(frozen=True)
class Placement:
    index:int
    row:int
    col:int
    direction:int

def cells(p,words):
    dr,dc=DIRS[p.direction]
    return [(p.row+i*dr,p.col+i*dc,ch) for i,ch in enumerate(words[p.index].answer)]

def board(placements,words):
    b={}
    for p in placements:
        for r,c,ch in cells(p,words):
            if (r,c) in b:
                old,ds=b[r,c]
                assert ch==old and p.direction not in ds
                b[r,c]=(ch,ds|{p.direction})
            else: b[r,c]=(ch,{p.direction})
    return b

def fits(p,b,words):
    dr,dc=DIRS[p.direction]
    coords=cells(p,words)
    union=list(b)+[(r,c) for r,c,_ in coords]
    if max(r for r,c in union)-min(r for r,c in union)>=SIZE or max(c for r,c in union)-min(c for r,c in union)>=SIZE: return False
    if (p.row-dr,p.col-dc) in b or (coords[-1][0]+dr,coords[-1][1]+dc) in b: return False
    crosses=0
    for r,c,ch in coords:
        if (r,c) in b:
            existing,directions=b[r,c]
            if existing!=ch or p.direction in directions: return False
            crosses+=1
        elif (r+dc,c+dr) in b or (r-dc,c-dr) in b: return False
    return crosses>0

class LayoutNotFound(RuntimeError):
    """A bounded search exhausted its beam, not a proof of infeasibility."""

def build(words,policy,width=55):
    if len(words)<8: raise ValueError("Need eight candidates")
    letter_index={}
    for i,w in enumerate(words):
        for j,ch in enumerate(w.answer): letter_index.setdefault(ch,[]).append((i,j))
    # Cache policy partial cost by selected set; geometry score rewards intersections.
    cost_cache={}
    def rank(ps):
        ids=tuple(sorted(p.index for p in ps))
        if ids not in cost_cache:
            ws=[words[i] for i in ids]
            if len(ps)==8:
                c=policy.final_cost(ws)+0.15*policy.selection_cost(ws)
            else: c=policy.selection_cost(ws)
            topics=len({w.topic for w in ws})
            cost_cache[ids]=c-0.08*topics
        occupied=sum(len(words[p.index].answer) for p in ps)
        b=board(ps,words)
        crosses=occupied-len(b)
        return cost_cache[ids]-0.08*crosses
    seeds=[(Placement(i,0,0,0),) for i,w in enumerate(words)]
    active=sorted(seeds,key=rank)[:width]
    for depth in range(1,8):
        choices={}
        for ps in active:
            b=board(ps,words)
            ids={p.index for p in ps}
            source_counts=Counter(words[i].source_id for i in ids)
            topic_counts=Counter(words[i].topic for i in ids)
            for (r,c),(ch,directions) in b.items():
                if len(directions)==2: continue
                d=1-next(iter(directions))
                dr,dc=DIRS[d]
                for i,j in letter_index[ch]:
                    w=words[i]
                    if i in ids or source_counts[w.source_id]>=2 or topic_counts[w.topic]>=4: continue
                    p=Placement(i,r-j*dr,c-j*dc,d)
                    if not fits(p,b,words): continue
                    raw=ps+(p,)
                    top=min(x.row for x in raw); left=min(x.col for x in raw)
                    new=tuple(sorted((Placement(x.index,x.row-top,x.col-left,x.direction) for x in raw),key=lambda x:x.index))
                    if new in choices: continue
                    if depth==7 and len({words[p.index].topic for p in new})<3: continue
                    choices[new]=rank(new)
        if not choices:
            raise LayoutNotFound(f"No valid layout at depth {depth+1}; increase candidate variety or beam width")
        active=sorted(choices,key=lambda p:choices[p])[:width]
    return min(active,key=rank)

def build_robust(words, policy, width=55):
    if width < 1:
        raise ValueError("Beam width must be positive")
    # Same deterministic fallback for training, learned and baseline policies.
    for trial_width in (width, width*3, width*6):
        try:
            return build(words, policy, width=trial_width)
        except LayoutNotFound as error:
            print(f"Layout search width={trial_width}: {error}", flush=True)
    raise LayoutNotFound("No valid eight-word layout after three bounded searches")

def render(placements,words,corpus,puzzle_id,day):
    b=board(placements,words)
    grid=["".join(b.get((r,c),("#",None))[0] for c in range(9)) for r in range(9)]
    starts=sorted({(p.row,p.col) for p in placements})
    nums={p:i+1 for i,p in enumerate(starts)}
    sources={a["id"]:a for a in corpus}
    entries=[]; by_id={}
    for p in sorted(placements,key=lambda p:(p.row,p.col,p.direction)):
        w=words[p.index]; wid=f"{nums[p.row,p.col]}{'A' if p.direction==0 else 'D'}"
        a=sources[w.source_id]
        entries.append({"id":wid,"direction":"across" if p.direction==0 else "down",
                        "row":p.row+1,"col":p.col+1,"answer":w.answer,"clue":w.clue,"topic":w.topic,
                        "source":{k:a[k] for k in ("title","url","published_date")}})
        by_id[wid]=w
    return {"puzzle_id":puzzle_id,"news_date":day,"grid":grid,"words":entries,"plays":[]},by_id
