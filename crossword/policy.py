"""Online Bayesian difficulty calibration from actual attempts, not target-score fabrication."""
from dataclasses import asdict, dataclass, field

PERSONAS = {"sports_fan":("sports",3),"entertainment_fan":("entertainment",4),
            "current_affairs_fan":("current_affairs",6)}

def loss(score): return max(0,5-score,score-6)

@dataclass
class Policy:
    # Beta pseudo-counts by persona and feature class. Only observed attempts update.
    counts: dict = field(default_factory=dict)
    games: int = 0

    @staticmethod
    def key(persona,c):
        return "|".join((persona,"own" if PERSONAS[persona][0]==c.topic else "other",c.level,c.familiarity))

    def probability(self,persona,c):
        own = PERSONAS[persona][0]==c.topic
        p = (0.79 if own else 0.54) if c.level=="headline" else (0.65 if own else 0.28)
        p += 0.10 if c.familiarity=="high" else -0.05
        wins, trials = self.counts.get(self.key(persona,c),[0,0])
        return (5*p+wins)/(5+trials)

    def update(self,plays,by_id):
        before = asdict(self)
        # Deep copy before mutating.
        before["counts"] = {k:list(v) for k,v in self.counts.items()}
        changes = []
        for play in plays:
            persona = play["persona"]
            for attempt in play["attempts"]:
                c = by_id[attempt["word"]]
                key = self.key(persona,c)
                p0 = self.probability(persona,c)
                w,n = self.counts.get(key,[0,0])
                correct = int(attempt["guess"]==c.answer)
                self.counts[key]=[w+correct,n+1]
                changes.append({"feature":key,"correct":bool(correct),"before":round(p0,4),
                                "after":round(self.probability(persona,c),4)})
        self.games+=1
        return {"before":before,"after":asdict(self),"observations":changes,
                "rationale":"Calibrate persona/knowledge/salience success probabilities from attempted clues; unattempted clues are censored."}

    def selection_cost(self,words):
        # Compare expected difficulty against proportionate target until eight words placed.
        # Soft topic floor: variety, not fixed quotas.
        target = 5.5*len(words)/8
        errors = []
        for persona in PERSONAS:
            probs = [self.probability(persona,w) for w in words]
            errors.append((sum(probs)-target)**2)
        imbalance = sum(max(0,sum(c.topic==topic for c in words)-3)**2 for topic in ("sports","entertainment","current_affairs","other"))
        return sum(errors)+0.4*imbalance

    def final_cost(self,words):
        # Poisson-binomial loss, penalizes both too-easy and too-hard outcomes.
        total=0
        for persona in PERSONAS:
            distribution=[1.]
            for c in words:
                p=self.probability(persona,c)
                nxt=[0.]*(len(distribution)+1)
                for k,v in enumerate(distribution):
                    nxt[k]+=v*(1-p); nxt[k+1]+=v*p
                distribution=nxt
            total+=sum(loss(k)*v for k,v in enumerate(distribution))
        return total
