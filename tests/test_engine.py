import copy
import json
import unittest
from pathlib import Path
from check_puzzle import check
from crossword.candidates import Candidate
from crossword.grid import build,render
from crossword.player import reading_view,play
from crossword.policy import Policy,loss

SAMPLE=json.loads((Path(__file__).resolve().parents[1]/"sample_puzzle.json").read_text(encoding="utf-8"))

class EngineTests(unittest.TestCase):
    def test_official_sample(self):
        self.assertEqual(check(SAMPLE),[])

    def test_construct(self):
        candidates=[Candidate(w["answer"],w["clue"],w["topic"],str(i),"headline","high") for i,w in enumerate(SAMPLE["words"])]
        news=[{"id":str(i),**w["source"]} for i,w in enumerate(SAMPLE["words"])]
        placements=build(candidates,Policy(),width=1500)
        puzzle,_=render(placements,candidates,news,"test",SAMPLE["news_date"])
        puzzle["plays"]=[{"persona":x["persona"],"words_solved":0,"attempts":[],"gave_up":False} for x in SAMPLE["plays"]]
        self.assertEqual(check(puzzle),[])

    def test_persona_view(self):
        corpus=[{"title":"Sports title","body":"Sports secret body","topic":"sports"},
                {"title":"Politics title","body":"Politics secret body","topic":"current_affairs"}]
        view=reading_view(corpus,"sports_fan")
        self.assertEqual(view[0]["body"],"Sports secret body")
        self.assertNotIn("body",view[1])

    def test_stop_and_no_answer_key(self):
        class Fake:
            def ask(self,role,system,payload,schema=None):
                for clue in payload["clues"]:
                    assert "answer" not in clue and "source" not in clue
                    assert set(clue["pattern"])=={"_"}
                return {"attempts":[{"word":c["id"],"guess":""} for c in payload["clues"]]}
        results=play(Fake(),SAMPLE,[],"sports_fan")
        self.assertEqual(len(results["attempts"]),3)
        self.assertTrue(results["gave_up"])
        self.assertEqual(results["words_solved"],0)

    def test_correct_reveals_crossing(self):
        class Fake:
            def __init__(self): self.calls=0
            def ask(self,role,system,payload,schema=None):
                self.calls+=1
                if self.calls==2:
                    assert any(any(ch!="_" for ch in c["pattern"]) for c in payload["clues"])
                order=sorted(payload["clues"],key=lambda c: ["1D","2D","5D"].index(c["id"]) if c["id"] in ("1D","2D","5D") else 3)
                return {"attempts":[{"word":c["id"],"guess":"TRAILER" if c["id"]=="1D" else ""} for c in order]}
        p=play(Fake(),SAMPLE,[],"entertainment_fan")
        self.assertEqual(p["words_solved"],1)
        self.assertTrue(p["gave_up"])

    def test_learning_censored_and_frozen(self):
        c=Candidate("TEST","A clue","sports","source","body","low")
        p=Policy()
        prior=p.probability("sports_fan",c)
        other=p.probability("entertainment_fan",c)
        p.update([{"persona":"sports_fan","attempts":[{"word":"1A","guess":"TEST"}]}],{"1A":c})
        self.assertGreater(p.probability("sports_fan",c),prior)
        self.assertEqual(p.probability("entertainment_fan",c),other)
        self.assertEqual(p.games,1)
        self.assertEqual([loss(n) for n in range(9)],[5,4,3,2,1,0,0,1,2])

if __name__=="__main__": unittest.main()
