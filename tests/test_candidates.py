"""Deterministic tests for the live failure mode; these are not experiment data."""
import contextlib
import io
import unittest
from crossword.candidates import (
    build_candidates, _validate, passages, anchors, _ready,
    MIN_POOL, MAX_RECOVERY_CALLS,
)

TOPICS = ["sports", "entertainment", "current_affairs", "other"]
TERMS = [
    ["LONDON", "TENNIS", "WICKET", "MEDAL", "LEAGUE", "COACH"],
    ["CRICKET", "RACING", "PLAYER", "GOAL", "MATCH", "TROPHY"],
    ["ACTOR", "MOVIE", "MUSIC", "ALBUM", "STUDIO", "SINGER"],
    ["DIRECTOR", "TRAILER", "OSCAR", "DRAMA", "COMEDY", "TICKET"],
    ["BUDGET", "MERGER", "TRADE", "BANK", "MARKET", "DOLLAR"],
    ["POLICY", "SENATE", "EXPORT", "IMPORT", "SHARES", "TARIFF"],
    ["FOREST", "TIGER", "OCEAN", "CLIMATE", "ENERGY", "WATER"],
    ["SATURN", "EARTH", "ROCKET", "MARS", "SPACE", "PLANET"],
]

def corpus():
    return [{"id": f"a{i}", "topic": TOPICS[i//2], "title": f"A report about {words[0]}",
             "body": ". ".join(f"{term} appeared as a named subject in the report" for term in words[1:])+"."}
            for i, words in enumerate(TERMS)]

def row_for(term, p_id):
    return {"answer":term, "clue":"Subject identified in this test report",
            "evidence_id":p_id, "familiarity":"high"}

class CandidateTests(unittest.TestCase):
    def test_exact_numbered_evidence(self):
        article=corpus()[0]
        parts=passages(article)
        c,reason=_validate(row_for("LONDON",0),article,parts,set())
        self.assertIsNone(reason)
        self.assertEqual(c.level,"headline")
        self.assertEqual(c.source_id,"a0")
        self.assertEqual(_validate(row_for("TENNIS",0),article,parts,set())[1],"answer_not_in_passage")
        self.assertEqual(_validate(row_for("LOND",0),article,parts,set())[1],"answer_not_in_passage")
        self.assertEqual(_validate(row_for("LONDON",999),article,parts,set())[1],"invalid_evidence_id")
        self.assertEqual(_validate(row_for("LONDON",0)|{"clue":"A report about London"},article,parts,set())[1],"answer_in_clue")
        self.assertEqual(_validate(row_for("LONDON",0)|{"source_id":"wrong"},article,parts,set())[1],"wrong_source")
        self.assertEqual(_validate(row_for("LONDON",0),article,parts,{"LONDON"})[1],"duplicate_answer")

    def test_quote_typography_only(self):
        article={"id":"a","topic":"sports","title":"The ‘Lions’ win",
                 "body":"Lions  won the cup."}
        item={"answer":"LIONS","clue":"Team celebrating the cup victory",
              "evidence":"Lions won the cup.","familiarity":"high"}
        self.assertIsNone(_validate(item,article,passages(article),set())[1])
        item["evidence"]="Lions won the league."
        self.assertEqual(_validate(item,article,passages(article),set())[1],"evidence_not_in_source")

    def test_recover_from_exactly_13(self):
        class Fake:
            def __init__(self): self.calls=0; self.initial=0
            def ask(self,role,prompt,payload):
                self.calls+=1
                words=TERMS[int(payload["source_id"][1:])]
                if "recovery_attempt" in payload:
                    assert payload["recovery_anchors"]
                    ids=[i for i,w in enumerate(words) if w not in payload["excluded_answers"]]
                else:
                    self.initial+=1
                    ids=list(range(2 if self.initial<=5 else 1))
                return {"candidates":[row_for(words[i],i) for i in ids]}
        fake=Fake()
        logs=io.StringIO()
        with contextlib.redirect_stdout(logs):
            result=build_candidates(fake,corpus())
        self.assertIn("pool=13", logs.getvalue())
        self.assertGreaterEqual(len(result),MIN_POOL)
        self.assertTrue(_ready(result))
        self.assertGreater(fake.calls,8)
        self.assertLessEqual(fake.calls,8+MAX_RECOVERY_CALLS)
        self.assertEqual(len(result),len({r.answer for r in result}))

    def test_bounded_failure_never_fabricates(self):
        class Fake:
            def __init__(self): self.calls=0
            def ask(self,*args):
                self.calls+=1
                return {"candidates":[row_for("FAKENEWS",0)]}
        fake=Fake()
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError,"answer_not_in_passage"):
            build_candidates(fake,corpus())
        self.assertEqual(fake.calls,8+MAX_RECOVERY_CALLS)

    def test_recovery_anchors_are_grounded_and_unique(self):
        art=corpus()[0]
        p=passages(art)
        result=anchors(p,{"LONDON"})
        self.assertTrue(result)
        self.assertNotIn("LONDON",{x["answer"] for x in result})
        for a in result:
            self.assertIn(a["answer"],p[a["evidence_id"]].upper())

if __name__=="__main__":
    unittest.main()
