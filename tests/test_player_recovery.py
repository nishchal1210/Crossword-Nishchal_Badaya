"""Regression tests for omitted clue IDs and strict response contracts."""
import contextlib
import io
import json
import unittest
from pathlib import Path
from crossword.player import collect_guesses, guess_schema, play, public_clues
from check_puzzle import check

SAMPLE = json.loads((Path(__file__).resolve().parents[1]/"sample_puzzle.json").read_text(encoding="utf-8"))

def payload():
    clues = public_clues(SAMPLE["words"], {w["id"] for w in SAMPLE["words"]}, {})
    return {"persona":"sports_fan", "news_date":SAMPLE["news_date"],
            "reading":[{"title":"headline"}], "clues":clues}

def entry(guess="", confidence="unsure"):
    return {"guess":guess,"confidence":confidence}

class PlayerRecoveryTests(unittest.TestCase):
    def test_schema_requires_every_exact_id(self):
        clauses = payload()["clues"]
        schema = guess_schema(clauses)
        self.assertEqual(schema["required"], ["guesses"])
        inner = schema["properties"]["guesses"]
        self.assertEqual(inner["required"], [c["id"] for c in clauses])
        self.assertFalse(inner["additionalProperties"])
        self.assertTrue(all(not x["additionalProperties"] for x in inner["properties"].values()))

    def test_partial_response_repair_preserves_first_guess(self):
        class Fake:
            def __init__(self): self.calls=[]
            def ask(self, role, system, data, schema=None):
                ids = [c["id"] for c in data["clues"]]
                self.calls.append(ids)
                assert schema["properties"]["guesses"]["required"] == ids
                assert all("answer" not in c for c in data["clues"])
                assert data["reading"] == [{"title":"headline"}]
                if len(self.calls)==1:
                    return {"guesses":{"1D":entry("TRAILER","high"), "invented":entry()}}
                # Return only a genuine response to the remaining clues.
                return {"guesses":{i:entry() for i in ids}}
        f=Fake()
        with contextlib.redirect_stdout(io.StringIO()):
            result=collect_guesses(f,payload())
        self.assertEqual(len(f.calls),2)
        self.assertNotIn("1D",f.calls[1])
        self.assertEqual(result[0],("1D","TRAILER"))
        self.assertEqual(len(result),8)

    def test_targeted_then_single_repair(self):
        class Fake:
            def __init__(self): self.calls=[]
            def ask(self, role, system, data, schema=None):
                ids=[c["id"] for c in data["clues"]]
                self.calls.append(ids)
                if len(self.calls)==1:
                    return {"guesses":{i:entry() for i in ids[2:]}}
                if len(self.calls)==2:
                    return {"guesses":{ids[0]:{"guess":None,"confidence":"unsure"},ids[1]:entry()}}
                return {"guesses":{i:entry() for i in ids}}
        f=Fake()
        with contextlib.redirect_stdout(io.StringIO()):
            result=collect_guesses(f,payload())
        self.assertEqual(len(result),8)
        self.assertEqual(len(f.calls[1]),2)
        self.assertEqual(len(f.calls[2]),1)

    def test_persistent_failure_bounded_no_fake_answers(self):
        class Fake:
            def __init__(self): self.calls=0
            def ask(self, *args, **kwargs):
                self.calls+=1
                return {"guesses":{}}
        f=Fake()
        data=payload()
        data["clues"]=data["clues"][:2]
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError,"persona=sports_fan"):
            collect_guesses(f,data)
        self.assertEqual(f.calls,6) # initial + targeted + two tries per missing id

    def test_complete_schema_play_checks_official_format(self):
        class Fake:
            def ask(self, role, system, data, schema=None):
                return {"guesses":{c["id"]:entry() for c in data["clues"]}}
        f=Fake()
        with contextlib.redirect_stdout(io.StringIO()):
            results=[play(f,SAMPLE,[],p) for p in ("sports_fan","entertainment_fan","current_affairs_fan")]
        self.assertEqual([len(r["attempts"]) for r in results],[3,4,6])
        self.assertEqual(check(SAMPLE|{"plays":results}),[])
        self.assertTrue(all(r["gave_up"] for r in results))

if __name__=="__main__": unittest.main()
