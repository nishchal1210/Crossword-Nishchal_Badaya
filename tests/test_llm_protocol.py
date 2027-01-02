"""Mock HTTP tests for strict response format, bounded fallbacks and cache."""
import copy
import json
import os
import tempfile
import unittest
from unittest.mock import patch
from crossword.llm import LLM
from crossword.player import guess_schema

class Response:
    def __init__(self, status, body):
        self.status_code=status
        self.ok=200<=status<300
        self.body=body
        self.text=json.dumps(body)
        self.headers={}
    def json(self):
        return self.body

def success(content):
    return Response(200, {"choices":[{"message":{"content":content}}],"usage":{"total_tokens":42}})

class LLMProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env=patch.dict(os.environ, {"GROQ_API_KEY":"fake-test-key",
            "LLM_BASE_URL":"https://api.groq.com/openai/v1",
            "PLAYER_MODEL":"openai/gpt-oss-20b","CREATOR_MODEL":"openai/gpt-oss-120b"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.llm=LLM(self.tmp.name)
        self.schema=guess_schema([{"id":"1D"}])

    def test_strict_schema_and_cache(self):
        data={"guesses":{"1D":{"guess":"","confidence":"unsure"}}}
        with patch("crossword.llm.requests.post",return_value=success(json.dumps(data))) as post:
            self.assertEqual(self.llm.ask("player","test",{},schema=self.schema),data)
            body=post.call_args.kwargs["json"]
            self.assertEqual(body["response_format"]["type"],"json_schema")
            self.assertTrue(body["response_format"]["json_schema"]["strict"])
            self.assertEqual(body["response_format"]["json_schema"]["schema"],self.schema)
            self.assertEqual(self.llm.ask("player","test",{},schema=self.schema),data)
            self.assertEqual(post.call_count,1)

    def test_fallback_only_for_schema_rejection(self):
        captured=[]
        responses=iter([Response(400,{"error":{"message":"response_format json_schema unsupported"}}),
                        success('{"guesses":{}}')])
        def call(*args,**kwargs):
            captured.append(copy.deepcopy(kwargs["json"]))
            return next(responses)
        with patch("crossword.llm.requests.post",side_effect=call):
            self.assertEqual(self.llm.ask("player","test",{},schema=self.schema),{"guesses":{}})
        self.assertEqual([x["response_format"]["type"] for x in captured],["json_schema","json_object"])

    def test_malformed_json_retry(self):
        with patch("crossword.llm.requests.post",side_effect=[success("not json"),success('{"candidates":[]}')]) as post:
            self.assertEqual(self.llm.ask("creator","test",{}),{"candidates":[]})
            self.assertEqual(post.call_count,2)

    def test_ollama_reasoning_effort_override(self):
        with patch.dict(os.environ, {"LLM_BASE_URL":"http://localhost:11434/v1",
                                     "CREATOR_MODEL":"qwen3:8b",
                                     "LLM_REASONING_EFFORT":"none"}):
            ollama = LLM(self.tmp.name)
        with patch("crossword.llm.requests.post", return_value=success('{"candidates":[]}')) as post:
            self.assertEqual(ollama.ask("creator","test",{}),{"candidates":[]})
        self.assertEqual(post.call_args.kwargs["json"]["reasoning_effort"], "none")

    def test_auth_failure_not_treated_as_player_miss(self):
        with patch("crossword.llm.requests.post",return_value=Response(401,{"error":{"message":"unauthorized"}})) as post:
            with self.assertRaisesRegex(RuntimeError,"HTTP 401"):
                self.llm.ask("player","test",{},schema=self.schema)
            self.assertEqual(post.call_count,1)
