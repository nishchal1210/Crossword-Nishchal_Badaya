"""Small, auditable OpenAI-compatible adapter; no secret or raw prompt in logs."""
import hashlib
import json
import os
import time
from pathlib import Path
import requests
from dotenv import load_dotenv

class LLM:
    def __init__(self, cache=".cache/llm"):
        load_dotenv()
        self.base = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
        self.key = os.getenv("GROQ_API_KEY") or os.getenv("LLM_API_KEY")
        if not self.key and "api.groq.com" in self.base:
            raise RuntimeError("Set GROQ_API_KEY in .env or your environment.")
        self.models = {r: os.getenv(r.upper()+"_MODEL", default) for r,default in (("creator","openai/gpt-oss-120b"),("player","openai/gpt-oss-20b"))}
        self.reasoning_effort = os.getenv("LLM_REASONING_EFFORT") or None
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.calls = self.hits = self.tokens = 0

    def ask(self, role, system, payload, schema=None):
        body = {"model": self.models[role],
                "messages": [{"role":"system","content":system},
                             {"role":"user","content":json.dumps(payload, ensure_ascii=False)}],
                "temperature": 0, "response_format":{"type":"json_object"},
                "max_tokens": 3072}
        # GPT-OSS on Groq supports strict JSON Schema constrained decoding.
        # Other compatible backends retain the portable JSON object mode.
        if schema is not None and "api.groq.com" in self.base and body["model"] in (
                "openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"):
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "crossword_player_guesses", "strict": True, "schema": schema}}
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort
        elif "api.groq.com" in self.base and body["model"].startswith("openai/gpt-oss"):
            body["reasoning_effort"] = "low"
        digest = hashlib.sha256(json.dumps([self.base,body],sort_keys=True).encode()).hexdigest()
        path = self.cache / (digest+".json")
        if path.exists():
            try:
                cached = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(cached,dict):
                    raise ValueError("cached response is not an object")
                self.hits += 1
                return cached
            except (OSError, ValueError):
                print("Ignoring invalid response cache entry", flush=True)
        headers = {"Authorization":f"Bearer {self.key}"} if self.key else {}
        format_repairs = 0
        def repair_format():
            nonlocal format_repairs
            format_repairs += 1
            body["messages"].append({"role":"user","content":"Return only a complete valid JSON object matching the requested fields. Use concise output without extra text."})
        for i in range(6):
            try:
                res = requests.post(self.base+"/chat/completions",json=body,headers=headers,timeout=120)
            except requests.RequestException:
                if i==5: raise
                time.sleep(min(10*2**i,90))
                continue
            if res.status_code == 429 or res.status_code >= 500:
                if i==5: raise RuntimeError(f"LLM retry budget exceeded: HTTP {res.status_code}")
                try: delay = float(res.headers.get("retry-after", "0"))
                except ValueError: delay = 0
                time.sleep(min(max(delay, 8*2**i), 120))
                continue
            if res.status_code in (400, 422) and body["response_format"]["type"]=="json_schema":
                # A rejected schema is a protocol problem, not a player miss.
                # Fall back once to portable JSON mode. The player validates
                # every key and repairs incomplete objects separately.
                detail = res.text.lower()
                if any(term in detail for term in ("schema", "response_format", "structured output", "json_validate_failed")):
                    print("Strict response format rejected; using JSON mode with application validation",flush=True)
                    body["response_format"] = {"type":"json_object"}
                    continue
            if res.status_code in (400, 422) and "json_validate_failed" in res.text.lower() and format_repairs < 2 and i < 5:
                repair_format()
                continue
            if not res.ok:
                raise RuntimeError(f"LLM request failed: HTTP {res.status_code}; check model and credentials")
            self.calls += 1
            try:
                data = res.json()
                self.tokens += (data.get("usage") or {}).get("total_tokens",0) or 0
                content = data["choices"][0]["message"]["content"]
                parsed = json.loads(content)
                if not isinstance(parsed,dict):
                    raise ValueError("expected object")
            except (ValueError, TypeError, KeyError, IndexError, AttributeError):
                if i==5 or format_repairs>=2:
                    raise RuntimeError("Model failed to return a complete JSON object after bounded repair")
                repair_format()
                continue
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(parsed,ensure_ascii=False), encoding="utf-8")
            temp.replace(path)
            return parsed
        raise RuntimeError("Unreachable")
