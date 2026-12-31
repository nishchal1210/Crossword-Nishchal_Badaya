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
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.calls = self.hits = self.tokens = 0

    def ask(self, role, system, payload):
        body = {"model": self.models[role],
                "messages": [{"role":"system","content":system},
                             {"role":"user","content":json.dumps(payload, ensure_ascii=False)}],
                "temperature": 0, "response_format":{"type":"json_object"},
                "max_tokens": 3072}
        if "api.groq.com" in self.base and body["model"].startswith("openai/gpt-oss"):
            body["reasoning_effort"] = "low"
        digest = hashlib.sha256(json.dumps([self.base,body],sort_keys=True).encode()).hexdigest()
        path = self.cache / (digest+".json")
        if path.exists():
            self.hits += 1
            return json.loads(path.read_text(encoding="utf-8"))
        headers = {"Authorization":f"Bearer {self.key}"} if self.key else {}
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
            if not res.ok:
                raise RuntimeError(f"LLM request failed: HTTP {res.status_code}; check model and credentials")
            self.calls += 1
            data = res.json()
            self.tokens += data.get("usage",{}).get("total_tokens",0)
            content = data["choices"][0]["message"]["content"]
            try:
                parsed = json.loads(content)
                if not isinstance(parsed,dict): raise ValueError("expected object")
            except (ValueError, TypeError):
                if i==5: raise RuntimeError("Model failed to return a JSON object")
                continue
            path.write_text(json.dumps(parsed,ensure_ascii=False), encoding="utf-8")
            return parsed
        raise RuntimeError("Unreachable")
