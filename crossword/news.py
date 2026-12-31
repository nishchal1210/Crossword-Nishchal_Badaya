"""Fetch publisher archive pages and full, publicly accessible article text.

Cache stays local. No raw article bodies are written to submission outputs.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path
import hashlib
import json
from urllib.parse import urljoin, urlsplit
import requests
from bs4 import BeautifulSoup

TOPICS = {
    "sports": ("sport","football"),
    "entertainment": ("film","music","culture","tv-and-radio"),
    "current_affairs": ("world","politics","business","technology"),
    "other": ("science","environment","travel"),
}
HEADERS = {"User-Agent":"CrosswordResearch/1.0 (public news crossword assignment)"}

def get(url):
    response = requests.get(url,headers=HEADERS,timeout=25)
    response.raise_for_status()
    return BeautifulSoup(response.text,"html.parser")

def _date_path(day):
    d = date.fromisoformat(day)
    return f"/{d.year}/{d.strftime('%b').lower()}/{d.day:02d}/"

def discover(section, day):
    base = "https://www.theguardian.com"
    prefix = _date_path(day)
    soup = get(f"{base}/{section}{prefix}all")
    seen = set()
    for a in soup.find_all("a",href=True):
        url = urljoin(base,a["href"]).split("?")[0].split("#")[0]
        p = urlsplit(url)
        if p.netloc != "www.theguardian.com" or prefix not in p.path or p.path.endswith("/all") or "/live/" in p.path:
            continue
        if p.path.endswith("/") or len(p.path.split("/")[-1]) < 5 or url in seen:
            continue
        seen.add(url)
        yield url

def article(url, day, topic):
    try:
        soup = get(url)
        published = soup.find("meta",attrs={"property":"article:published_time"})
        if not published: return None
        stamp = published.get("content","")
        if datetime.fromisoformat(stamp.replace("Z","+00:00")).date().isoformat() != day:
            return None
        title = soup.find("meta",attrs={"property":"og:title"})
        title = title.get("content","").strip() if title else ""
        if not title: return None
        # Guardian article paragraphs live under this body marker.
        body = soup.select_one("#maincontent [data-gu-name='body'], [data-gu-name='body'], [itemprop='articleBody']")
        if body is None: return None
        paragraphs = [p.get_text(" ",strip=True) for p in body.find_all("p")]
        paragraphs = [p for p in paragraphs if p and not p.startswith(("Sign up","Privacy Notice","after newsletter"))]
        text = "\n".join(paragraphs)
        # Exclude live blogs and very long articles rather than silently truncate.
        if len(text.split()) < 100 or len(text.split()) > 1600: return None
        return {"id":hashlib.sha256(url.encode()).hexdigest()[:12],"topic":topic,"title":title,
                "url":url,"published_date":day,"body":text}
    except (requests.RequestException,ValueError,AttributeError):
        return None

def validate_corpus(rows,day):
    ids, urls = set(),set()
    for a in rows:
        if a["published_date"]!=day or a["topic"] not in TOPICS or not a["body"].strip() or not a["title"].strip():
            raise ValueError(f"Invalid article for {day}")
        if not a["url"].startswith("https://") or a["id"] in ids or a["url"] in urls:
            raise ValueError("Duplicate or invalid source")
        ids.add(a["id"]); urls.add(a["url"])
    if any(sum(a["topic"]==t for a in rows)<2 for t in list(TOPICS)[:3]):
        raise ValueError(f"{day}: need at least two full articles each in sports, entertainment, current affairs")
    return rows

def load_news(day, cache=".cache/news", supplied=None):
    path = Path(supplied or cache)/f"{day}.json"
    if path.exists():
        return validate_corpus(json.loads(path.read_text(encoding="utf-8")),day)
    if supplied:
        raise FileNotFoundError(path)
    result, used = [],set()
    for topic, sections in TOPICS.items():
        found = []
        for section in sections:
            try: urls = list(discover(section,day))
            except requests.RequestException: continue
            for start in range(0,min(len(urls),24),6):
                batch = [u for u in urls[start:start+6] if u not in used]
                with ThreadPoolExecutor(max_workers=4) as pool:
                    articles = list(pool.map(lambda u: article(u,day,topic),batch))
                for a in articles:
                    if a and a["url"] not in used:
                        used.add(a["url"]); found.append(a)
                    if len(found)>=2: break
                if len(found)>=2: break
            if len(found)>=2: break
        result.extend(found)
    validate_corpus(result,day)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    return result

def manifest(corpus):
    return [{k:a[k] for k in ("id","title","url","topic","published_date")}|
            {"body_sha256":hashlib.sha256(a["body"].encode()).hexdigest()} for a in corpus]
