#!/usr/bin/env python3
"""ask-shihaz: an agentic-RAG pipeline over my own commits, rendered as an animated SVG.

Each night it picks a question, retrieves recent commits with BM25, reranks them
for relevance, recency and diversity, writes a cited answer with an LLM (Groq),
and validates every citation against the retrieved commits. A draft that cites
something it did not retrieve is rejected and regenerated. The SVG replays the
whole run: question, retrieval, rerank, streamed answer, validation.

Standard library only.

Usage:
    GITHUB_TOKEN=... GROQ_API_KEY=... python ask_shihaz.py --user shihaz6 --out dist/ask.svg
    python ask_shihaz.py --commits sample_commits.json --out ask.svg   # offline
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import math
import os
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------- corpus

GRAPHQL_URL = "https://api.github.com/graphql"
COMMITS_QUERY = """
query($login: String!, $since: GitTimestamp!) {
  user(login: $login) {
    repositories(first: 20, ownerAffiliations: OWNER, privacy: PUBLIC,
                 orderBy: {field: PUSHED_AT, direction: DESC}) {
      nodes {
        name
        isFork
        defaultBranchRef { target { ... on Commit {
          history(first: 80, since: $since) { nodes { oid messageHeadline committedDate } }
        } } }
      }
    }
  }
}
"""
NOISE = re.compile(r"^(merge\b|update \.gitignore|initial commit|wip\b|test$|tests?$)", re.I)


@dataclass(frozen=True)
class Commit:
    repo: str
    sha: str
    date: str
    message: str

    @property
    def text(self) -> str:
        return f"{self.repo.replace('-', ' ').replace('_', ' ')} {self.message}"


def _post_json(url: str, payload: dict, headers: dict, timeout: int = 60) -> dict:
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={
        "Content-Type": "application/json", "User-Agent": "ask-shihaz", **headers})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def fetch_commits(user: str, token: str, days: int) -> list[Commit]:
    since = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = _post_json(GRAPHQL_URL, {"query": COMMITS_QUERY, "variables": {"login": user, "since": since}},
                         {"Authorization": f"bearer {token}"})
    if "errors" in payload:
        raise RuntimeError(payload["errors"])
    commits = []
    for repo in payload["data"]["user"]["repositories"]["nodes"]:
        branch = repo.get("defaultBranchRef") or {}
        history = ((branch.get("target") or {}).get("history") or {}).get("nodes", [])
        if repo["isFork"] or repo["name"].lower() == user.lower():
            continue
        commits += [Commit(repo["name"], n["oid"][:7], n["committedDate"][:10], n["messageHeadline"])
                    for n in history]
    return commits


def clean_corpus(commits: list[Commit], exclude: set[str]) -> list[Commit]:
    seen, kept = set(), []
    for c in commits:
        key = (c.repo, c.message.lower())
        if c.repo in exclude or NOISE.match(c.message.strip()) or len(c.message) < 12 or key in seen:
            continue
        seen.add(key)
        kept.append(c)
    return kept


# ------------------------------------------------------------------ questions

@dataclass(frozen=True)
class Question:
    text: str
    expansion: str          # query expansion: words the planner adds to the search
    recency_weight: float   # how much "lately" matters for this question


QUESTIONS = (
    Question("what did he ship this week?", "add feat fix live new release frontend", 2.2),
    Question("what is he building in reinforcement learning?",
             "rl reinforcement ppo dqn policy agent learner reward training environment actor critic", 0.6),
    Question("what has he built for AI research agents?",
             "agent research report sources search briefing verify claim confidence publisher llm", 0.6),
    Question("what changed in his backends lately?",
             "api server backend endpoint redis cache key limit database lock version invoice", 1.0),
    Question("how does he test his work?", "test tests unit check verify fake proxy vectors", 0.5),
)


def pick_question(day: dt.date) -> Question:
    return QUESTIONS[day.toordinal() % len(QUESTIONS)]


# ------------------------------------------------------------------ retrieval

STOP = set("a an and the of to in on for with by is are be his he what has have did this week "
           "lately how does do its it at from as".split())


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP and len(t) > 1]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.4, b: float = 0.75):
        self.docs = [tokens(d) for d in docs]
        self.k1, self.b = k1, b
        self.avg = sum(map(len, self.docs)) / max(1, len(self.docs))
        n = len(self.docs)
        df: dict[str, int] = {}
        for d in self.docs:
            for t in set(d):
                df[t] = df.get(t, 0) + 1
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query: list[str], i: int) -> float:
        doc = self.docs[i]
        total = 0.0
        for t in query:
            f = doc.count(t)
            if f:
                total += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(doc) / self.avg))
        return total


@dataclass
class Hit:
    commit: Commit
    bm25: float
    rerank: float = 0.0


def retrieve(corpus: list[Commit], question: Question, k: int) -> list[Hit]:
    index = BM25([c.text for c in corpus])
    query = tokens(question.text + " " + question.expansion)
    hits = [Hit(c, index.score(query, i)) for i, c in enumerate(corpus)]
    newest = max(c.date for c in corpus)
    for h in hits:  # small recency prior so ties go to recent work
        age = (dt.date.fromisoformat(newest) - dt.date.fromisoformat(h.commit.date)).days
        h.bm25 += 0.15 * question.recency_weight * math.exp(-age / 7)
    return sorted(hits, key=lambda h: -h.bm25)[:k]


def rerank(hits: list[Hit], question: Question, top: int) -> list[Hit]:
    """Relevance x recency, then greedy diversity so one repo cannot fill every slot."""
    newest = max(h.commit.date for h in hits)
    best = max(h.bm25 for h in hits) or 1.0
    for h in hits:
        age = (dt.date.fromisoformat(newest) - dt.date.fromisoformat(h.commit.date)).days
        h.rerank = h.bm25 / best + 0.25 * question.recency_weight * math.exp(-age / 10)
    # Only relevant hits compete for diversity, so it never promotes an off-topic commit.
    floor = 0.4 * max(h.rerank for h in hits)
    chosen, pool = [], sorted((h for h in hits if h.rerank >= floor), key=lambda h: -h.rerank)
    while pool and len(chosen) < top:
        used = [c.commit.repo for c in chosen]
        pick = max(pool, key=lambda h: h.rerank - 0.35 * used.count(h.commit.repo))
        chosen.append(pick)
        pool.remove(pick)
    for h in sorted(hits, key=lambda h: -h.rerank):   # top up if too few were relevant
        if len(chosen) >= top:
            break
        if h not in chosen:
            chosen.append(h)
    return chosen


# ----------------------------------------------------------------- generation

SYSTEM_PROMPT = (
    "You answer a question about a developer named Shihaz using ONLY the numbered commits given. "
    "Write 2 or 3 short sentences, 45 words at most, in the third person ('he'). "
    "Put a citation such as [2] right after each claim, using only the numbers given. "
    "Do not add facts, opinions or praise that the commits do not state. "
    "Plain text only: no markdown, no lists, no quotes.")
CITATION = re.compile(r"\[(\d+)\]")


def strip_prefix(message: str) -> str:
    message = re.sub(r"^(feat|fix|docs?|test|tests|chore|refactor|frontend|web|live \w+)\s*:\s*",
                      "", message, flags=re.I)
    message = re.sub(r"\s*\([\w./-]+\)$", "", message).strip(" -")
    first = message.split(" ", 1)[0]
    if len(first) > 1 and first[0].isupper() and first[1:].islower():
        message = message[0].lower() + message[1:]   # keep acronyms such as PPO intact
    return message


def extractive_answer(top: list[Hit]) -> str:
    """No-LLM fallback: the retrieved commits themselves, cited, grouped by repo."""
    sentences = []
    for repo in dict.fromkeys(h.commit.repo for h in top):
        items = [f"{strip_prefix(h.commit.message)} [{i}]" for i, h in enumerate(top, 1) if h.commit.repo == repo]
        sentences.append(f"In {repo}: {'; '.join(items)}.")
    return " ".join(sentences)


def llm_answer(question: Question, top: list[Hit], key: str, model: str, feedback: str = "") -> str:
    listing = "\n".join(f"[{i}] {h.commit.repo} ({h.commit.date}): {h.commit.message}"
                        for i, h in enumerate(top, 1))
    user = f"Question: {question.text}\n\nCommits:\n{listing}"
    if feedback:
        user += f"\n\nYour previous draft was rejected: {feedback} Write it again."
    body = {"model": model, "temperature": 0.2, "max_completion_tokens": 700,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]}
    if model.startswith("openai/gpt-oss"):
        body["reasoning_effort"] = "low"
    reply = _post_json("https://api.groq.com/openai/v1/chat/completions", body,
                       {"Authorization": f"Bearer {key}"})
    return " ".join((reply["choices"][0]["message"].get("content") or "").split())


def validate(answer: str, n_sources: int) -> str | None:
    """Return why the draft fails, or None if every claim is cited from the retrieved set."""
    if not answer:
        return "it was empty."
    cited = [int(c) for c in CITATION.findall(answer)]
    if not cited:
        return "it had no citations."
    bad = sorted({c for c in cited if not 1 <= c <= n_sources})
    if bad:
        verb = "was" if len(bad) == 1 else "were"
        return f"it cited {', '.join(f'[{b}]' for b in bad)}, which {verb} not retrieved."
    for sentence in re.split(r"(?<=[.!?])\s+", answer.strip()):
        if sentence and not CITATION.search(sentence):
            return f"the sentence '{sentence[:40]}...' has no citation."
    if len(answer.split()) > 70:
        return "it was longer than 70 words."
    return None


@dataclass
class Answer:
    text: str
    model: str
    rejected: list[str] = field(default_factory=list)          # why each draft failed
    rejected_drafts: list[tuple[str, str]] = field(default_factory=list)  # (draft, reason) shown in the SVG

    @property
    def citations(self) -> list[int]:
        return [int(c) for c in CITATION.findall(self.text)]


def generate(question: Question, top: list[Hit], key: str | None, model: str, tries: int = 3) -> Answer:
    rejected: list[str] = []
    drafts: list[tuple[str, str]] = []
    if key:
        feedback = ""
        for _ in range(tries):
            try:
                draft = llm_answer(question, top, key, model, feedback)
            except Exception as error:  # network or API failure: fall back below
                rejected.append(f"API error: {error}")
                break
            feedback = validate(draft, len(top)) or ""
            if not feedback:
                return Answer(draft, model.split("/")[-1] + " via Groq", rejected, drafts)
            rejected.append(feedback)
            drafts.append((draft, feedback))
    return Answer(extractive_answer(top), "extractive (no LLM)", rejected, drafts)


# --------------------------------------------------------------------- render

PALETTE = {"bg": "#0d1117", "panel": "#11161d", "line": "#21262d", "text": "#e6edf3",
           "muted": "#7d8590", "dim": "#484f58", "accent": "#c87533", "hot": "#f0a35e", "ok": "#3fb950"}
W, PAD = 860, 20
LEFT_X, LEFT_W = PAD, 418
RIGHT_X = PAD + LEFT_W + 14
RIGHT_W = W - RIGHT_X - PAD
ROW_H, ROWS_Y = 30, 142
CHAR_W = 7.2           # monospace 12px advance, used for wrapping and truncation
LOOP = 19.0
FONT = "ui-monospace,SFMono-Regular,Menlo,Consolas,'DejaVu Sans Mono',monospace"


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def clip(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def wrap(words: list[str], width: int) -> list[list[str]]:
    lines, current = [], []
    for w in words:
        if current and len(" ".join(current + [w])) > width:
            lines.append(current)
            current = []
        current.append(w)
    return lines + ([current] if current else [])


class Timeline:
    """Builds CSS keyframes from event times in seconds on a looping timeline."""

    def __init__(self, total: float):
        self.total = total
        self.css: list[str] = []
        self._n = 0

    def _pct(self, t: float) -> str:
        return f"{100 * min(max(t, 0), self.total) / self.total:.3f}%"

    def animate(self, events: list[tuple[float, str]], timing: str = "linear") -> str:
        self._n += 1
        name = f"k{self._n}"
        body = "".join(f"{self._pct(t)}{{{css}}}" for t, css in sorted(events))
        self.css.append(f"@keyframes {name}{{{body}}}")
        return f"animation:{name} {self.total:.2f}s {timing} infinite"

    def appear(self, t: float, fade: float = 0.15, prop: str = "opacity", until: float | None = None) -> str:
        """Fade in at t, stay until until (default: the loop's fade-out). Use fill-opacity on tspans."""
        end = self.total - 0.9 if until is None else until
        return self.animate([(0, f"{prop}:0"), (t, f"{prop}:0"), (t + fade, f"{prop}:1"),
                             (end, f"{prop}:1"), (end + 0.4, f"{prop}:0"), (self.total, f"{prop}:0")])


class Renderer:
    def __init__(self, question: Question, hits: list[Hit], top: list[Hit], answer: Answer,
                 corpus_size: int, repos: int, days: int, today: dt.date):
        self.q, self.hits, self.top, self.answer = question, hits, top, answer
        self.corpus_size, self.repos, self.days, self.today = corpus_size, repos, days, today
        self.tl = Timeline(LOOP + (3.6 if answer.rejected_drafts else 0.0))
        self._extra: list[str] = []

    # --- stages
    def _title(self) -> str:
        dots = "".join(f'<circle cx="{PAD + 6 + i * 16}" cy="20" r="5" fill="{c}"/>'
                       for i, c in enumerate(("#ff5f57", "#febc2e", "#28c840")))
        return (f'{dots}<text x="{W / 2}" y="24" class="t m" text-anchor="middle">ask-shihaz '
                f'<tspan class="d">— agentic RAG over my own commits</tspan></text>'
                f'<text x="{W - PAD}" y="24" class="s d" text-anchor="end">nightly · {self.today}</text>'
                f'<line x1="0" y1="40" x2="{W}" y2="40" stroke="{PALETTE["line"]}"/>')

    def _question(self) -> str:
        text = self.q.text
        chars = "".join(
            f'<tspan style="{self.tl.appear(0.6 + i * 0.045, 0.01, "fill-opacity")}">{esc(ch)}</tspan>' for i, ch in enumerate(text))
        caret_t = 0.6 + len(text) * 0.045
        caret = (f'<rect x="{PAD + 18 + (len(text) + 0.3) * CHAR_W}" y="56" width="7" height="14" '
                 f'fill="{PALETTE["accent"]}" style="{self.tl.animate([(0, "opacity:1"), (caret_t, "opacity:1"), (caret_t + 0.3, "opacity:0"), (self.tl.total, "opacity:0")], "step-end")}"/>')
        return (f'<text x="{PAD}" y="68" class="b"><tspan fill="{PALETTE["accent"]}">›</tspan> '
                f'<tspan class="t">{chars}</tspan></text>{caret}')

    def _stages(self, times: dict[str, float]) -> str:
        out, x = [], PAD
        for i, (name, t) in enumerate(times.items()):
            w = len(name) * CHAR_W + 22
            on = self.tl.animate([(0, f"fill:{PALETTE['panel']};stroke:{PALETTE['line']}"),
                                  (t, f"fill:{PALETTE['panel']};stroke:{PALETTE['line']}"),
                                  (t + 0.2, f"fill:#2a1b10;stroke:{PALETTE['accent']}"),
                                  (self.tl.total - 0.9, f"fill:#2a1b10;stroke:{PALETTE['accent']}"),
                                  (self.tl.total - 0.5, f"fill:{PALETTE['panel']};stroke:{PALETTE['line']}")])
            txt = self.tl.animate([(0, f"fill:{PALETTE['dim']}"), (t, f"fill:{PALETTE['dim']}"),
                                   (t + 0.2, f"fill:{PALETTE['hot']}"), (self.tl.total - 0.9, f"fill:{PALETTE['hot']}"),
                                   (self.tl.total - 0.5, f"fill:{PALETTE['dim']}")])
            out.append(f'<rect x="{x}" y="84" width="{w}" height="20" rx="10" stroke-width="1" style="{on}"/>'
                       f'<text x="{x + w / 2}" y="98" class="s" text-anchor="middle" style="{txt}">{name}</text>')
            x += w
            if i < len(times) - 1:
                out.append(f'<text x="{x + 10}" y="98" class="s d" text-anchor="middle">→</text>')
                x += 20
        return "".join(out)

    def _rows(self, t_retrieve: float, t_rerank: float, cite_times: dict[int, list[float]]) -> str:
        rank_of = {id(h): i for i, h in enumerate(self.top)}
        rest = [h for h in self.hits if id(h) not in rank_of]
        final_slot = {id(h): i for i, h in enumerate(self.top + rest)}
        best = max(h.bm25 for h in self.hits) or 1.0
        out = [f'<text x="{LEFT_X}" y="{ROWS_Y - 10}" class="s d">RETRIEVED · BM25 over '
               f'{self.corpus_size} commits · {self.repos} repos · {self.days} days</text>']
        for i, h in enumerate(self.hits):
            y0, y1 = ROWS_Y + i * ROW_H, ROWS_Y + final_slot[id(h)] * ROW_H
            chosen = id(h) in rank_of
            move = self.tl.animate([(0, "transform:translateY(0px)"), (t_rerank + 0.1, "transform:translateY(0px)"),
                                    (t_rerank + 0.9, f"transform:translateY({y1 - y0}px)"),
                                    (self.tl.total - 0.5, f"transform:translateY({y1 - y0}px)"),
                                    (self.tl.total - 0.01, "transform:translateY(0px)")], "ease-in-out")
            appear_t = t_retrieve + 0.15 + i * 0.12
            fade = self.tl.animate([(0, "opacity:0"), (appear_t, "opacity:0"), (appear_t + 0.2, "opacity:1"),
                                    (t_rerank + 0.3, "opacity:1"),
                                    (t_rerank + 0.9, f"opacity:{1 if chosen else 0.28}"),
                                    (self.tl.total - 0.9, f"opacity:{1 if chosen else 0.28}"), (self.tl.total - 0.5, "opacity:0")])
            bar_w = 46 * h.bm25 / best
            bar = self.tl.animate([(0, "transform:scaleX(0)"), (appear_t, "transform:scaleX(0)"),
                                   (appear_t + 0.5, "transform:scaleX(1)"), (self.tl.total - 0.5, "transform:scaleX(1)"),
                                   (self.tl.total - 0.01, "transform:scaleX(0)")], "ease-out")
            parts = [f'<g style="{move}"><g style="{fade}">',
                     f'<rect x="{LEFT_X}" y="{y0}" width="{LEFT_W}" height="{ROW_H - 4}" rx="5" fill="{PALETTE["panel"]}"/>']
            if chosen:
                n = rank_of[id(h)] + 1
                chip = self.tl.appear(t_rerank + 0.8)
                parts.append(f'<g style="{chip}"><rect x="{LEFT_X + 6}" y="{y0 + 6}" width="22" height="14" rx="3" '
                             f'fill="{PALETTE["accent"]}"/><text x="{LEFT_X + 17}" y="{y0 + 17}" class="s" '
                             f'text-anchor="middle" fill="{PALETTE["bg"]}" font-weight="700">{n}</text></g>')
                for t in cite_times.get(n, []):
                    pulse = self.tl.animate([(0, "opacity:0"), (t - 0.01, "opacity:0"), (t, "opacity:0.9"),
                                             (t + 0.9, "opacity:0"), (self.tl.total, "opacity:0")], "ease-out")
                    parts.append(f'<rect x="{LEFT_X}" y="{y0}" width="{LEFT_W}" height="{ROW_H - 4}" rx="5" fill="none" '
                                 f'stroke="{PALETTE["hot"]}" stroke-width="1.5" style="{pulse}"/>')
            parts.append(f'<text x="{LEFT_X + 36}" y="{y0 + 12}" class="s t">{esc(clip(h.commit.message, 46))}</text>'
                         f'<text x="{LEFT_X + 36}" y="{y0 + 23}" class="x d">{esc(clip(h.commit.repo, 24))} · '
                         f'{h.commit.sha} · {h.commit.date}</text>'
                         f'<rect x="{LEFT_X + LEFT_W - 56}" y="{y0 + 10}" width="46" height="4" rx="2" fill="{PALETTE["line"]}"/>'
                         f'<rect x="{LEFT_X + LEFT_W - 56}" y="{y0 + 10}" width="{bar_w:.1f}" height="4" rx="2" '
                         f'fill="{PALETTE["accent"]}" style="transform-origin:{LEFT_X + LEFT_W - 56}px 0;{bar}"/>'
                         f'<text x="{LEFT_X + LEFT_W - 10}" y="{y0 + 24}" class="x d" text-anchor="end">{h.bm25:.2f}</text>'
                         f'</g></g>')
            out.append("".join(parts))
        return "".join(out)

    def _answer(self, t_start: float) -> tuple[str, dict[int, list[float]], float]:
        words = self.answer.text.split()
        lines = wrap(words, int((RIGHT_W - 24) / CHAR_W))
        out = [f'<text x="{RIGHT_X}" y="{ROWS_Y - 10}" class="s d">ANSWER · {esc(self.answer.model)}</text>',
               f'<rect x="{RIGHT_X}" y="{ROWS_Y}" width="{RIGHT_W}" height="{8 * ROW_H - 4}" rx="6" '
               f'fill="{PALETTE["panel"]}"/>']
        cite_times: dict[int, list[float]] = {}
        t = t_start
        for draft, reason in self.answer.rejected_drafts[:1]:   # replay the first rejected draft
            t = self._rejected(draft, reason, t)
        step = min(0.09, 4.2 / max(1, len(words)))
        for li, line in enumerate(lines):
            spans = []
            for w in line:
                t += step
                parts = re.split(r"(\[\d+\])", w)
                for p in parts:
                    if not p:
                        continue
                    m = CITATION.fullmatch(p)
                    if m:
                        cite_times.setdefault(int(m.group(1)), []).append(t)
                        spans.append(f'<tspan class="c" style="{self.tl.appear(t, 0.05, "fill-opacity")}">{esc(p)}</tspan>')
                    else:
                        spans.append(f'<tspan style="{self.tl.appear(t, 0.12, "fill-opacity")}">{esc(p)}</tspan>')
                spans.append(" ")
            out.append(f'<text x="{RIGHT_X + 12}" y="{ROWS_Y + 24 + li * 19}" class="b t">{"".join(spans)}</text>')
        return "".join(out), cite_times, t

    def _rejected(self, draft: str, reason: str, t0: float) -> float:
        """Stream a rejected draft, strike it, show why, then clear it. Returns when it is gone."""
        lines = wrap(draft.split(), int((RIGHT_W - 24) / CHAR_W))[:4]
        step = min(0.05, 2.0 / max(1, sum(map(len, lines))))
        t, out = t0, []
        stream_end = t0 + step * sum(map(len, lines))
        strike_t, gone = stream_end + 0.3, stream_end + 2.6
        for li, line in enumerate(lines):
            y = ROWS_Y + 24 + li * 19
            spans = []
            for w in line:
                t += step
                cls = "c" if CITATION.fullmatch(w.strip(".,")) else "d"
                spans.append(f'<tspan class="{cls}" style="{self.tl.appear(t, 0.08, "fill-opacity", gone)}">{esc(w)}</tspan> ')
            out.append(f'<text x="{RIGHT_X + 12}" y="{y}" class="b">{"".join(spans)}</text>')
            width = len(" ".join(line)) * CHAR_W
            strike = self.tl.animate([(0, "transform:scaleX(0)"), (strike_t + li * 0.08, "transform:scaleX(0)"),
                                      (strike_t + li * 0.08 + 0.25, "transform:scaleX(1)"),
                                      (gone, "transform:scaleX(1)"), (gone + 0.01, "transform:scaleX(0)"),
                                      (self.tl.total, "transform:scaleX(0)")], "ease-out")
            out.append(f'<rect x="{RIGHT_X + 12}" y="{y - 4}" width="{width:.0f}" height="1.5" fill="#f85149" '
                       f'style="transform-origin:{RIGHT_X + 12}px 0;{strike}"/>')
        y = ROWS_Y + 24 + len(lines) * 19 + 6
        out.append(f'<text x="{RIGHT_X + 12}" y="{y}" class="s" fill="#f85149" '
                   f'style="{self.tl.appear(strike_t + 0.2, 0.2, "opacity", gone)}">✗ rejected: {esc(clip(reason, 50))}</text>')
        out.append(f'<text x="{RIGHT_X + 12}" y="{y + 16}" class="s d" '
                   f'style="{self.tl.appear(strike_t + 0.6, 0.2, "opacity", gone)}">↻ regenerating with feedback…</text>')
        self._extra.append("".join(out))
        return gone + 0.5

    def _validator(self, t: float) -> str:
        cited = sorted(set(self.answer.citations))
        y = ROWS_Y + 8 * ROW_H + 22
        checks = "".join(
            f'<tspan style="{self.tl.appear(t + 0.35 + i * 0.18, 0.1, "fill-opacity")}" fill="{PALETTE["ok"]}">[{c}]✓ </tspan>'
            for i, c in enumerate(cited))
        rejected = len(self.answer.rejected)
        note = f"{rejected} draft{'s' if rejected != 1 else ''} rejected" if rejected else "first draft passed"
        return (f'<text x="{PAD}" y="{y}" class="b" style="{self.tl.appear(t, 0.2)}">'
                f'<tspan fill="{PALETTE["ok"]}">✓ validate</tspan><tspan class="d">  every citation checked '
                f'against the retrieved commits  </tspan>{checks}<tspan class="d"> · {note}</tspan></text>')

    def render(self) -> str:
        t_q_end = 0.6 + len(self.q.text) * 0.045
        times = {"plan": t_q_end + 0.2, "retrieve": t_q_end + 0.6, "rerank": t_q_end + 2.6,
                 "generate": t_q_end + 4.0, "validate": 0.0}
        answer_svg, cite_times, t_end = self._answer(times["generate"] + 0.2)
        answer_svg += "".join(self._extra)
        times["validate"] = t_end + 0.5
        body = (self._title() + self._question() + self._stages(times)
                + self._rows(times["retrieve"], times["rerank"], cite_times)
                + answer_svg + self._validator(times["validate"] + 0.2))
        height = ROWS_Y + 8 * ROW_H + 40
        return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" width="{W}" height="{height}" role="img" aria-label="ask-shihaz: an agentic RAG pipeline answering '{esc(self.q.text)}' from my commits, with validated citations">
<title>ask-shihaz: {esc(self.q.text)}</title>
<desc>{esc(self.answer.text)}</desc>
<style>
text{{font-family:{FONT}}}
.b{{font-size:12px}}.s{{font-size:11px}}.x{{font-size:9.5px}}
.t{{fill:{PALETTE["text"]}}}.d{{fill:{PALETTE["muted"]}}}.m{{font-weight:600;font-size:12px}}
.c{{fill:{PALETTE["hot"]};font-weight:700}}
{"".join(self.tl.css)}
</style>
<rect width="100%" height="100%" rx="10" fill="{PALETTE["bg"]}" stroke="{PALETTE["line"]}"/>
{body}
</svg>'''


# ----------------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--user", default=os.environ.get("GITHUB_REPOSITORY_OWNER", ""))
    parser.add_argument("--commits", help="read commits from a JSON file instead of the API")
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--exclude", default="", help="comma-separated repos to leave out")
    parser.add_argument("--model", default=os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"))
    parser.add_argument("--date", help="override today's date (YYYY-MM-DD) to pick the question")
    parser.add_argument("--out", default="dist/ask-shihaz.svg")
    args = parser.parse_args()

    today = dt.date.fromisoformat(args.date) if args.date else dt.date.today()
    if args.commits:
        raw = [Commit(**c) for c in json.loads(Path(args.commits).read_text(encoding="utf-8"))]
    else:
        raw = fetch_commits(args.user, os.environ["GITHUB_TOKEN"], args.days)
    corpus = clean_corpus(raw, {r.strip() for r in args.exclude.split(",") if r.strip()})

    question = pick_question(today)
    hits = retrieve(corpus, question, k=8)
    top = rerank(hits, question, top=4)
    answer = generate(question, top, os.environ.get("GROQ_API_KEY"), args.model)

    svg = Renderer(question, hits, top, answer, len(corpus), len({c.repo for c in corpus}), args.days, today).render()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg, encoding="utf-8")
    print(f"Q: {question.text}\nA ({answer.model}): {answer.text}")
    for reason in answer.rejected:
        print(f"  rejected draft: {reason}")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
