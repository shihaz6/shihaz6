#!/usr/bin/env python3
"""The Learning Agent: a Q-learning agent trained on a GitHub contribution graph.

Every run fetches the user's contribution calendar, trains a tabular Q-learning
agent that walks the grid collecting contributions, and renders an animated SVG
that replays three checkpoints of training (random, mid-training, learned) over
a glow of the learned value function.

Standard library only, so the GitHub Action needs no installs.

Usage:
    GITHUB_TOKEN=... python learning_agent.py --user shihaz6 --out dist/agent.svg
    python learning_agent.py --calendar sample_calendar.json --out agent.svg
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------- data

GRAPHQL_URL = "https://api.github.com/graphql"
CALENDAR_QUERY = """
query($login: String!) {
  user(login: $login) {
    contributionsCollection {
      contributionCalendar {
        totalContributions
        weeks { contributionDays { date contributionCount contributionLevel weekday } }
      }
    }
  }
}
"""
LEVELS = {"NONE": 0, "FIRST_QUARTILE": 1, "SECOND_QUARTILE": 2,
          "THIRD_QUARTILE": 3, "FOURTH_QUARTILE": 4}
ROWS = 7


@dataclass(frozen=True)
class Cell:
    col: int
    row: int
    date: str
    count: int
    level: int


@dataclass
class Calendar:
    cols: int
    cells: dict[tuple[int, int], Cell]
    total: int

    @property
    def last_date(self) -> str:
        return max(c.date for c in self.cells.values())


def fetch_calendar(user: str, token: str) -> dict:
    body = json.dumps({"query": CALENDAR_QUERY, "variables": {"login": user}}).encode()
    request = urllib.request.Request(
        GRAPHQL_URL, data=body,
        headers={"Authorization": f"bearer {token}", "Content-Type": "application/json",
                 "User-Agent": "learning-agent"})
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.load(response)
    if "errors" in payload:
        raise RuntimeError(payload["errors"])
    return payload["data"]["user"]["contributionsCollection"]["contributionCalendar"]


def parse_calendar(raw: dict) -> Calendar:
    cells = {}
    for col, week in enumerate(raw["weeks"]):
        for day in week["contributionDays"]:
            cell = Cell(col, day["weekday"], day["date"], day["contributionCount"],
                        LEVELS.get(day["contributionLevel"], 0))
            cells[(col, cell.row)] = cell
    return Calendar(len(raw["weeks"]), cells, raw.get("totalContributions", 0))


# ---------------------------------------------------------------- environment

ACTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1))  # right, left, down, up


class ContributionGrid:
    """Episodic grid world. Each contribution day pays its reward once per episode."""

    STEP_COST = -0.04
    WALL_COST = -0.10

    def __init__(self, calendar: Calendar, max_steps: int):
        self.calendar = calendar
        self.max_steps = max_steps
        self.reward_of = {pos: math.log1p(c.count) for pos, c in calendar.cells.items()}
        self.start = self._start_cell()
        self.reset()

    def _start_cell(self) -> tuple[int, int]:
        first_col = [pos for pos in self.calendar.cells if pos[0] == 0]
        return min(first_col, key=lambda p: abs(p[1] - 3))

    def reset(self) -> tuple[int, int]:
        self.pos = self.start
        self.steps = 0
        self.remaining = {p: r for p, r in self.reward_of.items() if r > 0}
        return self.pos

    @property
    def cleared(self) -> bool:
        return not self.remaining

    def observe(self) -> tuple:
        """What the agent sees: the offset to the nearest uncollected day, and which moves are open.

        Being relative to what is left, it never confuses two episodes that collected the
        same number of days but left different ones behind, and it transfers across the graph.
        """
        x, y = self.pos
        nearest = min(((abs(cx - x) + abs(cy - y), cx - x, cy - y) for cx, cy in self.remaining),
                      default=(0, 0, 0))[1:]
        open_moves = tuple((x + dx, y + dy) in self.calendar.cells for dx, dy in ACTIONS)
        return nearest, open_moves

    def step(self, action: int) -> tuple[tuple[int, int], float, bool]:
        dx, dy = ACTIONS[action]
        target = (self.pos[0] + dx, self.pos[1] + dy)
        reward = self.STEP_COST
        if target in self.calendar.cells:
            self.pos = target
            reward += self.remaining.pop(target, 0.0)
        else:
            reward = self.WALL_COST
        self.steps += 1
        done = self.cleared or self.steps >= self.max_steps
        return self.pos, reward, done


# ---------------------------------------------------------------------- agent

@dataclass
class QAgent:
    alpha: float = 0.25
    # Short horizon: the state only describes the nearest day, so rewards far beyond it are
    # noise to the agent, and chasing them makes it loop instead of finishing.
    gamma: float = 0.9
    # State = ContributionGrid.observe() -> one value per action.
    q: dict[tuple, list[float]] = field(default_factory=dict)
    # Running mean of the state value experienced on each grid cell (drives the glow).
    cell_values: dict[tuple[int, int], float] = field(default_factory=dict)

    def values(self, state) -> list[float]:
        return self.q.setdefault(state, [0.0] * len(ACTIONS))

    def act(self, state, epsilon: float, rng: random.Random) -> int:
        if rng.random() < epsilon:
            return rng.randrange(len(ACTIONS))
        values = self.values(state)
        best = max(values)
        return rng.choice([a for a, v in enumerate(values) if v == best])

    def learn(self, state, action, reward, next_state, done) -> None:
        target = reward if done else reward + self.gamma * max(self.values(next_state))
        values = self.values(state)
        values[action] += self.alpha * (target - values[action])

    def track_value(self, pos: tuple[int, int], state, rate: float = 0.05) -> None:
        old = self.cell_values.get(pos, 0.0)
        self.cell_values[pos] = old + rate * (max(self.values(state)) - old)

    def value_map(self) -> dict[tuple[int, int], float]:
        return dict(self.cell_values)


@dataclass
class Snapshot:
    episode: int
    epsilon: float
    path: list[tuple[int, int]]
    eaten_at: dict[tuple[int, int], int]   # cell -> step index it was collected
    episode_return: float
    collected: int
    values: dict[tuple[int, int], float]


def run_episode(env: ContributionGrid, agent: QAgent, epsilon: float,
                rng: random.Random, learn: bool = True, stall: int | None = None) -> Snapshot:
    pos = env.reset()
    path, eaten, total = [pos], {}, 0.0
    returns = [0.0]          # running return after each step, to cut the episode cleanly
    state = env.observe()
    done = False
    while not done:
        before = len(env.remaining)
        action = agent.act(state, epsilon, rng)
        nxt, reward, done = env.step(action)
        if len(env.remaining) < before:
            eaten[nxt] = len(path)
        next_state = env.observe()
        if learn:
            agent.learn(state, action, reward, next_state, done)
            agent.track_value(pos, state)
        pos, state = nxt, next_state
        path.append(pos)
        total += reward
        returns.append(total)
        if stall and eaten and len(path) - 1 - max(eaten.values()) > stall:
            break
    if stall and eaten:
        # The learned route is over once nothing new is collected: end the replay at the
        # last collection rather than showing the agent idling until the step budget runs out.
        end = max(eaten.values()) + 2
        path, total = path[: end + 1], returns[min(end, len(returns) - 1)]
    return Snapshot(0, epsilon, path, eaten, total, len(eaten), {})


def train(calendar: Calendar, episodes: int, seed: str) -> tuple[list[Snapshot], int]:
    rng = random.Random(seed)
    active_days = sum(1 for cell in calendar.cells.values() if cell.count > 0)
    # Enough steps to finish the route, however busy the year gets.
    max_steps = max(calendar.cols * 3 + 80, 2 * (active_days + calendar.cols))
    env = ContributionGrid(calendar, max_steps)
    agent = QAgent()
    checkpoints = {1, max(2, episodes // 6)}
    snapshots = []
    for episode in range(1, episodes + 1):
        epsilon = max(0.02, math.exp(-5.0 * episode / episodes))
        snap = run_episode(env, agent, epsilon, rng)
        if episode in checkpoints:
            snap.episode, snap.values = episode, agent.value_map()
            snapshots.append(snap)
    # Final checkpoint: the learned policy run greedily, still learning online.
    final = run_episode(env, agent, 0.0, rng, stall=calendar.cols + ROWS)
    final.episode, final.values = episodes, agent.value_map()
    snapshots.append(final)
    return snapshots, active_days


# -------------------------------------------------------------------- render

PALETTE = {
    "bg": "#0d1117", "empty": "#161b22", "text": "#e6edf3", "muted": "#7d8590",
    "accent": "#c87533",
    "levels": ["#161b22", "#4a2f1a", "#7a4720", "#b0642b", "#f0a35e"],
}
PITCH, SIZE, PAD_X, PAD_TOP = 14, 11, 20, 46
STEP_SECONDS = (0.028, 0.040, 0.055)  # per checkpoint: replay early ones faster
PAUSE_SECONDS = 1.4
TRAIL = 5


def _pct(t: float, total: float) -> str:
    return f"{100 * t / total:.3f}%"


class SvgRenderer:
    def __init__(self, calendar: Calendar, snapshots: list[Snapshot], targets: int, user: str):
        self.cal = calendar
        self.snaps = snapshots
        self.targets = targets
        self.user = user
        self.width = PAD_X * 2 + calendar.cols * PITCH - (PITCH - SIZE)
        self.height = PAD_TOP + ROWS * PITCH + 58
        # Timeline: [pause, run] per snapshot.
        self.windows = []
        self.step_s = [STEP_SECONDS[min(i, len(STEP_SECONDS) - 1)] for i in range(len(snapshots))]
        t = 0.0
        for snap, step in zip(snapshots, self.step_s):
            start = t + PAUSE_SECONDS
            end = start + (len(snap.path) - 1) * step
            self.windows.append((t, start, end))
            t = end
        self.total = t + PAUSE_SECONDS

    def xy(self, pos) -> tuple[float, float]:
        return PAD_X + pos[0] * PITCH, PAD_TOP + pos[1] * PITCH

    # ---- keyframe builders
    # Each checkpoint i owns the window (w0, start, end): w0 is the pause before
    # it, start/end bound the replay. Keyframes for window i stay strictly after
    # w0 so consecutive windows never interleave.
    def _keyframes(self, name: str, events: list[tuple[float, str]]) -> str:
        events = sorted((min(max(t, 0.0), self.total), css) for t, css in events)
        body = "".join(f"{_pct(t, self.total)}{{{css}}}" for t, css in events)
        return f"@keyframes {name}{{{body}}}"

    def _agent_keyframes(self) -> str:
        x0, y0 = self.xy(self.snaps[0].path[0])
        events = [(0.0, f"transform:translate({x0}px,{y0}px);opacity:0")]
        for (w0, start, end), snap, step in zip(self.windows, self.snaps, self.step_s):
            x0, y0 = self.xy(snap.path[0])
            events.append((w0 + 0.35, f"transform:translate({x0}px,{y0}px);opacity:0"))
            events.append((start - 0.25, f"transform:translate({x0}px,{y0}px);opacity:0"))
            for i, pos in enumerate(snap.path):
                x, y = self.xy(pos)
                events.append((start + i * step, f"transform:translate({x}px,{y}px);opacity:1"))
            xe, ye = self.xy(snap.path[-1])
            events.append((end + 0.3, f"transform:translate({xe}px,{ye}px);opacity:0"))
        events.append((self.total, f"transform:translate({xe}px,{ye}px);opacity:0"))
        return self._keyframes("agent", events)

    def _cell_keyframes(self, pos, name: str, base: str) -> str | None:
        empty = PALETTE["empty"]
        events, color, changed = [(0.0, f"fill:{base}")], base, False
        restores = [w0 + PAUSE_SECONDS * 0.5 for (w0, _, _) in self.windows]
        restores.append(self.windows[-1][2] + PAUSE_SECONDS * 0.5)
        for i, ((w0, start, _), snap, step) in enumerate(zip(self.windows, self.snaps, self.step_s)):
            events += [(restores[i] - 0.3, f"fill:{color}"), (restores[i], f"fill:{base}")]
            color = base
            if pos in snap.eaten_at:
                changed = True
                t = start + snap.eaten_at[pos] * step
                events += [(t - 0.001, f"fill:{base}"), (t, "fill:#ffd7a8"), (t + 0.25, f"fill:{empty}")]
                color = empty
        events += [(restores[-1] - 0.3, f"fill:{color}"), (restores[-1], f"fill:{base}"),
                   (self.total, f"fill:{base}")]
        return self._keyframes(name, events) if changed else None

    def _glow_keyframes(self, pos, name: str) -> str | None:
        events, peak = [(0.0, "opacity:0")], 0.0
        for (w0, start, end), snap in zip(self.windows, self.snaps):
            top = max(snap.values.values(), default=1.0) or 1.0
            opacity = 0.75 * (max(0.0, snap.values.get(pos, 0.0)) / top) ** 2.2
            peak = max(peak, opacity)
            events += [(w0 + 0.4, "opacity:0"), (start, f"opacity:{opacity:.3f}"),
                       (end, f"opacity:{opacity:.3f}")]
        events.append((self.total, "opacity:0"))
        return self._keyframes(name, events) if peak > 0.04 else None

    def _hud_keyframes(self, index: int) -> str:
        w0, _, end = self.windows[index]
        last = index == len(self.windows) - 1
        off = self.total - 0.2 if last else end + 0.15
        return self._keyframes(f"hud{index}", [
            (0.0, "opacity:0"), (w0 + 0.25, "opacity:0"), (w0 + 0.5, "opacity:1"),
            (off, "opacity:1"), (off + 0.05, "opacity:0"), (self.total, "opacity:0")])

    def _counter(self, index: int, y: float) -> tuple[list[str], str]:
        """One text per collected count, each shown while that count is current."""
        w0, start, end = self.windows[index]
        snap, step = self.snaps[index], self.step_s[index]
        last = index == len(self.windows) - 1
        off = self.total - 0.2 if last else end + 0.15
        times = [w0 + 0.5] + sorted(start + i * step for i in snap.eaten_at.values()) + [off]
        css, nodes = [], []
        for k in range(len(times) - 1):
            name = f"n{index}_{k}"
            css.append(self._keyframes(name, [
                (0.0, "opacity:0"), (times[k] - 0.001, "opacity:0"), (times[k], "opacity:1"),
                (times[k + 1] - 0.001, "opacity:1"), (times[k + 1], "opacity:0"), (self.total, "opacity:0")]))
            pct = 100 * k / max(1, self.targets)
            nodes.append(f'<text x="{self.width - PAD_X}" y="{y}" class="hud" text-anchor="end" opacity="0" '
                         f'style="animation:{name} {{T}} step-end infinite">collected '
                         f'<tspan class="hi">{k}/{self.targets}</tspan> days ({pct:.0f}%)</text>')
        return css, "".join(nodes)

    def _bar_keyframes(self) -> str:
        n = self.snaps[-1].episode
        events = [(0.0, f"transform:scaleX({self.snaps[0].episode / n:.4f})")]
        for (w0, _, end), snap in zip(self.windows, self.snaps):
            frac = f"transform:scaleX({snap.episode / n:.4f})"
            events += [(w0 + 0.5, frac), (end, frac)]
        events.append((self.total, "transform:scaleX(1)"))
        return self._keyframes("bar", events)

    # ---- document
    def render(self) -> str:
        T = f"{self.total:.2f}s"
        css, cells, glows = [], [], []
        for pos, cell in sorted(self.cal.cells.items()):
            x, y = self.xy(pos)
            base = PALETTE["levels"][cell.level] if cell.count else PALETTE["empty"]
            name = f"c{pos[0]}_{pos[1]}"
            kf = self._cell_keyframes(pos, name, base)
            style = ""
            if kf:
                css.append(kf)
                style = f' style="animation:{name} {T} linear infinite"'
            cells.append(f'<rect x="{x}" y="{y}" width="{SIZE}" height="{SIZE}" rx="2" '
                         f'fill="{base}"{style}/>')
            gname = f"g{pos[0]}_{pos[1]}"
            gk = self._glow_keyframes(pos, gname)
            if gk:
                css.append(gk)
                glows.append(f'<rect x="{x - 4}" y="{y - 4}" width="{SIZE + 8}" height="{SIZE + 8}" '
                             f'rx="6" fill="url(#glow)" opacity="0" '
                             f'style="animation:{gname} {T} linear infinite"/>')

        css.append(self._agent_keyframes())
        css.append(self._bar_keyframes())
        huds = []
        labels = ["exploring at random", "learning", "learned policy"]
        hud_y = PAD_TOP + ROWS * PITCH + 24
        for i, snap in enumerate(self.snaps):
            css.append(self._hud_keyframes(i))
            counter_css, counter = self._counter(i, hud_y)
            css += counter_css
            huds.append(
                f'<g opacity="0" style="animation:hud{i} {T} linear infinite">'
                f'<text x="{PAD_X}" y="{hud_y}" class="hud"><tspan class="hi">EPISODE {snap.episode:,}</tspan>'
                f'  ·  ε {snap.epsilon:.2f}  ·  {labels[min(i, 2)]}  ·  '
                f'return <tspan class="hi">{snap.episode_return:.1f}</tspan></text></g>'
                + counter.replace("{T}", T))

        trail = "".join(
            f'<circle r="{4.6 - k * 0.7:.1f}" cx="{SIZE / 2}" cy="{SIZE / 2}" fill="{PALETTE["accent"]}" '
            f'opacity="{0.5 - k * 0.09:.2f}" style="animation:agent {T} linear infinite;'
            f'animation-delay:{(k + 1) * 0.035:.3f}s"/>' for k in range(TRAIL))
        agent = (f'<g style="animation:agent {T} linear infinite"><circle r="9" cx="{SIZE / 2}" '
                 f'cy="{SIZE / 2}" fill="{PALETTE["accent"]}" opacity="0.35" filter="url(#blur)"/>'
                 f'<circle r="5" cx="{SIZE / 2}" cy="{SIZE / 2}" fill="#ffd7a8"/></g>')
        bar_y = PAD_TOP + ROWS * PITCH + 36
        bar_w = self.width - 2 * PAD_X
        caption_y = bar_y + 16

        return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" width="{self.width}" height="{self.height}" role="img" aria-label="A Q-learning agent learning to collect @{self.user}'s GitHub contributions">
<title>The Learning Agent: Q-learning on @{self.user}'s contribution graph</title>
<defs>
<radialGradient id="glow"><stop offset="0" stop-color="{PALETTE["accent"]}" stop-opacity="1"/><stop offset="1" stop-color="{PALETTE["accent"]}" stop-opacity="0"/></radialGradient>
<filter id="blur" x="-1" y="-1" width="3" height="3"><feGaussianBlur stdDeviation="3"/></filter>
</defs>
<style>
.hud{{font:600 11px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;fill:{PALETTE["muted"]};letter-spacing:.04em}}
.hi{{fill:{PALETTE["text"]}}}
.title{{font:700 11px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;fill:{PALETTE["accent"]};letter-spacing:.12em}}
.cap{{font:500 10px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;fill:{PALETTE["muted"]}}}
{"".join(css)}
</style>
<rect width="100%" height="100%" rx="10" fill="{PALETTE["bg"]}"/>
<text x="{PAD_X}" y="26" class="title">THE LEARNING AGENT</text>
<text x="{self.width - PAD_X}" y="26" class="cap" text-anchor="end">tabular Q-learning · reward = log(1 + contributions) · retrained nightly</text>
<g>{"".join(glows)}</g>
{"".join(cells)}
{trail}{agent}
{"".join(huds)}
<rect x="{PAD_X}" y="{bar_y}" width="{bar_w}" height="3" rx="1.5" fill="{PALETTE["empty"]}"/>
<rect x="{PAD_X}" y="{bar_y}" width="{bar_w}" height="3" rx="1.5" fill="{PALETTE["accent"]}" style="transform-origin:{PAD_X}px 0;animation:bar {T} linear infinite"/>
<text x="{PAD_X}" y="{caption_y}" class="cap">training progress · {self.snaps[-1].episode:,} episodes on {self.cal.total:,} contributions up to {self.cal.last_date}</text>
</svg>'''


# ----------------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--user", default=os.environ.get("GITHUB_REPOSITORY_OWNER", ""))
    parser.add_argument("--calendar", help="read a saved calendar JSON instead of the API")
    parser.add_argument("--episodes", type=int, default=8000)
    parser.add_argument("--out", default="dist/learning-agent.svg")
    args = parser.parse_args()

    if args.calendar:
        raw = json.loads(Path(args.calendar).read_text(encoding="utf-8"))
    else:
        raw = fetch_calendar(args.user, os.environ["GITHUB_TOKEN"])
    calendar = parse_calendar(raw)
    snapshots, targets = train(calendar, args.episodes, seed=calendar.last_date)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(SvgRenderer(calendar, snapshots, targets, args.user or "you").render(), encoding="utf-8")
    for s in snapshots:
        print(f"episode {s.episode:>5}  eps {s.epsilon:.2f}  steps {len(s.path) - 1:>4}  "
              f"collected {s.collected}/{targets}  return {s.episode_return:.1f}")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
