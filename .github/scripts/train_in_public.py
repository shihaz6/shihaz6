#!/usr/bin/env python3
"""Train in public: one night of PPO on RL-Traffic-Control, then an honest scoreboard.

Each run:
  1. resumes the PPO policy from the last night (or starts fresh on night 1),
  2. trains it on the real Rust simulator for a fixed wall-clock budget,
  3. evaluates it and both baselines on the project's own held-out episodes (rl/evaluate.py),
  4. replays one peak-hour episode with each controller, recording queues and signals,
  5. appends tonight's numbers to the history and renders the README panel.

Everything RL comes from the project itself: environment, hyperparameters, baselines and
evaluation harness. This file only schedules, records and draws.

Usage (from the profile repo, with RL-Traffic-Control checked out next to it):
    python train_in_public.py --project rltc --state state --minutes 20
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import math
import sys
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

REPLAY_SCENARIO, REPLAY_SCALE, REPLAY_SEED = "peak", 1.0, 1000
REPLAY_DECISIONS, REPLAY_EVERY = 240, 2      # 20 simulated minutes, every other decision drawn
CONTROLLERS = ("fixed timer", "max-pressure", "PPO")


# ================================================================== training

def load_project(project: Path):
    """Import the project's own RL modules."""
    sys.path.insert(0, str(project / "rl"))
    import evaluate  # noqa: WPS433  (the project's harness)
    import traffic_env
    from baselines import fixed_timer_action, max_pressure_action
    return evaluate, traffic_env, fixed_timer_action, max_pressure_action


def train(project: Path, model_path: Path, minutes: float, night: int) -> tuple[int, int, float]:
    """Resume (or start) PPO and train until the time budget runs out. Returns steps before/after, minutes."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback

    _, traffic_env, _, _ = load_project(project)
    settings = tomllib.loads((project / "rl" / "settings.toml").read_text())["train"]
    env = traffic_env.make_traffic_env()
    env.reset(seed=10_000 + night)          # a new stream of training episodes every night

    if model_path.exists():
        model = PPO.load(model_path, env=env)
    else:
        model = PPO("MlpPolicy", env, learning_rate=float(settings["learning_rate"]),
                    n_steps=int(settings["n_steps"]), batch_size=int(settings["batch_size"]),
                    n_epochs=int(settings["n_epochs"]), gamma=float(settings["gamma"]),
                    seed=int(settings["seed"]))
    before = model.num_timesteps
    deadline = time.time() + minutes * 60

    class StopAtDeadline(BaseCallback):
        def _on_step(self) -> bool:
            return time.time() < deadline

    started = time.time()
    model.learn(total_timesteps=10**9, reset_num_timesteps=False, callback=StopAtDeadline())
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    return before, model.num_timesteps, (time.time() - started) / 60


# ================================================================ evaluation

def evaluate_all(project: Path, model_path: Path) -> dict[str, dict]:
    """Mean avg-delay and avg-queue per controller, overall and per scenario, on held-out episodes."""
    evaluate, _, _, _ = load_project(project)
    policies = {"fixed timer": evaluate.fixed_policy(), "max-pressure": evaluate.max_pressure_policy(),
                "PPO": evaluate.ppo_policy(str(model_path))}
    out = {}
    for name, policy in policies.items():
        rows = evaluate.evaluate_policy(policy)
        by_scenario = {}
        for scenario in sorted({r["scenario"] for r in rows}):
            subset = [r for r in rows if r["scenario"] == scenario]
            by_scenario[scenario] = round(sum(r["avg_delay_s"] for r in subset) / len(subset), 1)
        out[name] = {"delay": round(sum(r["avg_delay_s"] for r in rows) / len(rows), 1),
                     "queue": round(sum(r["avg_queue_veh"] for r in rows) / len(rows), 1),
                     "episodes": len(rows), "by_scenario": by_scenario}
    return out


def replay(project: Path, model_path: Path) -> dict[str, dict]:
    """One identical peak-hour episode per controller: queues and signal per decision, plus its summary."""
    evaluate, traffic_env, _, _ = load_project(project)
    policies = {"fixed timer": evaluate.fixed_policy(), "max-pressure": evaluate.max_pressure_policy(),
                "PPO": evaluate.ppo_policy(str(model_path))}
    out = {}
    for name, policy in policies.items():
        env = traffic_env.make_traffic_env()
        obs, _ = env.reset(seed=REPLAY_SEED, options={"scenario": REPLAY_SCENARIO, "demand_scale": REPLAY_SCALE})
        frames, info, truncated, step = [], {}, False, 0
        while not truncated:
            obs, _, _, truncated, info = env.step(policy(obs))
            step += 1
            if step <= REPLAY_DECISIONS and step % REPLAY_EVERY == 0:
                s = env.sim.state()
                frames.append({"q": [int(x) for x in s["queue"]], "g": int(s["green"]),
                               "amber": bool(s["in_transition"]), "t": round(float(s["time"]))})
        ep = info["episode"]
        out[name] = {"frames": frames, "delay": round(float(ep["avg_delay_s"]), 1),
                     "served": int(ep["served"])}
    return out


# =================================================================== render

PAL = {"bg": "#0d1117", "panel": "#11161d", "road": "#1b222c", "line": "#21262d", "text": "#e6edf3",
       "muted": "#7d8590", "dim": "#484f58", "accent": "#c87533", "hot": "#f0a35e", "ok": "#3fb950",
       "red": "#f85149", "amber": "#d29922"}
CAR_COLORS = {"fixed timer": "#7d8590", "max-pressure": "#58a6ff", "PPO": "#f0a35e"}
FONT = "ui-monospace,SFMono-Regular,Menlo,Consolas,'DejaVu Sans Mono',monospace"
W = 860
FRAME_S = 0.11
CARS_SHOWN = 12


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


@dataclass
class Keyframes:
    total: float
    css: list

    def step(self, name: str, values: list[str], prop: str) -> str:
        """A step animation that only writes a keyframe when the value changes."""
        body, last = [], None
        for i, v in enumerate(values):
            if v != last:
                body.append(f"{100 * i * FRAME_S / self.total:.3f}%{{{prop}:{v}}}")
                last = v
        body.append(f"100%{{{prop}:{values[0]}}}")
        self.css.append(f"@keyframes {name}{{{''.join(body)}}}")
        return f"animation:{name} {self.total:.2f}s step-end infinite"


def junction(kf: Keyframes, name: str, cx: float, cy: float, data: dict, tag: str) -> str:
    """A four-way junction: cars queued on each approach, a light per approach, all animated."""
    frames = data["frames"]
    arm, lane = 92, 22
    out = [f'<rect x="{cx - arm}" y="{cy - lane / 2}" width="{2 * arm}" height="{lane}" fill="{PAL["road"]}"/>',
           f'<rect x="{cx - lane / 2}" y="{cy - arm}" width="{lane}" height="{2 * arm}" fill="{PAL["road"]}"/>',
           f'<rect x="{cx - lane / 2}" y="{cy - lane / 2}" width="{lane}" height="{lane}" fill="#232b36"/>']
    # approach index: 0 North, 1 East, 2 South, 3 West (the project's order); cars queue away from the centre
    dirs = [(0, -1), (1, 0), (0, 1), (-1, 0)]
    color = CAR_COLORS[name]
    for a, (dx, dy) in enumerate(dirs):
        for k in range(CARS_SHOWN):
            d = lane / 2 + 5 + k * 6.6
            x, y = cx + dx * d, cy + dy * d
            w, h = (5, 4.4) if dx else (4.4, 5)
            vals = ["1" if f["q"][a] > k else "0" for f in frames]
            if set(vals) == {"0"}:
                continue
            out.append(f'<rect x="{x - w / 2:.1f}" y="{y - h / 2:.1f}" width="{w}" height="{h}" rx="1" '
                       f'fill="{color}" style="{kf.step(f"{tag}c{a}_{k}", vals, "opacity")}"/>')
        over = [f["q"][a] - CARS_SHOWN for f in frames]
        if max(over) > 0:
            tx, ty = cx + dx * (lane / 2 + 5 + CARS_SHOWN * 6.6 + 8), cy + dy * (lane / 2 + 5 + CARS_SHOWN * 6.6 + 8)
            vals = ["1" if o > 0 else "0" for o in over]
            out.append(f'<text x="{tx:.1f}" y="{ty + 3:.1f}" class="x" text-anchor="middle" fill="{PAL["red"]}" '
                       f'style="{kf.step(f"{tag}o{a}", vals, "opacity")}">+</text>')
        lx, ly = cx + dx * (lane / 2 + 1) - dy * 8, cy + dy * (lane / 2 + 1) + dx * 8
        lights = [(PAL["amber"] if f["amber"] else PAL["ok"]) if f["g"] == a else PAL["red"] for f in frames]
        out.append(f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="2.6" style="{kf.step(f"{tag}l{a}", lights, "fill")}"/>')
    return "".join(out)


def waiting_bar(kf: Keyframes, name: str, x: float, y: float, w: float, data: dict, tag: str, cap: int) -> str:
    vals = [f"{min(1.0, sum(f['q']) / cap):.3f}" for f in data["frames"]]
    css = kf.step(f"{tag}w", [f"scaleX({v})" for v in vals], "transform")
    return (f'<rect x="{x}" y="{y}" width="{w}" height="4" rx="2" fill="{PAL["line"]}"/>'
            f'<rect x="{x}" y="{y}" width="{w}" height="4" rx="2" fill="{CAR_COLORS[name]}" '
            f'style="transform-origin:{x}px 0;{css}"/>')


def chart(history: list[dict], x: float, y: float, w: float, h: float) -> str:
    """Held-out average delay by night: PPO's line against the two baselines."""
    ppo = [n["eval"]["PPO"]["delay"] for n in history]
    fixed = history[-1]["eval"]["fixed timer"]["delay"]
    mp = history[-1]["eval"]["max-pressure"]["delay"]
    lo, hi = min(ppo + [fixed, mp]) * 0.85, max(ppo + [fixed, mp]) * 1.08
    sy = lambda v: y + h - (v - lo) / (hi - lo) * h
    n = len(ppo)
    sx = lambda i: x + (w * i / (n - 1) if n > 1 else w / 2)
    out = [f'<text x="{x}" y="{y - 10}" class="s d">HELD-OUT AVG DELAY BY NIGHT (s, lower is better)</text>',
           f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{PAL["panel"]}" rx="4"/>']
    for value, label, color in ((fixed, "fixed timer", CAR_COLORS["fixed timer"]),
                                (mp, "max-pressure", CAR_COLORS["max-pressure"])):
        out.append(f'<line x1="{x}" y1="{sy(value):.1f}" x2="{x + w}" y2="{sy(value):.1f}" stroke="{color}" '
                   f'stroke-dasharray="4 4" stroke-width="1.2"/>'
                   f'<text x="{x + w - 4}" y="{sy(value) - 4:.1f}" class="x" text-anchor="end" fill="{color}">'
                   f'{label} {value:.1f}</text>')
    pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(ppo))
    length = sum(math.dist((sx(i), sy(ppo[i])), (sx(i + 1), sy(ppo[i + 1]))) for i in range(n - 1)) or 1
    out.append(f'<polyline points="{pts}" fill="none" stroke="{CAR_COLORS["PPO"]}" stroke-width="2.2" '
               f'stroke-linejoin="round" stroke-dasharray="{length:.0f}" stroke-dashoffset="{length:.0f}" '
               f'style="animation:draw 2.2s ease-out forwards"/>')
    out.append(f'<circle cx="{sx(n - 1):.1f}" cy="{sy(ppo[-1]):.1f}" r="3.5" fill="{CAR_COLORS["PPO"]}"/>'
               f'<text x="{sx(n - 1) - 6:.1f}" y="{sy(ppo[-1]) + 14:.1f}" class="x" text-anchor="end" '
               f'fill="{CAR_COLORS["PPO"]}">PPO {ppo[-1]:.1f}</text>'
               f'<text x="{x}" y="{y + h + 14}" class="x d">night 1</text>'
               f'<text x="{x + w}" y="{y + h + 14}" class="x d" text-anchor="end">night {history[-1]["night"]}</text>')
    return "".join(out)


def milestones(history: list[dict]) -> list[str]:
    notes = []
    for rival in ("fixed timer", "max-pressure"):
        for n in history:
            if n["eval"]["PPO"]["delay"] < n["eval"][rival]["delay"]:
                notes.append(f"night {n['night']}: PPO first beat the {rival} on held-out delay")
                break
    return notes


def render(history: list[dict], rp: dict) -> str:
    tonight = history[-1]
    frames = len(rp["PPO"]["frames"])
    kf = Keyframes(total=frames * FRAME_S + 1.2, css=[])
    cap = max(max(sum(f["q"]) for f in rp[name]["frames"]) for name in CONTROLLERS) or 1
    body = []
    body.append(f'<circle cx="26" cy="24" r="5" fill="{PAL["red"]}"><animate attributeName="opacity" '
                f'values="1;0.2;1" dur="1.4s" repeatCount="indefinite"/></circle>'
                f'<text x="40" y="28" class="h">RL-Traffic-Control <tspan class="d" font-weight="400">· training in '
                f'public</tspan></text><text x="{W - 20}" y="28" class="s d" text-anchor="end">night '
                f'{tonight["night"]} · {tonight["steps"] / 1e6:.2f}M steps · +{tonight["minutes"]:.0f} min tonight '
                f'· {tonight["date"]}</text><line x1="0" y1="42" x2="{W}" y2="42" stroke="{PAL["line"]}"/>')
    body.append(f'<text x="20" y="64" class="s d">SAME PEAK-HOUR TRAFFIC, THREE CONTROLLERS · each square is a '
                f'waiting vehicle · replaying the first 20 simulated minutes</text>')
    col = W / 3
    for i, name in enumerate(CONTROLLERS):
        cx, cy = col * i + col / 2, 186
        data = rp[name]
        best = min(rp[n]["delay"] for n in CONTROLLERS) == data["delay"]
        label = "PPO · tonight's policy" if name == "PPO" else name
        body.append(f'<text x="{cx}" y="88" class="s" text-anchor="middle" fill="{CAR_COLORS[name]}" '
                    f'font-weight="700">{esc(label.upper())}</text>')
        body.append(junction(kf, name, cx, cy, data, f"j{i}"))
        body.append(waiting_bar(kf, name, cx - 80, 296, 160, data, f"j{i}", cap))
        mark = f' <tspan fill="{PAL["ok"]}">✓ best</tspan>' if best else ""
        body.append(f'<text x="{cx}" y="318" class="s t" text-anchor="middle">episode avg delay '
                    f'{data["delay"]:.1f}s{mark}</text>')
    clock = [f'{f["t"] // 60:02d}:{f["t"] % 60:02d}' for f in rp["PPO"]["frames"]]
    for j, c in enumerate(clock):  # one text per clock value, shown only on its frame
        vals = ["1" if k == j else "0" for k in range(len(clock))]
        body.append(f'<text x="{W - 20}" y="64" class="s d" text-anchor="end" opacity="0" '
                    f'style="{kf.step(f"t{j}", vals, "opacity")}">sim {c}</text>')

    body.append(chart(history, 20, 362, 500, 110))
    tx = 560
    body.append(f'<text x="{tx}" y="352" class="s d">TONIGHT · HELD-OUT AVG DELAY (s)</text>')
    scen = list(tonight["eval"]["PPO"]["by_scenario"])
    short = {"fixed timer": "fixed", "max-pressure": "max-press", "PPO": "PPO"}
    body.append(f'<text x="{tx}" y="372" class="x d">scenario</text>' + "".join(
        f'<text x="{tx + 140 + 68 * j}" y="372" class="x" text-anchor="end" fill="{CAR_COLORS[n]}">'
        f'{short[n]}</text>' for j, n in enumerate(CONTROLLERS)))
    for r, s in enumerate(scen + ["all"]):
        y = 390 + r * 17
        vals = [tonight["eval"][n]["by_scenario"][s] if s != "all" else tonight["eval"][n]["delay"]
                for n in CONTROLLERS]
        best = min(vals)
        bold = ' font-weight="700"'
        cells = "".join(
            f'<text x="{tx + 140 + 68 * j}" y="{y}" class="x" text-anchor="end" '
            f'fill="{PAL["ok"] if v == best else PAL["text"]}"{bold if v == best else ""}>'
            f'{v:.1f}</text>' for j, v in enumerate(vals))
        body.append(f'<text x="{tx}" y="{y}" class="x {"t" if s == "all" else "d"}">{esc(s)}</text>{cells}')
    notes = milestones(history) or ["no wins over a baseline yet: the line above is the honest state of training"]
    for k, note in enumerate(notes[:2]):
        body.append(f'<text x="20" y="{512 + k * 15}" class="x" fill="{PAL["hot"]}">◆ {esc(note)}</text>')
    H = 512 + 15 * min(2, len(notes)) + 22
    body.append(f'<text x="20" y="{H - 12}" class="x d">nightly on GitHub Actions: resume checkpoint → train on the '
                f'Rust simulator → evaluate {tonight["eval"]["PPO"]["episodes"]} held-out episodes per controller '
                f'→ render</text>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
            f'aria-label="RL-Traffic-Control training in public: night {tonight["night"]}, PPO held-out average '
            f'delay {tonight["eval"]["PPO"]["delay"]} s against fixed timer {tonight["eval"]["fixed timer"]["delay"]} s '
            f'and max-pressure {tonight["eval"]["max-pressure"]["delay"]} s">'
            f'<style>text{{font-family:{FONT}}}.h{{font-size:12.5px;font-weight:700;fill:{PAL["text"]}}}'
            f'.s{{font-size:10.5px}}.x{{font-size:9.5px}}.t{{fill:{PAL["text"]}}}.d{{fill:{PAL["muted"]}}}'
            f'@keyframes draw{{to{{stroke-dashoffset:0}}}}{"".join(kf.css)}</style>'
            f'<rect width="100%" height="100%" rx="10" fill="{PAL["bg"]}" stroke="{PAL["line"]}"/>'
            f'{"".join(body)}</svg>')


# ===================================================================== main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--project", default="rltc", help="checkout of RL-Traffic-Control")
    ap.add_argument("--state", default="state", help="folder with model.zip and history.json")
    ap.add_argument("--minutes", type=float, default=20.0, help="training budget for tonight")
    ap.add_argument("--render-only", action="store_true", help="redraw from the saved state, no training")
    args = ap.parse_args()

    project, state = Path(args.project).resolve(), Path(args.state)
    state.mkdir(parents=True, exist_ok=True)
    model_path, history_path = state / "model.zip", state / "history.json"
    history = json.loads(history_path.read_text()) if history_path.exists() else []

    if not args.render_only:
        night = len(history) + 1
        before, after, minutes = train(project, model_path, args.minutes, night)
        results = evaluate_all(project, model_path)
        history.append({"night": night, "date": dt.date.today().isoformat(), "steps": after,
                        "steps_tonight": after - before, "minutes": round(minutes, 1), "eval": results})
        history_path.write_text(json.dumps(history, indent=1))
        print(json.dumps(history[-1], indent=1))
    replay_data = replay(project, model_path)
    (state / "training.svg").write_text(render(history, replay_data), encoding="utf-8")


if __name__ == "__main__":
    main()
