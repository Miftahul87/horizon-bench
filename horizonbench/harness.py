"""Episode loop, external-agent adapter and metrics."""
from __future__ import annotations

import json
import queue
import random
import shlex
import subprocess
import threading

from .agents import Agent, make
from .world import World


class External(Agent):
    """An agent in another process, speaking JSON lines on stdin/stdout.

    The harness writes one observation per line and reads one action per line.
    A crash, a timeout or an unreadable line ends the episode as if the agent
    had called ``done``.
    """

    def __init__(self, cmd: str, timeout: float = 30.0):
        self.cmd, self.timeout, self.name = cmd, timeout, f"external:{cmd}"
        self.proc = None

    def reset(self, first_obs, rng):
        self.close()
        self.proc = subprocess.Popen(shlex.split(self.cmd), stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True, bufsize=1)
        self.lines: queue.Queue = queue.Queue()
        threading.Thread(target=self._pump, args=(self.proc, self.lines), daemon=True).start()
        self.first = True
        self._send(first_obs)

    @staticmethod
    def _pump(proc, out):
        for line in proc.stdout:
            out.put(line)
        out.put(None)

    def _send(self, obs):
        try:
            self.proc.stdin.write(json.dumps(obs) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass

    def act(self, last_obs):
        if not self.first:
            self._send(last_obs)
        self.first = False
        try:
            line = self.lines.get(timeout=self.timeout)
            action = json.loads(line) if line else None
        except (queue.Empty, json.JSONDecodeError):
            action = None
        return action if isinstance(action, dict) else {"action": "done", "agent_failed": True}

    def close(self):
        if self.proc:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.proc.stdout.close()
            self.proc = None


def run_episode(agent: Agent, seed: str, n: int) -> dict:
    world = World(seed, n)
    agent.reset(world.first_observation(), random.Random(f"{seed}:{n}:{agent.name}"))
    obs, called_done = world.first_observation(), False
    while not world.finished:
        action = agent.act(obs)
        called_done = isinstance(action, dict) and action.get("action") == "done"
        obs = world.step(action)
    if isinstance(agent, External):
        agent.close()
    success = called_done and world.solved()
    return {"seed": seed, "services": n, "optimal_steps": world.optimal_steps,
            "budget": world.budget, "steps": world.steps, "success": success,
            "called_done": called_done, "invalid_actions": world.invalid,
            "first_invalid_step": world.first_invalid_step,
            "progress": round(world.progress(), 4), "left_down": world.left_down(),
            "false_done": called_done and not world.solved()}


def _mean(xs):
    xs = list(xs)
    return round(sum(xs) / len(xs), 3) if xs else None


def h50(rows: list):
    """Horizon (in optimal steps) at which success first falls to 50%, by interpolation."""
    prev = None
    for r in rows:
        if r["success_rate"] <= 0.5:
            if prev is None or prev["success_rate"] == r["success_rate"]:
                return r["optimal_steps"]
            frac = (prev["success_rate"] - 0.5) / (prev["success_rate"] - r["success_rate"])
            return round(prev["optimal_steps"] + frac * (r["optimal_steps"] - prev["optimal_steps"]), 1)
        prev = r
    return None


def evaluate(agent, sizes, episodes: int = 50, seed: str = "public") -> dict:
    """Run ``episodes`` worlds at every size and summarise how the agent degrades."""
    if isinstance(agent, str):
        agent = make(agent)
    rows, all_eps = [], []
    for n in sizes:
        eps = [run_episode(agent, f"{seed}/{e}", n) for e in range(episodes)]
        all_eps += eps
        rows.append({
            "services": n,
            "optimal_steps": _mean(e["optimal_steps"] for e in eps),
            "success_rate": _mean(e["success"] for e in eps),
            "progress": _mean(e["progress"] for e in eps),
            "invalid_actions": _mean(e["invalid_actions"] for e in eps),
            "first_invalid_step": _mean(e["first_invalid_step"] for e in eps
                                        if e["first_invalid_step"] is not None),
            "left_down": _mean(e["left_down"] for e in eps),
            "false_done_rate": _mean(e["false_done"] for e in eps),
            "steps_over_optimal": _mean(e["steps"] / e["optimal_steps"] for e in eps if e["success"]),
        })
    third = max(1, len(rows) // 3)
    short = _mean(r["success_rate"] for r in rows[:third])
    long_ = _mean(r["success_rate"] for r in rows[-third:])
    return {"agent": agent.name, "seed": seed, "episodes_per_size": episodes,
            "summary": {"success_rate": _mean(e["success"] for e in all_eps),
                        "short_horizon_success": short, "long_horizon_success": long_,
                        "retention": round(long_ / short, 3) if short else None,
                        "h50_steps": h50(rows)},
            "by_size": rows, "episodes": all_eps}
