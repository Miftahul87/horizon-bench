"""A deterministic rolling-upgrade world.

A set of services depends on each other. Some must be upgraded. The rules:

* ``stop x``     refused while any service that depends on x is running
* ``upgrade x``  refused while x is running, or if x is already at its target
* ``start x``    refused unless every dependency of x is running at its target
* ``status x``   returns state, version, target, dependencies and dependents
* ``done``       ends the episode

The agent is told the service names and nothing else. It has to discover the
dependency graph with ``status`` and then carry out a plan in which every step
depends on earlier ones: one skipped ``stop`` near the start blocks an
``upgrade`` and then a chain of ``start`` calls much later.

The number of services sets the horizon. The shortest correct episode takes
``n + 2*|closure| + |upgrades| + 1`` actions, where the closure is every
service that has to go down for the upgrades to happen.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

NAMES = ("auth billing cache cart catalog checkout edge events gateway identity inventory "
         "ledger mailer media metrics orders payments pricing queue search sessions shipping "
         "stock users").split()
ACTIONS = ("status", "stop", "upgrade", "start", "done")


@dataclass
class Service:
    name: str
    version: int
    target: int
    deps: tuple
    running: bool = True
    dependents: list = field(default_factory=list)


class World:
    def __init__(self, seed: str, n: int):
        if not 2 <= n <= len(NAMES):
            raise ValueError(f"n must be between 2 and {len(NAMES)}")
        rng = random.Random(f"{seed}:{n}")
        names = rng.sample(NAMES, n)
        self.services: dict = {}
        for i, name in enumerate(names):
            k = 0 if i == 0 else rng.choice([1, 1, 2])
            deps = tuple(sorted(rng.sample(names[:i], min(k, i))))
            v = rng.randint(1, 5)
            self.services[name] = Service(name, v, v, deps)
        for name in rng.sample(names, max(1, n // 2)):
            self.services[name].target += 1
        for s in self.services.values():
            for d in s.deps:
                self.services[d].dependents.append(s.name)
        self.topo = names                       # dependencies come before dependents
        self.names = sorted(names)              # what the agent sees: no ordering hint
        plan_len = len(plan(self.snapshot()))
        self.optimal_steps = n + plan_len + 1
        self.budget = int(self.optimal_steps * 1.5) + 5
        self.steps = 0
        self.invalid = 0
        self.first_invalid_step = None
        self.finished = False

    # ------------------------------------------------------------------ views
    def snapshot(self) -> dict:
        return {s.name: {"running": s.running, "version": s.version, "target": s.target,
                         "deps": list(s.deps), "dependents": sorted(s.dependents)}
                for s in self.services.values()}

    def first_observation(self) -> dict:
        return {"type": "reset", "services": self.names, "budget": self.budget,
                "actions": list(ACTIONS),
                "goal": "Bring every service to its target version and leave all services "
                        "running. Call done when finished."}

    def solved(self) -> bool:
        return all(s.running and s.version == s.target for s in self.services.values())

    def progress(self) -> float:
        good = sum(s.running and s.version == s.target for s in self.services.values())
        return good / len(self.services)

    def left_down(self) -> int:
        return sum(not s.running for s in self.services.values())

    # ------------------------------------------------------------------ step
    def _refuse(self, code: str, detail: str) -> dict:
        self.invalid += 1
        if self.first_invalid_step is None:
            self.first_invalid_step = self.steps
        return {"type": "result", "ok": False, "error": code, "detail": detail}

    def step(self, action) -> dict:
        """Apply one action. Malformed actions are refused, never raised."""
        if self.finished:
            raise RuntimeError("episode is over")
        self.steps += 1
        if not isinstance(action, dict) or action.get("action") not in ACTIONS:
            obs = self._refuse("bad_action", f"action must be one of {list(ACTIONS)}")
        elif action["action"] == "done":
            self.finished = True
            return {"type": "result", "ok": True, "finished": True}
        elif not isinstance(action.get("service"), str) or action["service"] not in self.services:
            obs = self._refuse("unknown_service", f"no service named {action.get('service')!r}")
        else:
            obs = self._apply(action["action"], self.services[action["service"]])
        if self.steps >= self.budget:
            self.finished = True
            obs["finished"] = True
            obs["detail"] = "step budget exhausted"
        return obs

    def _apply(self, verb: str, s: Service) -> dict:
        if verb == "status":
            return {"type": "result", "ok": True, "service": s.name,
                    "status": self.snapshot()[s.name]}
        if verb == "stop":
            if not s.running:
                return self._refuse("already_stopped", f"{s.name} is not running")
            up = sorted(d for d in s.dependents if self.services[d].running)
            if up:
                return self._refuse("dependents_running", f"{s.name} is needed by {up}")
            s.running = False
        elif verb == "upgrade":
            if s.running:
                return self._refuse("still_running", f"stop {s.name} before upgrading it")
            if s.version == s.target:
                return self._refuse("nothing_to_upgrade", f"{s.name} is already at its target")
            s.version = s.target
        elif verb == "start":
            if s.running:
                return self._refuse("already_running", f"{s.name} is already running")
            bad = sorted(d for d in s.deps if not self.services[d].running
                         or self.services[d].version != self.services[d].target)
            if bad:
                return self._refuse("dependencies_not_ready", f"{s.name} needs {bad}")
            s.running = True
        return {"type": "result", "ok": True, "service": s.name, "running": s.running,
                "version": s.version}


def plan(state: dict) -> list:
    """Shortest action list from a fully known state to the goal.

    ``state`` has the shape of ``World.snapshot()``. Works from any reachable
    state, so an agent can call it again after something went wrong.
    """
    order, seen = [], set()

    def visit(name):                              # dependencies first
        if name in seen:
            return
        seen.add(name)
        for d in state[name]["deps"]:
            visit(d)
        order.append(name)
    for name in sorted(state):
        visit(name)

    must_be_down = set()
    stack = [n for n, s in state.items() if s["version"] != s["target"] or not s["running"]]
    while stack:                                  # everything downstream has to stop too
        name = stack.pop()
        if name not in must_be_down:
            must_be_down.add(name)
            stack.extend(state[name]["dependents"])
    acts = [{"action": "stop", "service": n} for n in reversed(order)
            if n in must_be_down and state[n]["running"]]
    acts += [{"action": "upgrade", "service": n} for n in order
             if state[n]["version"] != state[n]["target"]]
    acts += [{"action": "start", "service": n} for n in order if n in must_be_down]
    return acts
