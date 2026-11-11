"""Reference agents.

They are not language models. Each one isolates a single failure mechanism so
the metrics can be checked against behaviour that is known in advance:

* ``oracle``        discovers the graph, plans once, executes. Never fails.
* ``slip:p``        the oracle, but each planned action is silently dropped with
                    probability p and the agent never looks back. Models an agent
                    that skips a step and does not notice.
* ``recover:p``     the same slips, but after any refused action and before
                    ``done`` it re-reads every status and re-plans.
* ``window:k``      has no memory except its last k (action, observation) pairs.
                    Anything older is forgotten and has to be looked up again.
                    Models a fixed context window with no notes.
* ``random``        uniformly random actions. The floor.
"""
from __future__ import annotations

import random
from collections import deque

from .world import plan


class Agent:
    name = "agent"

    def reset(self, first_obs: dict, rng: random.Random) -> None:
        self.services = list(first_obs["services"])
        self.rng = rng

    def act(self, last_obs: dict) -> dict:
        raise NotImplementedError


class Oracle(Agent):
    name = "oracle"

    def reset(self, first_obs, rng):
        super().reset(first_obs, rng)
        self.state: dict = {}
        self.queue = None

    def _learn(self, obs):
        if obs.get("ok") and "status" in obs:
            self.state[obs["service"]] = obs["status"]

    def _next_unknown(self):
        return next((s for s in self.services if s not in self.state), None)

    def act(self, last_obs):
        self._learn(last_obs)
        unknown = self._next_unknown()
        if unknown:
            return {"action": "status", "service": unknown}
        if self.queue is None:
            self.queue = plan(self.state)
        return self.queue.pop(0) if self.queue else {"action": "done"}


class Slip(Oracle):
    """Drops planned actions with probability p. ``recover`` re-plans after trouble."""

    def __init__(self, p: float, recover: bool):
        self.p, self.recover = p, recover
        self.name = f"{'recover' if recover else 'slip'}:{p:g}"

    def reset(self, first_obs, rng):
        super().reset(first_obs, rng)
        self.fresh = False

    def _look_again(self):
        self.state, self.queue = {}, None

    def act(self, last_obs):
        self._learn(last_obs)
        if self.recover and last_obs.get("ok") is False:
            self._look_again()
        unknown = self._next_unknown()
        if unknown:
            return {"action": "status", "service": unknown}
        if self.queue is None:
            self.queue = plan(self.state)
            self.fresh = True                 # built from statuses that were just read
        while self.queue:
            action = self.queue.pop(0)
            self.fresh = False
            if self.rng.random() >= self.p:
                return action                 # otherwise: slipped, the step is lost
        if self.recover and not self.fresh:   # verify the outcome before finishing
            self._look_again()
            return self.act({})
        return {"action": "done"}


class Window(Agent):
    """Remembers only its last k steps."""

    def __init__(self, k: int):
        self.k = k
        self.name = f"window:{k}"

    def reset(self, first_obs, rng):
        super().reset(first_obs, rng)
        self.memory = deque(maxlen=self.k)
        self.last_action = None

    def _belief(self) -> dict:
        state: dict = {}
        for action, obs in self.memory:
            if not obs.get("ok"):
                continue
            if "status" in obs:
                state[obs["service"]] = dict(obs["status"])
            elif obs.get("service") in state:        # effect of an own action still in view
                state[obs["service"]]["running"] = obs["running"]
                state[obs["service"]]["version"] = obs["version"]
        return state

    def act(self, last_obs):
        if self.last_action is not None:
            self.memory.append((self.last_action, last_obs))
        state = self._belief()
        unknown = next((s for s in self.services if s not in state), None)
        if unknown:
            action = {"action": "status", "service": unknown}
        else:
            todo = plan(state)
            action = todo[0] if todo else {"action": "done"}
        self.last_action = action
        return action


class Random(Agent):
    name = "random"

    def act(self, last_obs):
        verb = self.rng.choice(["status", "stop", "upgrade", "start", "start", "done"])
        if verb == "done" and self.rng.random() < 0.9:
            verb = "status"
        return {"action": verb, "service": self.rng.choice(self.services)}


def make(spec: str) -> Agent:
    kind, _, arg = spec.partition(":")
    if kind == "oracle":
        return Oracle()
    if kind == "random":
        return Random()
    if kind in ("slip", "recover"):
        return Slip(float(arg or 0.05), kind == "recover")
    if kind == "window":
        return Window(int(arg or 12))
    raise ValueError(f"unknown agent {spec!r}")
