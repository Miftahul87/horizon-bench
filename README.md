# horizon-bench

[![ci](https://github.com/Miftahul87/horizon-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Miftahul87/horizon-bench/actions/workflows/ci.yml)

A harness that measures **how an agent's reliability changes as the task gets
longer**, and reports why it failed, not only whether it did.

The task is a rolling upgrade of interdependent services. The agent is given
service names and five actions (`status`, `stop`, `upgrade`, `start`, `done`).
It has to discover the dependency graph and then carry out a plan in which
every step depends on earlier ones: a service can only be stopped once
everything that depends on it is down, and only started once everything it
depends on is up at the target version. The number of services sets the
horizon, from about 14 actions (4 services) to about 81 (24 services).

Everything is generated from a seed and fully deterministic. Standard library
only.

## Install

```bash
pip install git+https://github.com/Miftahul87/horizon-bench
horizonbench --help
```

Python 3.11+. You can also run it from a checkout with `python -m`.

## What gets measured

Per horizon and overall:

| metric | meaning |
|---|---|
| success | called `done` with every service running at its target |
| H50 | horizon, in optimal steps, where success falls to 50% (interpolated) |
| retention | success on the longest third of horizons divided by the shortest third |
| false-done | called `done` while the system was not in the goal state |
| invalid actions, first invalid step | refused actions, and when the first one happened |
| progress | share of services in their goal state at the end |
| left-down | services left stopped: the damage a failed run leaves behind |
| steps over optimal | efficiency of successful runs |

## Measured results

200 episodes per size, sizes 4 to 24 services, seed `public`. Reports are in
`results/`. The agents are **scripted reference agents, not language models**:
each one isolates a single failure mechanism, so the metrics can be checked
against behaviour that is known in advance.

Success rate by number of services (mean optimal steps in brackets):

| agent | 4 (14) | 8 (27) | 12 (40) | 16 (54) | 20 (67) | 24 (81) | H50 | retention |
|---|---|---|---|---|---|---|---|---|
| `oracle` plans once, never errs | 100% | 100% | 100% | 100% | 100% | 100% | none | 1.00 |
| `slip:0.02` silently drops 2% of steps | 87% | 67% | 65% | 49% | 42% | 30% | 53 | 0.47 |
| `slip:0.05` silently drops 5% of steps | 68% | 39% | 25% | 13% | 10% | 7% | 22 | 0.15 |
| `recover:0.05` same slips, re-checks and re-plans | 92% | 70% | 49% | 31% | 10% | 4% | 39 | 0.08 |
| `window:24` remembers only its last 24 steps | 100% | 100% | 100% | 0% | 0% | 0% | 47 | 0.00 |
| `window:40` remembers only its last 40 steps | 100% | 100% | 100% | 100% | 70% | 0% | 71 | 0.35 |
| `random` | 0% | 0% | 0% | 0% | 0% | 0% | | |

What the other metrics add:

* **Same success rate, different failure.** At 20 services `slip:0.05` and
  `recover:0.05` both succeed about 10% of the time. But `slip` calls `done`
  on a broken system in 91% of episodes, and `recover` in 0%: it runs out of
  step budget while still verifying. One fails silently, the other fails
  honestly. A single success number hides that.
* **Unnoticed slips compound.** Both `slip` agents lose more than half their
  success between the shortest and longest horizons. For `slip:0.05`, invalid
  actions per episode grow from 1 to 17 as later steps trip over the skipped one.
* **A fixed memory fails at a cliff, with zero invalid actions.** The `window`
  agents never issue a refused action. They fail by re-reading what they have
  forgotten until the budget runs out, and they leave up to 18 services down
  on average when that happens mid-plan.

## Quick start

```bash
python -m unittest discover -s unit_tests -t .       # about 2 s
python -m horizonbench --agent oracle
python -m horizonbench --agent slip:0.05 --episodes 200 --report report.json
python -m horizonbench --agent window:24 --sizes 8,12,16,20 --seed my-seed
```

## Running your own agent

Any program that speaks JSON lines on stdin/stdout:

```bash
python -m horizonbench --agent-cmd "python examples/external_agent.py" --episodes 20
```

The harness starts one process per episode and sends

```json
{"type": "reset", "services": ["auth", "cart"], "budget": 25, "actions": ["status", "stop", "upgrade", "start", "done"], "goal": "..."}
```

The agent answers with one action per line, for example
`{"action": "stop", "service": "cart"}`, and receives the result:

```json
{"type": "result", "ok": false, "error": "dependents_running", "detail": "cart is needed by ['checkout']"}
```

`examples/external_agent.py` is a complete agent in about 30 lines; replace
its `choose` function with a model call. A crash, a timeout or an unreadable
line ends the episode as a failed `done`.

The step budget is 1.5 times the optimal step count plus 5, so there is room
for some mistakes and re-checks but not for wandering.

## What the tests check

* every refusal rule of the world, and that malformed actions are refused instead of raising
* `plan()` is valid from random reachable states (60 random walks)
* `plan()` is **shortest**: breadth-first search over the complete state space
  agrees with it on 36 small worlds
* the oracle succeeds everywhere in exactly the optimal number of steps
* results are identical for the same seed and different for another seed
* each reference agent degrades the way its mechanism predicts (the claims in
  the list above are assertions in the test suite)
* external agents: the example solves the task; crashes, garbage output and an
  immediate `done` are scored as failures

One real bug was found this way: an action whose `service` was a JSON list
raised a `TypeError` inside the world instead of being refused.

## Known limitations

* **No language model has been run on it.** The reference agents show that the
  metrics separate known failure mechanisms. Whether models degrade in the
  same shapes is not established here.
* **One task family.** Everything is a rolling upgrade. A planner that knows
  the domain solves it perfectly at any length, as the oracle does, so this
  measures execution reliability over a long dependent sequence, not general
  long-horizon reasoning.
* **Discovery is cheap.** One `status` call per service reveals the graph.
  There is no hidden or changing state and no partial observability beyond that.
* **H50 and retention depend on the sizes you choose.** Compare agents on the
  same `--sizes` and `--seed`.
* At most 24 services (the name list). The longest horizon is about 81 steps.

## Layout

```
horizonbench/world.py    the upgrade world, its rules, and the shortest-plan function
horizonbench/agents.py   reference agents: oracle, slip, recover, window, random
horizonbench/harness.py  episode loop, external-agent adapter, metrics
examples/                a minimal external agent
unit_tests/              19 tests
results/                 summaries behind the table above
```

Tested locally on Python 3.11 and 3.13 on Linux.

## License

MIT
