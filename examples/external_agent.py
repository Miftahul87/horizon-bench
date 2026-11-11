"""A complete external agent in 30 lines. Replace ``choose`` with a model call.

Run it with:
    python -m horizonbench --agent-cmd "python examples/external_agent.py" --episodes 5

The harness sends one JSON observation per line on stdin and expects one JSON
action per line on stdout. Flush after every action.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from horizonbench import plan  # noqa: E402


def choose(services, known, queue):
    """Look at every service once, then follow the shortest plan."""
    for name in services:
        if name not in known:
            return {"action": "status", "service": name}
    return queue.pop(0) if queue else {"action": "done"}


def main():
    services, known, queue, planned = [], {}, [], False
    for line in sys.stdin:
        obs = json.loads(line)
        if obs["type"] == "reset":
            services, known, queue, planned = obs["services"], {}, [], False
        elif obs.get("ok") and "status" in obs:
            known[obs["service"]] = obs["status"]
        if len(known) == len(services) and not planned:
            queue, planned = plan(known), True
        print(json.dumps(choose(services, known, queue)), flush=True)


if __name__ == "__main__":
    main()
