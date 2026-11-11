"""Command line: run an agent across horizons and print the degradation table."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .harness import External, evaluate


def table(rep: dict) -> str:
    out = [f"agent={rep['agent']}  seed={rep['seed']}  episodes/size={rep['episodes_per_size']}",
           "services  opt.steps  success  progress  invalid  false-done  left-down"]
    for r in rep["by_size"]:
        out.append(f"{r['services']:8d}  {r['optimal_steps']:9.1f}  {r['success_rate']:7.0%}  "
                   f"{r['progress']:8.0%}  {r['invalid_actions']:7.2f}  "
                   f"{r['false_done_rate']:10.0%}  {r['left_down']:9.2f}")
    s = rep["summary"]
    out.append(f"overall {s['success_rate']:.0%} | short {s['short_horizon_success']:.0%} -> "
               f"long {s['long_horizon_success']:.0%} | retention {s['retention']} | "
               f"H50 {s['h50_steps']} steps")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="horizonbench")
    ap.add_argument("--agent", default="oracle",
                    help="oracle, random, slip:P, recover:P or window:K")
    ap.add_argument("--agent-cmd", help="external agent command (JSON lines on stdin/stdout)")
    ap.add_argument("--sizes", default="4,8,12,16,20,24", help="service counts, ascending")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed", default="public")
    ap.add_argument("--report", type=Path)
    a = ap.parse_args(argv)
    agent = External(a.agent_cmd) if a.agent_cmd else a.agent
    rep = evaluate(agent, [int(x) for x in a.sizes.split(",")], a.episodes, a.seed)
    print(table(rep))
    if a.report:
        a.report.write_text(json.dumps(rep, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
