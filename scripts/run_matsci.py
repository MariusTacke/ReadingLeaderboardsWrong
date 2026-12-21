import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rlw import matsci  # noqa
from rlw.runner import run_tasks  # noqa

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--method", default="base", choices=["base", "tool", "tool_stdout"])
    ap.add_argument("--prompt", default="official", choices=["official", "original"])
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    items = {it["id"]: it for it in matsci.load() if not it["images"]}

    def fn(t):
        it = items[t["id"]]
        out = matsci.solve(it, a.model, a.method, a.prompt, a.max_tokens)
        out.update({"type": it["type"], "gold": it["answer"], "rule_correct": matsci.rule_judge(out["final_answer"], it)})
        return out

    name = f"{a.method}_{a.prompt}_mt{a.max_tokens}" + (f"_r{a.repeat}" if a.repeat else "")
    out = ROOT / "results" / "raw" / "matscibench" / a.model.replace("/", "_") / f"{name}.jsonl"
    recs = run_tasks([{"id": i} for i in items], fn, out, workers=a.workers)
    print(f"{a.model} {name}: rule-acc={sum(bool(r.get('rule_correct')) for r in recs) / len(recs):.4f} n={len(recs)} "
          f"errors={sum(bool(r.get('error')) for r in recs)}", flush=True)


if __name__ == "__main__":
    main()
