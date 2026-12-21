import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rlw import matsci  # noqa
from rlw.runner import load_jsonl, run_tasks  # noqa

ROOT = Path(__file__).resolve().parents[1]
JUDGES = {"official": matsci.FORMULA_JUDGE_MODEL, "llm": matsci.FORMULA_JUDGE_MODEL, "alt": "openai/gpt-4.1-mini"}


def main():
    # official: rule judge for NUM items, LLM judge for FORMULA items (official scoring)
    # llm, alt: LLM judge on all items with the official and an independent judge model (judge validation)
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--judges", nargs="+", default=["official"], choices=list(JUDGES))
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    items = {it["id"]: it for it in matsci.load()}

    for run in (Path(r) for r in a.runs if "__" not in Path(r).stem):
        recs = {r["id"]: r for r in load_jsonl(run)}
        for judge in a.judges:
            def fn(t, judge=judge):
                r, it = recs[t["id"]], items[t["id"]]
                if judge == "official" and it["type"].upper() == "NUM":
                    return {"correct": bool(r["rule_correct"]), "error": None}
                j = matsci.llm_judge(r["final_answer"], it, model=JUDGES[judge])
                if judge == "official":
                    ok = r["rule_correct"] if not (j["judge_text"] or "").strip() else j["llm_correct"]
                else:
                    ok = matsci.norm_decision(j["judge_text"])
                return {"correct": bool(ok), "judge_text": j["judge_text"], "error": j["judge_error"]}

            out = run.parent / f"{run.stem}__{judge}.jsonl"
            res = run_tasks([{"id": i} for i in recs], fn, out, workers=a.workers)
            print(f"{run.name} {judge}: acc={sum(r['correct'] for r in res) / len(recs):.4f}", flush=True)


if __name__ == "__main__":
    main()
