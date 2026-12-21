import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rlw.runner import load_jsonl  # noqa

RAW = ROOT / "results" / "raw"
OUT = ROOT / "results" / "items"


def model_name(slug):
    return slug.split("_", 1)[1]


def mc(bench):
    rows = []
    for p in sorted((RAW / bench).glob("*/*.jsonl")):
        variant, modality, *rep = p.stem.split("_")
        for r in load_jsonl(p):
            err = bool(r.get("error"))
            rows.append({"model": model_name(p.parent.name), "variant": variant, "modality": modality,
                         "run": int(rep[0][1:]) if rep else 0, "id": r["id"], "subject": r["subject"],
                         "has_image": bool(r.get("has_image")), "gold": r["gold"], "pred": None if err else r.get("pred"),
                         "correct": bool(r.get("correct")) and not err, "error": err})
    return pd.DataFrame(rows).sort_values(["model", "variant", "modality", "run", "id"])


def matsci():
    rows = []
    for p in sorted((RAW / "matscibench").glob("*/*.jsonl")):
        if "__" in p.stem:
            continue
        method, prompt, mt, *rep = p.stem.split("_")
        if method == "tool" and prompt == "stdout":
            method, prompt, mt, *rep = "tool_stdout", mt, *rep
        judged = {j: {r["id"]: r for r in load_jsonl(p.with_name(f"{p.stem}__{j}.jsonl"))} for j in ["official", "llm", "alt"]}
        for r in load_jsonl(p):
            err = bool(r.get("error"))
            row = {"model": model_name(p.parent.name), "method": method, "prompt": prompt, "max_tokens": int(mt[2:]),
                   "run": int(rep[0][1:]) if rep else 0, "id": r["id"], "type": r["type"], "finish_reason": r.get("finish_reason"),
                   "final_answer": r.get("final_answer"), "rule_correct": bool(r.get("rule_correct")) and not err, "error": err}
            for j, col in [("official", "correct"), ("llm", "llm_judge_correct"), ("alt", "alt_judge_correct")]:
                if judged[j]:
                    row[col] = bool(judged[j].get(r["id"], {}).get("correct"))
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["model", "method", "prompt", "max_tokens", "run", "id"])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for bench in ["mmlu", "scemqa", "scienceqa"]:
        mc(bench).to_csv(OUT / f"{bench}_items.csv", index=False)
    matsci().to_csv(OUT / "matscibench_items.csv", index=False)
