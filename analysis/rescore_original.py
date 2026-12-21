import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rlw import matsci  # noqa

# Archived o4-mini outputs of our original reproduction (o4-mini is no longer served).
# Only extracted answers were archived, so NUM items are re-scored with the official rule judge.
SRC = ROOT / "external" / "LLM-benchmark-evaluation" / "outputs" / "matscibench"
RUNS = {"reported run": "matscibench_openai_o4-mini_text_only_llm_frac100_seed12_n1048_items.csv",
        "complete run": "matscibench_openai_o4-mini_text_only_llm_frac100_seed41_n1048_items.csv"}


def main():
    items = {it["id"]: it for it in matsci.load()}
    rj, gr = matsci._official()
    math_equal = gr.math_equal
    rj.math_equal = lambda *a, **k: math_equal(*a, **{**k, "timeout": False})
    rows = []
    for name, f in RUNS.items():
        df = pd.read_csv(SRC / f, dtype=str, keep_default_na=False)
        df = df[df.question_id.isin(items)]
        df["orig_correct"] = df.correct == "Y"
        num = df[df.question_id.map(lambda i: items[i]["type"]) == "NUM"]
        rule = num.apply(lambda r: matsci.rule_judge(r.model_extracted_output, items[r.question_id]), axis=1)
        rows.append({"run": name, "n_scored": len(df), "orig_judge_acc_all": df.orig_correct.mean(), "n_num": len(num),
                     "orig_judge_acc_num": num.orig_correct.mean(), "official_rule_acc_num": rule.mean()})
    pd.DataFrame(rows).to_csv(ROOT / "results" / "tables" / "rescore_original.csv", index=False)


if __name__ == "__main__":
    main()
