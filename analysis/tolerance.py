import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rlw import matsci  # noqa

TOLS = [0.005, 0.01, 0.02, 0.05, 0.10]


def main():
    # NUM items are re-judged at each tolerance; FORMULA items keep their official decision
    items = {it["id"]: it for it in matsci.load()}
    rj, gr = matsci._official()
    math_equal = gr.math_equal
    rj.math_equal = lambda *a, **k: math_equal(*a, **{**k, "timeout": False})
    df = pd.read_csv(ROOT / "results" / "items" / "matscibench_items.csv", dtype={"final_answer": str}, keep_default_na=False)
    df = df[(df.method == "base") & (df.prompt == "official") & (df.max_tokens == 8192) & (df.run == 0)]
    rows = []
    for model, g in df.groupby("model"):
        g = g.set_index("id")
        num = g.index[g.type == "NUM"]
        for tol in TOLS:
            matsci.set_tolerance(tol)
            with ThreadPoolExecutor(8) as ex:
                res = list(ex.map(lambda i: matsci.rule_judge(g.loc[i, "final_answer"], items[i]), num))
            correct = g.correct.astype(str).eq("True")
            correct.loc[num] = res
            rows.append({"model": model, "tolerance": tol, "acc": correct.mean(), "n": len(g)})
    pd.DataFrame(rows).to_csv(ROOT / "results" / "tables" / "tolerance.csv", index=False)


if __name__ == "__main__":
    main()
