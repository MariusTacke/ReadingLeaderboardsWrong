import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rlw.mmlu_categories import category  # noqa
from rlw.stats import kappa, paired_diff, wilson  # noqa

ITEMS = ROOT / "results" / "items"
TAB = ROOT / "results" / "tables"
MODELS = ["gpt-4o-mini", "gpt-4o", "gpt-5-mini"]
MC = ["mmlu", "scemqa", "scienceqa"]


def load_mc(bench):
    df = pd.read_csv(ITEMS / f"{bench}_items.csv")
    df["group"] = df.subject.map(category) if bench == "mmlu" else df.subject
    return df


def run(df, **keys):
    d = df
    for k, v in keys.items():
        d = d[d[k] == v]
    return d.set_index("id").sort_index()


def acc_row(d, **keys):
    k, n = int(d.correct.sum()), len(d)
    lo, hi = wilson(k, n)
    return {**keys, "n": n, "acc": k / n, "ci_lo": lo, "ci_hi": hi}


def prompt_variants():
    rows, spread = [], []
    for bench in MC:
        df = load_mc(bench)
        for model in MODELS:
            runs = {v: run(df, model=model, variant=v, modality="image", run=0) for v in ["V0", "V1", "V2", "V3", "V4"]}
            rows += [acc_row(d, bench=bench, model=model, variant=v) for v, d in runs.items()]
            acc = {v: d.correct.mean() for v, d in runs.items()}
            lo, hi = min(acc, key=acc.get), max(acc, key=acc.get)
            spread.append({"bench": bench, "model": model, "worst": lo, "best": hi,
                           **paired_diff(runs[lo].correct, runs[hi].loc[runs[lo].index].correct)})
    pd.DataFrame(rows).to_csv(TAB / "prompt_variants.csv", index=False)
    pd.DataFrame(spread).to_csv(TAB / "prompt_spread.csv", index=False)


def cot_by_subject():
    rows = []
    for bench in ["mmlu", "scemqa"]:
        df = load_mc(bench)
        for model in MODELS:
            a, b = run(df, model=model, variant="V1", modality="image", run=0), run(df, model=model, variant="V2", modality="image", run=0)
            b = b.loc[a.index]
            for g in ["ALL"] + sorted(a.group.unique()):
                ids = a.index if g == "ALL" else a.index[a.group == g]
                rows.append({"bench": bench, "model": model, "subject": g, **paired_diff(a.loc[ids].correct, b.loc[ids].correct)})
    pd.DataFrame(rows).to_csv(TAB / "cot_by_subject.csv", index=False)


def modality():
    rows = []
    for bench in ["scienceqa", "scemqa"]:
        df = load_mc(bench)
        for model in MODELS:
            for v in ["V0", "V2"]:
                img = run(df, model=model, variant=v, modality="image", run=0)
                img = img[img.has_image]
                for m in ["caption", "none"]:
                    d = run(df, model=model, variant=v, modality=m, run=0)
                    if len(d):
                        d = d.loc[img.index]
                        rows.append({"bench": bench, "model": model, "variant": v, "modality": m, "acc_image": img.correct.mean(),
                                     "acc": d.correct.mean(), **paired_diff(img.correct, d.correct)})
    pd.DataFrame(rows).to_csv(TAB / "modality.csv", index=False)


def repeats():
    rows = []
    for bench in MC + ["matscibench"]:
        df = pd.read_csv(ITEMS / f"{bench}_items.csv")
        col = "rule_correct" if bench == "matscibench" else "correct"
        keys = ["model", "method", "prompt", "max_tokens"] if bench == "matscibench" else ["model", "variant", "modality"]
        for key, g in df.groupby(keys):
            if g.run.nunique() < 2:
                continue
            m = g.pivot(index="id", columns="run", values=col).astype(bool)
            accs = m.mean()
            rows.append({"bench": bench, **dict(zip(keys, key)), "n_runs": m.shape[1], "n": len(m),
                         "acc_min": accs.min(), "acc_max": accs.max(), "frac_items_flipping": (m.min(axis=1) != m.max(axis=1)).mean()})
    pd.DataFrame(rows).to_csv(TAB / "repeats.csv", index=False)


def matscibench():
    df = pd.read_csv(ITEMS / "matscibench_items.csv")
    rows = []
    for key, g in df[df.run == 0].groupby(["model", "method", "prompt", "max_tokens"]):
        rows.append({**acc_row(g, **dict(zip(["model", "method", "prompt", "max_tokens"], key))),
                     "acc_rule_judge": g.rule_correct.mean(), "frac_truncated": (g.finish_reason == "length").mean()})
    pd.DataFrame(rows).to_csv(TAB / "matscibench_runs.csv", index=False)

    rows = []
    for model, g in df[(df.run == 0) & df.llm_judge_correct.notna()].groupby("model"):
        num, frm = g[g.type == "NUM"], g[g.type == "FORMULA"]
        L, A, R = (num[c].astype(bool) for c in ["llm_judge_correct", "alt_judge_correct", "rule_correct"])
        rows.append({"model": model, "n_num": len(num), "n_formula": len(frm), "acc_official": g.correct.mean(),
                     "acc_llm_judge_all_items": g.llm_judge_correct.astype(bool).mean(),
                     "num_rule_acc": R.mean(), "num_llm_acc": L.mean(), "num_rule_vs_llm_kappa": kappa(R, L),
                     "num_rule_vs_alt_kappa": kappa(R, A),
                     "formula_llm_vs_alt_agree": (frm.llm_judge_correct.astype(bool) == frm.alt_judge_correct.astype(bool)).mean()})
    pd.DataFrame(rows).to_csv(TAB / "judge_validation.csv", index=False)


if __name__ == "__main__":
    TAB.mkdir(parents=True, exist_ok=True)
    prompt_variants()
    cot_by_subject()
    modality()
    repeats()
    matscibench()
