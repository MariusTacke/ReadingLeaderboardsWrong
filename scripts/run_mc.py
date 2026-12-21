import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rlw import mc  # noqa
from rlw.client import chat, is_reasoning  # noqa
from rlw.runner import run_tasks  # noqa

ROOT = Path(__file__).resolve().parents[1]


def logprob_letter(lp, n):
    try:
        top = lp["content"][0]["top_logprobs"]
    except (TypeError, KeyError, IndexError):
        return None
    best, best_lp = None, -1e9
    for e in top:
        tok = (e.get("token") or "").strip().strip("(").upper()
        if tok in mc.LETTERS[:n] and e["logprob"] > best_lp:
            best, best_lp = tok, e["logprob"]
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=list(mc.LOADERS))
    ap.add_argument("--model", required=True)
    ap.add_argument("--variants", nargs="+", default=mc.VARIANTS)
    ap.add_argument("--modality", default="image", choices=["image", "caption", "none"])
    ap.add_argument("--only-image-items", action="store_true")
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    items = mc.LOADERS[a.bench]()
    if a.only_image_items:
        items = [it for it in items if it.get("has_image") or it.get("image") is not None]
    reasoning = is_reasoning(a.model)

    for variant in a.variants:
        # MMLU original prompt: scored by the highest log-probability option letter (generated letter for reasoning models)
        use_lp = variant == "V0" and a.bench == "mmlu" and not reasoning
        max_tokens = 16000 if reasoning else (1 if use_lp else 1000)

        def fn(it, variant=variant, use_lp=use_lp, max_tokens=max_tokens):
            n = mc.n_options(it)
            r = chat(a.model, mc.messages_for(it, variant, a.modality), max_tokens=max_tokens, logprobs=20 if use_lp else None)
            pred = logprob_letter(r["logprobs"], n) if use_lp else mc.extract_letter(r["text"], n)
            return {"subject": it["subject"], "gold": it["gold"], "has_image": it.get("has_image", it.get("image") is not None),
                    "text": r["text"], "finish_reason": r["finish_reason"], "error": r["error"],
                    "pred": pred, "correct": pred == it["gold"]}

        suffix = f"_r{a.repeat}" if a.repeat else ""
        out = ROOT / "results" / "raw" / a.bench / a.model.replace("/", "_") / f"{variant}_{a.modality}{suffix}.jsonl"
        recs = run_tasks([dict(it, id=it["id"]) for it in items], fn, out, workers=a.workers)
        ok = [r for r in recs if not r.get("error")]
        print(f"{a.bench} {a.model} {variant} {a.modality}: acc={sum(r['correct'] for r in ok) / max(1, len(recs)):.4f} "
              f"n={len(recs)} errors={len(recs) - len(ok)}", flush=True)


if __name__ == "__main__":
    main()
