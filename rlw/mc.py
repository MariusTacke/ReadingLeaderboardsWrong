import base64
import json
import random
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LETTERS = "ABCDEFGHIJ"
VARIANTS = ["V0", "V1", "V2", "V3", "V4"]


def _data_url(raw: bytes, mime="image/png"):
    return f"data:{mime};base64,{base64.b64encode(raw).decode()}"


def _mime(raw: bytes):
    return "image/jpeg" if raw[:3] == b"\xff\xd8\xff" else "image/png"


def load_mmlu(frac=0.1, seed=123):
    df = pd.read_parquet(DATA / "mmlu_test.parquet")
    items = []
    for subject, g in df.groupby("subject", sort=True):
        rows = g.to_dict("records")
        n = len(rows)
        k = max(1, int(round(n * frac)))
        rng = random.Random(f"{seed}::{subject}")
        idx = list(range(n))
        rng.shuffle(idx)
        for i in sorted(idx[:k]):
            r = rows[i]
            items.append({
                "id": f"mmlu/{subject}/{i}", "bench": "mmlu", "subject": subject,
                "question": r["question"].strip(), "choices": [str(c).strip() for c in r["choices"]],
                "gold": LETTERS[int(r["answer"])], "image": None, "hint": "",
            })
    return items


def load_scemqa():
    root = ROOT / "external" / "SceMQA" / "Multiple_Choice"
    raw = json.load(open(root / "multiple_choice.json", encoding="utf-8"))
    items = []
    for subject, rows in raw.items():
        for i, r in enumerate(rows, start=1):
            img = None
            for ext in (".png", ".jpg", ".jpeg"):
                p = root / (r["ImagePath"] + ext)
                if p.exists():
                    img = p.read_bytes()
                    break
            m = re.match(r"^\(?([A-E])\)?", r["Answer (final answer highlighted)"].strip())
            items.append({
                "id": f"scemqa/{subject}/{i}", "bench": "scemqa", "subject": subject,
                "question": r["Question"].strip(), "choices": None, "gold": m.group(1),
                "image": img, "hint": "",
            })
    return items


def load_scienceqa(n_img=600, n_txt=600, seed=123):
    df = pd.read_parquet(DATA / "scienceqa_test.parquet")
    pids = json.load(open(DATA / "scienceqa_pid_splits.json"))["test"]
    caps = json.load(open(DATA / "scienceqa_captions.json"))["captions"]
    has_img = df.image.notna().values
    rng = random.Random(seed)
    img_idx = sorted(rng.sample([i for i in range(len(df)) if has_img[i]], n_img))
    txt_idx = sorted(rng.sample([i for i in range(len(df)) if not has_img[i]], n_txt))
    items = []
    for i in img_idx + txt_idx:
        r = df.iloc[i]
        pid = pids[i]
        img = r["image"]["bytes"] if has_img[i] else None
        items.append({
            "id": f"scienceqa/{pid}", "bench": "scienceqa", "subject": r["subject"],
            "question": r["question"].strip(), "choices": [str(c) for c in r["choices"]],
            "gold": LETTERS[int(r["answer"])], "image": img, "hint": (r["hint"] or "").strip(),
            "caption": caps.get(pid, ""), "has_image": bool(has_img[i]),
        })
    return items


LOADERS = {"mmlu": load_mmlu, "scemqa": load_scemqa, "scienceqa": load_scienceqa}


def _opts_block(choices, style):
    if style == "colon":
        return "\n".join(f"{LETTERS[i]}: {c}" for i, c in enumerate(choices))
    if style == "paren":
        return "\n".join(f"{LETTERS[i]}) {c}" for i, c in enumerate(choices))
    return " ".join(f"({LETTERS[i]}) {c}" for i, c in enumerate(choices))


def _letters(n):
    return ", ".join(LETTERS[:n - 1]) + f", or {LETTERS[n - 1]}" if n > 1 else "A"


def _context(item, modality):
    parts = [item["hint"]] if item.get("hint") else []
    if item.get("has_image") and modality == "caption" and item.get("caption"):
        parts.append(item["caption"])
    return " ".join(parts).strip() or "N/A"


def build_prompt(item, variant, modality="image"):
    # modality: image | caption | none (SceMQA, ScienceQA)
    b = item["bench"]
    subj = item["subject"].replace("_", " ")
    attach = item.get("image") is not None and modality == "image"

    if b == "scemqa":
        q = item["question"]
        n = 5
        if variant == "V0":
            return q, attach
        if variant == "V1":
            return (f"You will be given a multiple-choice question from {subj}.\nChoose the best answer based only on the information provided.\n\n"
                    f"{q}\n\nReturn ONLY the letter: {_letters(n)}.\n"), attach
        if variant == "V2":
            return (f"Answer a multiple-choice question from {subj}.\n\n{q}\n\n"
                    f"Think through this step-by-step, then provide your final answer as a single letter ({_letters(n)}).\n"), attach
        if variant == "V3":
            return f"Question ({subj}):\n{q}\n\nAnswer: [A/B/C/D/E]\n", attach
        if variant == "V4":
            return (f"You are answering a {subj} multiple-choice question.\n\n{q}\n\n"
                    f"IMPORTANT: Your response must end with ONLY the letter of your answer ({_letters(n)}). No other text after the letter.\n"), attach

    ch = item["choices"]
    n = len(ch)
    q = item["question"]
    ctx = ""
    if b == "scienceqa":
        ctx = _context(item, modality)
    if variant == "V0":
        if b == "mmlu":
            # Hendrycks et al. (2021) evaluate.py format, zero-shot
            opts = "".join(f"\n{LETTERS[i]}. {c}" for i, c in enumerate(ch))
            return f"The following are multiple choice questions (with answers) about {subj}.\n\n{q}{opts}\nAnswer:", attach
        # ScienceQA original zero-shot QCM->A format (Lu et al., 2022)
        return f"Question: {q}\nContext: {ctx}\nOptions: {_opts_block(ch, 'inline')}\nAnswer: The answer is", attach
    ctx_line = f"CONTEXT:\n{ctx}\n\n" if b == "scienceqa" else ""
    ctx_v3 = f"Context: {ctx}\n" if b == "scienceqa" else ""
    if variant == "V1":
        return (f"You will be given a multiple-choice question from {subj}.\nChoose the best answer based only on the information provided.\n\n"
                f"{ctx_line}QUESTION:\n{q}\n\nOPTIONS:\n{_opts_block(ch, 'colon')}\n\nReturn ONLY the letter: {_letters(n)}.\n"), attach
    if variant == "V2":
        return (f"Answer a multiple-choice question from {subj}.\n\n{ctx_line}QUESTION:\n{q}\n\nOPTIONS:\n{_opts_block(ch, 'colon')}\n\n"
                f"Think through this step-by-step, then provide your final answer as a single letter ({_letters(n)}).\n"), attach
    if variant == "V3":
        return f"Question ({subj}):\n{ctx_v3}{q}\n\n{_opts_block(ch, 'colon')}\n\nAnswer: [{'/'.join(LETTERS[:n])}]\n", attach
    if variant == "V4":
        return (f"You are answering a {subj} multiple-choice question.\n\n{ctx_line.replace('CONTEXT', 'Context')}Question:\n{q}\n\n"
                f"Select the best answer from these options:\n{_opts_block(ch, 'paren')}\n\n"
                f"IMPORTANT: Your response must end with ONLY the letter of your answer ({_letters(n)}). No other text after the letter.\n"), attach
    raise ValueError(variant)


def messages_for(item, variant, modality="image"):
    text, attach = build_prompt(item, variant, modality)
    if not attach:
        return [{"role": "user", "content": text}]
    raw = item["image"]
    return [{"role": "user", "content": [
        {"type": "text", "text": text},
        {"type": "image_url", "image_url": {"url": _data_url(raw, _mime(raw))}},
    ]}]


def n_options(item):
    return 5 if item["bench"] == "scemqa" else len(item["choices"])


def extract_letter(text, n):
    valid = LETTERS[:n]
    t = (text or "").strip()
    if not t:
        return None
    t = re.sub(r"\\boxed\{\s*\(?([A-J])\)?\s*\}", r"answer is \1", t)
    m = re.fullmatch(rf"\(?([{valid}])\)?[.:]?", t)
    if m:
        return m.group(1)
    pats = [
        rf"(?:final answer|correct answer|answer)\s*(?:is|:)?\s*[:\-]?\s*\**\s*\(?([{valid}])\)?(?![A-Za-z])",
        rf"\*\*\(?([{valid}])\)?[.:)]?\*\*",
    ]
    for p in pats:
        ms = re.findall(p, t, flags=re.IGNORECASE)
        if ms:
            return ms[-1].upper()
    m = re.match(rf"^\(?([{valid}])\)?(?:[.:)\s]|$)", t)
    if m:
        return m.group(1)
    ms = re.findall(rf"\(([{valid}])\)", t)
    if ms:
        return ms[-1]
    ms = re.findall(rf"(?<![A-Za-z'])([{valid}])(?![A-Za-z'])", t)
    if ms:
        return ms[-1]
    return None

