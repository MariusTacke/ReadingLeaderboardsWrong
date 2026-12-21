import base64
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from rlw.client import chat

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "external" / "MatSciBench"

# Prompts copied verbatim from the official repository (methods/prompts.py, evaluation/prompts.py, commit 042be28).
SYSTEM_PROMPT = ("You are a renowned materials science engineering professor with extensive knowledge in the field. "
                 "Your students have presented you with a challenging question related to materials science. "
                 "Please reason step by step, and put the final answer inside a single box using \\boxed{...}. "
                 "Include only the final answer inside the box, without the unit.")
TOOL_SYSTEM_PROMPT = ("You are a renowned materials science engineering professor with extensive knowledge in the field. "
                      "Your students have presented you with a challenging question related to materials science. "
                      "If necessary, you could write a single clean Python code block that computes necessary numeric values. Enclose the code in triple backticks with ```python."
                      "Please reason step by step, if no code is needed, put the final answer inside a single box using \\boxed{...}; "
                      "otherwise, wait for the user to execute the code and give you the execution result, and then put the final answer inside a single box using \\boxed{...}. "
                      "Include only the final answer inside the box, without the unit.")
TOOL_FINAL_ANSWER_PROMPT = "Here are the results of the code execution:\n\n{code_executed}\n\nBased on these results, what is the final answer to the original question?"
JUDGE_SYSTEM_PROMPT = ("As an expert judge, evaluate if the following model's answer matches the reference answer. "
                       "Focus on the numerical values and key concepts. Small numerical differences are tolerable due to approximation errors. "
                       "For numerical answers, a positive/negative sign mismatch is incorrect unless the reference answer explicitly allows both signs. "
                       "Don't solve the problem, just judge if the model answer matches the reference answer. "
                       "Put the final decision ('correct' (if matching) or 'incorrect' (if not matching)) inside a single box using \\boxed{...}. ")
JUDGE_USER_PROMPT = ("Question:\n{question}\n\nReference answer:\n{correct_answer}\n\nModel answer:\n{model_answer}\n\n"
                     "Is the model answer matching the reference answer? ")
FORMULA_JUDGE_MODEL = "google/gemini-2.5-flash-lite"   # current official FORMULA_JUDGE_MODEL


def load():
    df = pd.read_parquet(ROOT / "data" / "matscibench.parquet")
    items = []
    for r in df.to_dict("records"):
        imgs = [im["bytes"] for im in (list(r["image"]) if r["image"] is not None else []) if im is not None]
        items.append({
            "id": r["qid"], "qid": r["qid"], "type": r["type"], "question": r["question"], "answer": str(r["answer"]).strip(),
            "unit": r["unit"] or "", "number_of_answers": r["number_of_answers"], "difficulty": r["difficulty_level"],
            "primary_category": r["primary_category"], "images": imgs,
        })
    return items


def official_question(it):
    q = it["question"]
    if it["unit"].strip():
        if it["number_of_answers"] == "single":
            q += f"The unit of the answer is {it['unit']}."
        else:
            q += f"The units of each required answer are {it['unit']}, respectively."
    return q


def _img_parts(images):
    parts = []
    for raw in images:
        mime = "image/jpeg" if raw[:3] == b"\xff\xd8\xff" else "image/png"
        parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(raw).decode()}"}})
    return parts


def _user(text, images):
    return {"role": "user", "content": [{"type": "text", "text": text}, *_img_parts(images)]} if images else {"role": "user", "content": text}


def build_messages(it, prompt):
    imgs = it["images"]
    if prompt == "official":
        return [{"role": "system", "content": SYSTEM_PROMPT}, _user(official_question(it), imgs)]
    if prompt == "original":          # our original reproduction: system text in the user turn, no unit hint
        return [_user(SYSTEM_PROMPT + "\n\nQuestion:\n" + it["question"], imgs)]
    raise ValueError(prompt)


def extract_boxed(response):
    if not response:
        return ""
    ms = list(re.finditer(r"(?:\\)?boxed\s*\{", response))
    if not ms:
        return ""
    i = ms[-1].end()
    depth, j = 1, i
    while depth > 0 and j < len(response):
        depth += {"{": 1, "}": -1}.get(response[j], 0)
        j += 1
    return "" if depth > 0 else response[i:j - 1].strip()


PRELUDE = (ROOT / "rlw" / "sandbox_prelude.py").read_text()


def _truncate(s, n=400):
    return s[: n // 2] + "..." + s[-n // 2:] if len(s) > n else s


_WRAPPER = r"""
import json as _json, io as _io0, contextlib as _ctx, sys as _sys0
_code = open("snippet.txt", encoding="utf-8").read()
_lines = _code.strip().split("\n")
_g = {"__name__": "__main__"}
try:
    if "input(" in _code:
        raise RuntimeError("input() not allowed")
    _buf = _io0.StringIO()
    if _AUTO and "print(" not in _lines[-1]:
        with _ctx.redirect_stdout(_buf):
            exec("\n".join(_lines[:-1]), _g)
        _res = eval(_lines[-1], _g)
    else:
        with _ctx.redirect_stdout(_buf):
            exec("\n".join(_lines), _g)
        _res = _buf.getvalue()
    _out, _rep = str(_res), "Done"
except BaseException as _e:
    _out, _rep = "", type(_e).__name__ + ": " + str(_e)[:200]
_sys0.__stdout__.write("@@RESULT@@" + _json.dumps({"res": _out, "rep": _rep}))
"""


def execute_code(code, timeout=30, auto_mode=True):
    # Official executor semantics (auto_mode=True): stdout if the last line prints, otherwise the value of the last
    # line; '' on error; 400-character truncation. auto_mode=False returns stdout only (ablation).
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "snippet.txt").write_text(code, encoding="utf-8")
        src = Path(d) / "runner.py"
        src.write_text(PRELUDE + f"\n_AUTO = {bool(auto_mode)}\n" + _WRAPPER, encoding="utf-8")
        try:
            p = subprocess.run([sys.executable, "-I", str(src)], cwd=d, capture_output=True, text=True, timeout=timeout,
                               encoding="utf-8", errors="replace")
            if "@@RESULT@@" in p.stdout:
                r = json.loads(p.stdout.split("@@RESULT@@", 1)[1])
                res, report = r["res"], r["rep"]
            else:
                res, report = "", (p.stderr.strip().splitlines() or ["error"])[-1]
        except subprocess.TimeoutExpired:
            res, report = "", "Timeout Error"
    return _truncate(str(res).strip()), report


def solve(it, model, method="base", prompt="official", max_tokens=8192):
    msgs = build_messages(it, prompt)
    if method in ("tool", "tool_stdout"):
        msgs[0] = {"role": "system", "content": TOOL_SYSTEM_PROMPT}
    r = chat(model, msgs, max_tokens=max_tokens, temperature=0.0)
    out = {"full_output": r["text"], "finish_reason": r["finish_reason"], "error": r["error"]}
    final_text = r["text"]
    if method in ("tool", "tool_stdout") and not r.get("error"):
        blocks = re.findall(r"```python(.*?)```", r["text"], re.DOTALL)
        if blocks:
            executed = ""
            for k, b in enumerate(blocks):
                res, rep = execute_code(b, auto_mode=(method == "tool"))
                executed += f"Code block {k+1} execution result:\n{res}\n\n"
            follow = msgs + [{"role": "assistant", "content": r["text"]},
                             {"role": "user", "content": TOOL_FINAL_ANSWER_PROMPT.format(code_executed=executed)}]
            r2 = chat(model, follow, max_tokens=max_tokens, temperature=0.0)
            out["error"] = r2["error"]
            out["full_output"] = r["text"] + "\n\n" + "-" * 60 + "\n\n" + executed + "\n\n" + "-" * 60 + "\n\n" + r2["text"]
            final_text = r2["text"]
    out["final_answer"] = extract_boxed(final_text)
    return out


def _official():
    if str(OFFICIAL) not in sys.path:
        sys.path.insert(0, str(OFFICIAL))
    import evaluation.rule_judge as rj  # noqa
    import evaluation.grader as gr  # noqa
    return rj, gr


def set_tolerance(tol):
    # Patches the official grader's hard-coded 5% relative tolerance (two places).
    rj, gr = _official()
    from math import isclose

    def compare_values(model_values, reference_values, _tol=tol):
        mism = []
        for i, (m, ref) in enumerate(zip(model_values, reference_values), start=1):
            if ref == 0:
                if abs(m) > 1e-12:
                    mism.append(f"#{i}")
                continue
            if (m < 0 < ref) or (ref < 0 < m):
                mism.append(f"#{i} sign")
                continue
            if abs(m - ref) / abs(ref) > _tol:
                mism.append(f"#{i}")
        return mism

    def numeric_equal(prediction, reference, _tol=tol):
        return isclose(reference, prediction, rel_tol=_tol)

    rj.compare_values = compare_values
    gr.numeric_equal = numeric_equal


def rule_judge(final_answer, it):
    rj, gr = _official()
    if it["type"].upper() == "NUM":
        return bool(rj.judge_num_answer(final_answer, it["answer"], it["number_of_answers"] == "multiple")["is_correct"])
    if not final_answer:
        return False
    try:
        return bool(gr.math_equal(final_answer, it["answer"], include_percentage=False, timeout=True))
    except Exception:
        return False


def llm_judge(final_answer, it, model=FORMULA_JUDGE_MODEL, max_tokens=4096):
    if not final_answer:
        return {"llm_correct": False, "judge_text": "empty", "judge_error": None}
    msgs = [{"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": JUDGE_USER_PROMPT.format(question=official_question(it), correct_answer=it["answer"], model_answer=final_answer)}]
    r = chat(model, msgs, max_tokens=max_tokens, temperature=0.0)
    dec = extract_boxed(r["text"]).lower().strip().replace('"', "")
    return {"llm_correct": dec == "correct", "judge_text": r["text"], "judge_error": r["error"]}



def norm_decision(text):
    # Lenient verdict parser for the judge validation: last boxed content without \text{} wrappers.
    d = extract_boxed(text if isinstance(text, str) else "")
    d = re.sub(r"\\(?:text|mathrm|textbf)\{([^}]*)\}", r"\1", d)
    return d.strip().strip("$").strip().lower().replace('"', "") == "correct"
