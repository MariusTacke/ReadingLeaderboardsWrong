import os
import random
import time

import requests

BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
# Each model family is pinned to its first-party provider; fallbacks are disabled.
PROVIDERS = {"openai/": ["OpenAI", "Azure"], "google/": ["Google AI Studio", "Google"]}
REASONING_PREFIXES = ("openai/o1", "openai/o3", "openai/o4", "openai/gpt-5")


def is_reasoning(model):
    return model.startswith(REASONING_PREFIXES)


def chat(model, messages, max_tokens=1024, temperature=0.0, logprobs=None, retries=8, timeout=600):
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens}
    if not is_reasoning(model):
        payload["temperature"] = temperature
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = logprobs
    for prefix, order in PROVIDERS.items():
        if model.startswith(prefix):
            payload["provider"] = {"order": order, "allow_fallbacks": False}
    headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}", "Content-Type": "application/json"}

    last = None
    for attempt in range(retries):
        try:
            r = requests.post(BASE_URL, headers=headers, json=payload, timeout=timeout)
            if r.status_code == 200:
                data = r.json()
                if data.get("choices"):
                    ch = data["choices"][0]
                    return {"text": (ch.get("message") or {}).get("content") or "", "finish_reason": ch.get("finish_reason"),
                            "logprobs": ch.get("logprobs"), "error": None}
                last = f"bad body: {str(data)[:300]}"
            else:
                last = f"HTTP {r.status_code}: {r.text[:300]}"
                if r.status_code in (400, 401, 403, 404):
                    break
        except requests.RequestException as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(min(60, 2 ** attempt + random.random()))
    return {"text": "", "finish_reason": None, "logprobs": None, "error": last}
