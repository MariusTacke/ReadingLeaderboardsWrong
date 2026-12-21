import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

LOCK = threading.Lock()


def load_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_tasks(tasks, fn, out_path, workers=16):
    # Resumable: finished items are kept, failed items are retried. Every item yields one record.
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"]: r for r in load_jsonl(out_path) if not r.get("error")}
    with open(out_path, "w", encoding="utf-8") as f:
        for r in done.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    todo = [t for t in tasks if t["id"] not in done]
    print(f"{out_path.name}: {len(done)} cached, {len(todo)} to run", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, t): t for t in todo}
        for fut in as_completed(futs):
            try:
                res = fut.result()
            except Exception as e:
                res = {"error": f"{type(e).__name__}: {e}"}
            with LOCK, open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": futs[fut]["id"], **res}, ensure_ascii=False) + "\n")
    return load_jsonl(out_path)
