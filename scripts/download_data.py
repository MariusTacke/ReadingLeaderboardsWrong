import subprocess
from pathlib import Path

import requests
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXT = ROOT / "external"
REPOS = {
    "MatSciBench": ("https://github.com/Jun-Kai-Zhang/MatSciBench", "042be2852ea6005a021d03f6501b0a56349bbda0"),
    "SceMQA": ("https://github.com/SceMQA/SceMQA", None),
    "LLM-benchmark-evaluation": ("https://github.com/ShivamSuri05/LLM-benchmark-evaluation", "f5a343ddf6229ba45b6d566b034fd4db84df34ce"),
}
SCIENCEQA = "https://raw.githubusercontent.com/lupantech/ScienceQA/main/data"


def git(*args, cwd=None):
    subprocess.run(["git", *args], cwd=cwd, check=True)


def main():
    DATA.mkdir(exist_ok=True)
    EXT.mkdir(exist_ok=True)
    for name, (url, commit) in REPOS.items():
        if not (EXT / name).exists():
            git("clone", url, str(EXT / name))
        if commit:
            git("checkout", "-q", commit, cwd=EXT / name)

    for name, path, kwargs in [("matscibench", "JunkaiZ/MatSciBench", {}), ("mmlu_test", "cais/mmlu", {"name": "all"}),
                               ("scienceqa_test", "derek-thomas/ScienceQA", {})]:
        out = DATA / f"{name}.parquet"
        if not out.exists():
            load_dataset(path, split="test", **kwargs).to_parquet(str(out))
    for name, url in [("scienceqa_captions.json", f"{SCIENCEQA}/captions.json"),
                      ("scienceqa_pid_splits.json", f"{SCIENCEQA}/scienceqa/pid_splits.json")]:
        if not (DATA / name).exists():
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            (DATA / name).write_bytes(r.content)


if __name__ == "__main__":
    main()
