"""Fetch the corpora into a data directory (default: data/). Pinned to exact versions so results are reproducible.

- GSA TTS handbook (US Government work, public domain + CC0): markdown pages at a fixed commit.
- BEIR SciFact (retrieval benchmark).
"""
import argparse
import io
import subprocess
import urllib.request
import zipfile
from pathlib import Path

HANDBOOK_REPO = "https://github.com/GSA-TTS/handbook.git"
HANDBOOK_COMMIT = "c220f93"
SCIFACT = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, default=Path("data"))
args = ap.parse_args()
args.data.mkdir(parents=True, exist_ok=True)

repo = args.data / "handbook"
if not repo.exists():
    subprocess.run(["git", "clone", "--filter=blob:none", "--sparse", HANDBOOK_REPO, str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "sparse-checkout", "set", "pages"], check=True)
    subprocess.run(["git", "-C", str(repo), "checkout", HANDBOOK_COMMIT], check=True)
print("handbook pages:", len(list((repo / "pages").rglob("*.md"))))

if not (args.data / "scifact").exists():
    with urllib.request.urlopen(SCIFACT) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(args.data)
print("scifact:", sorted(p.name for p in (args.data / "scifact").iterdir()))
