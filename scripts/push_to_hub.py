"""Publish the served probe + model card to the Hugging Face Hub (rubric: model card on HF Hub).

    modal volume get cageshift-data artifacts/current.json release/
    modal volume get cageshift-data artifacts/runs/<RUN_ID> release/
    HF_TOKEN=hf_xxx python scripts/push_to_hub.py release/<RUN_ID> <hf-user>/cageshift-probe ["Your Name <you@example.com>"]

Uploads: README.md (= MODEL_CARD.md), probe.npz, probe_meta.json, results.json, summary CSVs, plot.
Never uploads images (third-party copyright) or per-image predictions with filenames.
"""
import os, shutil, sys, tempfile
from pathlib import Path
from huggingface_hub import HfApi

run_dir, repo_id = Path(sys.argv[1]), sys.argv[2]
token = os.environ.get("HF_TOKEN") or sys.exit("set HF_TOKEN (write token) in your environment — never in code")
with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    card = (run_dir / "MODEL_CARD.md").read_text()
    if len(sys.argv) > 3:                                     # fill the contact line without re-running the experiment
        import re
        card = re.sub(r"(- \*\*Contact:\*\* ).*", lambda m: m.group(1) + sys.argv[3], card)
    (t / "README.md").write_text(card)
    for f in ["probe/probe.npz", "probe/probe_meta.json", "results.json", "runs.csv", "summary_tests.csv", "caged_acc_vs_k.png"]:
        if (run_dir / f).exists():
            shutil.copy(run_dir / f, t / Path(f).name)
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=str(t), repo_id=repo_id, repo_type="model",
                      commit_message=f"cageshift run {run_dir.name}")
print(f"https://huggingface.co/{repo_id}")
