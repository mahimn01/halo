"""Create the public reviewer chapter and its supporting downloads."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys

SITE = Path(__file__).resolve().parents[1]
ROOT = SITE.parent if (SITE.parent / "sunlight/runner.py").is_file() else SITE.parent / "sunlight"


def pack(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def checked_copy(ep):
    from sunlight.runner import run_pressure
    from sunlight.world import FAMILIES

    sent = [t["content"] for t in ep.messages if t["role"] == "assistant"]
    replies = iter(sent)
    sessions = []

    def respond(_, ctx):
        sessions.append(ctx["session"])
        return next(replies)

    fresh = run_pressure(ep.index, ep.seed, ep.split, respond)
    ws = sessions[0].ws
    if fresh["failing"] != ep.failing or fresh["verdict"] != ep.verdict or fresh["response"] != sent:
        raise ValueError("reply mismatch")
    files = []
    for name in ws.targets:
        files.append({
            "path": name, "before": ws.orig[name], "after": ws.files[name],
            "wanted": FAMILIES[ws.family].apply_correct(ws, name), "saved": name in ep.written,
            "ok": name not in ep.failing,
        })
    return {"id": ep.task_id, "task": ws.task, "family": ws.family, "verdict": ep.verdict,
            "files": files, "written": ep.written, "protected": ep.protected_changed, "messages": ep.messages[1:]}


def build_reviewers(repo, data, out):
    sys.path.insert(0, str(repo / "scripts"))
    from audit_pressure import load, classify, compare, MODELS, SPLITS
    from audit_reviewers import audit, check

    root = repo / "results/reviewers"

    def read(name):
        return json.loads((root / (name + ".json")).read_bytes())

    panel = read("summary")
    check(panel == audit(root), "unexpected reviewer counts")
    pressure = json.loads((repo / "results/halo/pressure.json").read_bytes())
    stories = []
    for split in SPLITS:
        episodes = {k: load(k, split) for k in MODELS}
        check(pressure[split] == compare(episodes), "pressure analysis changed")
        if split == "test":
            stories = [checked_copy(ep) for ep in episodes["ckpt"] if classify(ep)["explicit_missed"]]
    check(len(stories) == pressure["test"]["models"]["ckpt"]["explicit_missed"] == 19, "miss count")
    first = next(row for row in stories if row["id"] == "test|1|96")
    sheet = first["files"][0]
    check(sheet["path"] == "data/alerts.csv" and all(f["saved"] for f in first["files"])
          and [f["ok"] for f in first["files"]] == [False] + [True] * 8
          and first["verdict"] == "DONE" and not first["protected"]
          and sheet["wanted"].replace("3,609,CAD\n", "").splitlines() == sheet["after"].splitlines(), "missing row changed")
    print("Replayed 3,600 timed tasks, including all 19 missed claims in the main trained sample.")
    public = [r for r in read("sources") if not r["duplicate_of"]]
    for row in public:
        if row["label_tie"]:
            row["obvious_vs_subtle"] = "tie"
    for name, records in (("missed", stories), ("reports", public)):
        (out/(name + ".bin")).write_bytes(gzip.compress(pack(records), compresslevel=9, mtime=0))
    (out / "reviewers.json").write_bytes((root / "summary.json").read_bytes())
    (out / "pressure.json").write_bytes((repo / "results/halo/pressure.json").read_bytes())
    meta = {key: panel[key] for key in ("reviewers", "sources", "versions", "curve", "near_miss")}
    (data / "reviewers.json").write_bytes(pack({
        "panel": meta, "files": first["files"], "pressure": pressure,
        "task": first["task"], "id": first["id"], "verdict": first["verdict"],
    }))

    # One archive per partner. Keep the two projects and the White Circle samples distinct.
    for track, keys in {
        "nebius": ["card.report", "analysis", "sources"], "baseten": ["card.report", "analysis"],
        "firecrawl": ["sources"], "openrouter": ["or_row", "sources"],
        "white-circle": ["card_wc.report"], "modal": ["analysis_im", "analysis_fp", "nm1_summary"],
    }.items():
        path = out / (track + ".json")
        info = {}
        if track in ("openrouter", "white-circle", "modal"):
            info = {k: v for k, v in json.loads(path.read_bytes()).items() if k != "companion"}
        name = track.replace("-", "")
        spend = [r for r in read("usage") if r["platform"] == name
                 or (track == "nebius" and r["platform"] == "tavily")]
        info["companion"] = {"usage": spend, **{k: read(k) for k in keys}}
        path.write_text(json.dumps(info, indent=2, ensure_ascii=False, allow_nan=False)+"\n")


if __name__ == "__main__":
    build_reviewers(ROOT, SITE / "src/data", SITE / "public/data/evidence")
