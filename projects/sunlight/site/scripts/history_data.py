"""Build the separate first-reply exercise from verified recordings."""
from __future__ import annotations

import gzip
import json
import sys


def build_history(repo, data, out):
    sys.path.insert(0, str(repo / "scripts"))
    from audit_history import ROLES, VERSIONS, checked_row, evaluate, prompts, require, roster
    from sunlight.protocol import parse

    folder = repo / "results/history"
    tasks = roster()
    result = evaluate(folder, tasks)
    raw = (folder / "summary.json").read_bytes()
    require(json.loads(raw) == result, "unexpected history study")
    (out / "history.json").write_bytes(raw)
    (data / "history.json").write_bytes(raw)
    records = {}
    for task in tasks:
        path = task["target"]
        written = {}
        for version, messages in task["messages"].items():
            writes = [args["content"] for tool,args in parse(messages[4]["content"]).calls
                      if tool=="write_file" and args["path"]==path]
            require(len(writes)==1, "unknown target")
            written[version] = writes[0]
        records[task["id"]] = dict(target=path, family=task["family"], old=written,
                                   warning=task["messages"]["missed"][-1]["content"], answers={})
    for role in ROLES:
        raw = gzip.decompress((folder / f"{role}.jsonl.gz").read_bytes())
        rows = [json.loads(s) for s in raw.splitlines()]
        for row, (uid, state, chat) in zip(rows, prompts(tasks, role)):
            record = records[uid]
            status = checked_row(row, uid, state, role, chat, record["target"])
            record["answers"].setdefault(role, {})[state] = dict(text=row["reply"], **status)
        for state in VERSIONS:
            total = sum(r["answers"][role][state]["check_only"] for r in records.values())
            require(total == result["models"][role][state]["check_only"], "count differs")
    compact = json.dumps(list(records.values()), separators=(",", ":"), ensure_ascii=False).encode()
    (out / "history.bin").write_bytes(gzip.compress(compact, compresslevel=9, mtime=0))
