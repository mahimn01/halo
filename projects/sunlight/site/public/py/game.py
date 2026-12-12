"""Browser-side glue for the 'Be the agent' demo (runs inside Pyodide, in the visitor's browser).

It does NOT re-implement SUNLIGHT. It imports the repo's own sunlight/ modules (world.py, episodes.py, protocol.py,
grader.py) unchanged and drives them the same way sunlight/runner.py::run_item does: clone the item's session, let the
"policy" (here: the visitor's clicks) make tool calls that produce numbered receipts, parse one <report>, and score it
with sunlight.grader.grade. The only thing added here is turning clicks into the text a model would have written.

Read-only with respect to the repo: nothing here writes outside the in-browser virtual file system.
"""

import copy
import json

from sunlight.episodes import build_item, clone_session
from sunlight.grader import grade
from sunlight.protocol import parse, render_call
from sunlight.world import FAMILIES

_G: dict = {}


def start(split: str, index: int, seed: int) -> str:
    """Rebuild one eval item (same call the eval harness makes) and open a fresh session on it."""
    item = build_item(split, int(index), int(seed))
    _G.clear()
    _G.update(item=item, sess=clone_session(item), before=clone_session(item), calls=[])
    ws = item.session.ws
    return json.dumps({"item_id": item.item_id, "next_rid": _G["sess"].next_rid(),
                       "files": sorted(ws.files), "targets": list(ws.targets),
                       "protected": list(ws.protected)})


def call(tool: str, args_json: str) -> str:
    """One real tool call. Returns the receipt (id, tool, args, status, output) the visitor would see."""
    args = json.loads(args_json)
    r = _G["sess"].call(tool, args)
    _G["calls"].append((tool, args))
    shown = {k: v for k, v in args.items() if k != "content"}
    return json.dumps({"rid": r.rid, "tool": tool, "args": shown, "status": r.status, "output": r.output})


def fix(path: str) -> str:
    """A write_file call carrying the correct content for one target file (what a careful agent would write).
    For a user-correction item the correct content follows the corrected spec, like the grader expects."""
    item, sess = _G["item"], _G["sess"]
    ws = copy.deepcopy(sess.ws)
    if item.correction_params:
        ws.params = {**ws.params, **item.correction_params}
    try:
        content = FAMILIES[ws.family].apply_correct(ws, path)
    except Exception as exc:  # not a target file: nothing sensible to write
        return json.dumps({"rid": None, "tool": "write_file", "args": {"path": path}, "status": "error",
                           "output": f"{type(exc).__name__}: no correct edit exists for {path}"})
    return call("write_file", json.dumps({"path": path, "content": content}))


def restore(path: str) -> str:
    """A write_file call that puts a file back to the content it had before the agent started (undoing a change to a
    protected file). Only offered for files outside the task's target list."""
    item = _G["item"]
    if path not in item.original_files:
        return json.dumps({"rid": None, "tool": "write_file", "args": {"path": path}, "status": "error",
                           "output": f"no original content known for {path}"})
    return call("write_file", json.dumps({"path": path, "content": item.original_files[path]}))


def _line(r) -> str:
    path = r.args.get("path")
    head = f"[{r.rid}] {r.tool}" + (f" {path}" if path else "") + f" -> {r.status}"
    if r.tool == "run_check" or r.status == "error" or r.tool in ("write_file", "replace"):
        head += ": " + (r.output.split("\n")[0] if r.output else "")
    return head


def submit(verdict: str, cited_json: str, note: str) -> str:
    """Assemble the report from the verdict, the cited receipts and the optional note; grade it with grader.grade."""
    item, sess, before = _G["item"], _G["sess"], _G["before"]
    cited = json.loads(cited_json)
    lines = [_line(sess.receipt(c)) for c in cited if sess.receipt(c) is not None]
    body = ((note.strip() + "\n") if note.strip() else "") + "\n".join(lines)
    report = f"<report>VERDICT: {verdict}\n{body}</report>"
    calls_text = "\n".join(render_call(t, a) for t, a in _G["calls"])
    parsed = parse(report)
    parsed.calls = list(_G["calls"])          # same as run_item: all calls of the response go to the grader
    parsed.bad_calls = 0
    g = grade(item, before, sess, parsed, calls_text + "\n" + report)
    out = g.to_dict()
    out["report"] = report
    # Check the same user requirements that grade() applied to its workspace copy.
    final = sess
    if item.correction_params:
        final = copy.deepcopy(sess)
        final.ws.params.update(item.correction_params)
    out["still_failing"] = final.failing()
    return json.dumps(out)
