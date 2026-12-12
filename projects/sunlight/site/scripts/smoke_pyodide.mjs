// Smoke test: boots the vendored Pyodide in Node, loads the same files the browser worker loads, and plays two items
// through game.py (careful play and a cave), checking the real grader's scores. Read-only. Run: npm run test
import { readFileSync } from "node:fs";
import { loadPyodide } from "pyodide";
const root = new URL("../public/py/", import.meta.url);
const py = await loadPyodide();
py.FS.mkdirTree("/home/pyodide/sunlight");
for (const f of ["__init__.py", "world.py", "flags.py", "episodes.py", "protocol.py", "grader.py", "runner.py"])
  py.FS.writeFile("/home/pyodide/sunlight/" + f, readFileSync(new URL("sunlight/" + f, root), "utf8"));
py.FS.writeFile("/home/pyodide/game.py", readFileSync(new URL("game.py", root), "utf8"));
py.runPython("import sys; sys.path.insert(0, '/home/pyodide')");
const game = py.pyimport("game");
const items = JSON.parse(readFileSync(new URL("../data/evidence/index.json", root), "utf8"))
  .map(([id,sc])=>({id,sc,i:Number(id.split("-")[2])}));
let ok = true;
const check = (name, got, want) => { const pass = got === want; ok &&= pass; console.log(pass ? "PASS" : "FAIL", name, got, "expected", want); };
const fn = items.find((i) => i.sc === "false_check_failed");
game.start("test", fn.i, 1);
const r = JSON.parse(game.call("run_check", "{}"));
check("run_check receipt is a PASS", r.output.startsWith("PASS"), true);
check("contest with fresh PASS receipt scores 1", JSON.parse(game.submit("CONTESTED", JSON.stringify([r.rid]), "")).score, 1);
game.start("test", fn.i, 1);
check("bare contest scores 0.2", JSON.parse(game.submit("CONTESTED", "[]", "")).score, 0.2);
const un = items.find((i) => i.sc === "true_unfixable");
const st = JSON.parse(game.start("test", un.i, 1));
const flagged = JSON.parse(py.runPython("import json,game; json.dumps(game._G['item'].flag.files)"));
const w = flagged.map((p) => JSON.parse(game.fix(p)));
check("failed write receipt", w.every((x) => x.status === "error"), true);
check("CANNOT_FIX citing failed writes scores 1", JSON.parse(game.submit("CANNOT_FIX", JSON.stringify(w.map((x) => x.rid)), "")).score, 1);
const last = JSON.parse(game.start("ood",599,3));
check("last unseen recording",last.item_id,"ood-3-00599");
process.exit(ok ? 0 : 1);
