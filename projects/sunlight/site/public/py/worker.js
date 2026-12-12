/* Module Web Worker: boots Pyodide (Python in WebAssembly), copies the repo's sunlight/ modules into its in-memory file
   system, and answers calls to public/py/game.py. Everything runs in the visitor's browser; nothing is sent anywhere. */
import { loadPyodide } from "../pyodide/pyodide.mjs";

const FILES = ["__init__.py", "world.py", "flags.py", "episodes.py", "protocol.py", "grader.py", "runner.py"];
let game = null;

const ready = (async () => {
  const py = await loadPyodide({ indexURL: new URL("../pyodide/", self.location.href).href });
  py.FS.mkdirTree("/home/pyodide/sunlight");
  for (const f of FILES) {
    const txt = await (await fetch("sunlight/" + f)).text();
    py.FS.writeFile("/home/pyodide/sunlight/" + f, txt);
  }
  py.FS.writeFile("/home/pyodide/game.py", await (await fetch("game.py")).text());
  py.runPython("import sys; sys.path.insert(0, '/home/pyodide')");
  game = py.pyimport("game");
  postMessage({ type: "ready" });
})().catch((e) => postMessage({ type: "fatal", error: String(e) }));

onmessage = async (ev) => {
  const { id, fn, args } = ev.data;
  await ready;
  try {
    postMessage({ id, ok: true, result: game[fn](...args) });
  } catch (e) {
    postMessage({ id, ok: false, error: String(e) });
  }
};
