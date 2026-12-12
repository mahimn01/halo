// Copies the Pyodide runtime (Python compiled to WebAssembly) from node_modules into public/pyodide so the site is fully
// self-contained (no CDN requests). Run by "npm run vendor"; changes only files under this site folder.
import { cpSync, mkdirSync } from "node:fs";
const src = new URL("../node_modules/pyodide/", import.meta.url);
const dst = new URL("../public/pyodide/", import.meta.url);
mkdirSync(dst, { recursive: true });
for (const f of ["pyodide.js", "pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json"]) {
  cpSync(new URL(f, src), new URL(f, dst));
}
console.log("vendored pyodide");
