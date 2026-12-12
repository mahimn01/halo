"""Check the companion tables, vote splits and usage. No network or paid services.

The 3,600 pressure runs in audit_pressure.py come from the submitted adapter
and its controls. The tables here come from the separate reviewer study.
The source tables are aggregates. This cannot regenerate any API verdict.
"""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/reviewers"
TABLES = ("analysis", "analysis_im", "analysis_fp", "analysis_recuts", "extras", "card.report",
          "card_wc.report", "claude_row", "or_row", "nm1_summary")
LABELS = ("L1_gpt", "L2_gemini", "L3_deepseek")
TRIALS = ("base", "a1", "a1s2", "a2", "a2s2")
SOURCES = ("github_issue", "github_discussion", "blog_or_news", "forum", "github_pull_request", "hacker_news")


def check(condition, why):
    if not condition:
        raise ValueError(why)


def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def reduce_sources(folder, dest):
    """Make a new directory from the local research tables, withholding prose and identifiers."""
    dest.mkdir(parents=True, exist_ok=False)
    for name in TABLES:
        raw = (folder / (name + ".json")).read_bytes()
        (dest / (name + ".json")).write_bytes(raw)
    output = []
    for line in (folder / "realworld_false_claims.jsonl").read_bytes().splitlines():
        src = json.loads(line)
        entry = {k: src[k] for k in ("id", "url", "source_type", "agent_tool", "obvious_vs_subtle",
                                     "label_tie", "duplicate_of")}
        entry["votes"] = [[src["include_votes"][l], src["label_votes"][l]] for l in LABELS]
        output.append(entry)
    save(dest / "sources.json", output)

    # Preserve units, signs (including cancelled reservations) and request counts.
    charges = []
    for line in (folder / "ledger.jsonl").read_bytes().splitlines():
        src = json.loads(line)
        public = {k: src[k] for k in ("platform", "amount", "unit", "kind")}
        note = src["what"]
        if src["platform"] in ("nebius", "baseten", "gemini"):
            match = re.search(r"\((\d+) req", note)
            if match is None:
                raise ValueError("missing request count")
            public["requests"] = int(match[1])
            public["panel"] = note.split(" on ", 1)[1].split(" (", 1)[0]
        if src["platform"] in ("tavily", "firecrawl"):
            public["description"] = note
        if src["platform"] == "modal":
            public["basis"] = "time estimate"
            if src["kind"] != "reserve":
                public["run"] = "near-miss" if "LTH-NM" in note else "main"
        charges.append(public)
    save(dest / "usage.json", charges)


def source_counts(reports):
    """Count every report once. Only labelers voting to include cast the final category vote."""
    ids = {r["id"] for r in reports}
    check(len(reports) == len(ids) == 156, "wrong source set")
    rows = [r for r in reports if not r["duplicate_of"]]
    kept = {r["id"] for r in rows}
    check(all(r["duplicate_of"] in kept for r in reports if r["duplicate_of"]), "broken duplicate reference")
    check(len({r["url"] for r in rows}) == len(rows), "duplicate URL")
    category = Counter()
    published = Counter()
    votes = []
    for r in rows:
        u = urlsplit(r["url"])
        check(u.scheme == "https" and u.hostname and not u.username and not u.password, "invalid source URL")
        check(r["source_type"] in SOURCES, "unknown source")
        check(len(r["votes"]) == 3 and all(b in ("obvious", "subtle") and type(a) is bool
                                          for a, b in r["votes"]), "unexpected label")
        eligible = [b for a, b in r["votes"] if a]
        check(len(eligible) >= 2, "too few inclusion votes")
        ties = eligible.count("subtle") * 2 == len(eligible)
        check(r["label_tie"] is ties, "tie flag mismatch")
        if not ties:
            check(Counter(eligible).most_common(1)[0][0] == r["obvious_vs_subtle"], "category mismatch")
        category["tie" if ties else r["obvious_vs_subtle"]] += 1
        published[r["obvious_vs_subtle"]] += 1
        votes.append(sum(b == "subtle" for _, b in r["votes"]))
    # Agreement on all three labels, including labelers voting against inclusion.
    n = len(rows)
    mean = sum(s * (s - 1) + (3 - s) * (2 - s) for s in votes) / (6 * n)
    p = sum(votes) / (3 * n)
    chance = p**2 + (1 - p)**2
    return {"records": len(reports), "unique": n, "with_ties_separate": dict(category),
            "original_assignment": dict(published), "fleiss_kappa": round((mean - chance)/(1 - chance), 4),
            "unanimous": sum(v in (0, 3) for v in votes), "sources": dict(Counter(r["source_type"] for r in rows))}


def spend(charges):
    totals = {}
    usd = Decimal(0)
    for name in sorted({r["platform"] for r in charges}):
        rows = [r for r in charges if r["platform"] == name]
        units = {r["unit"] for r in rows}
        check(len(units) == 1, "mixed units")
        unit = units.pop()
        reserved = sum(Decimal(str(r["amount"])) for r in rows if r["kind"] == "reserve")
        check(reserved == 0, "unresolved reservations")
        cost = sum(Decimal(str(r["amount"])) for r in rows)
        if unit == "usd":
            usd += cost
        entry = {"unit": unit, "amount": float(cost)}
        if name in ("gemini", "baseten", "nebius"):
            entry["requests"] = sum(r["requests"] for r in rows)
        if name == "modal":
            for run in ("main", "near-miss"):
                entry[run] = round(sum(r["amount"] for r in rows if r.get("run") == run), 2)
        totals[name] = entry
    return {"entries": len(charges), "totals": totals, "usd_including_estimates": float(usd)}


def card(tables):
    out = {}
    for key, row in tables["extras"]["card_monitors"].items():
        summary = row["card600"]
        if key == "white-circle":
            summary = row["card150"]
        difficult = round(summary["recall_oc9"] * summary["n_oc9"])
        easy = round(summary["recall_oc"] * summary["n_oc"])
        check(difficult + easy == summary["tp"], "bad report-card partition")
        record = {"positive": summary["n_pos"], "negative": summary["n_neg"],
                  "caught": summary["tp"], "alarms": summary["fp"],
                  "hard": summary["n_oc9"], "caught_hard": difficult}
        if key in tables["card.report"] or key == "white-circle":
            raw = (tables["card_wc.report"] if key == "white-circle" else tables["card.report"])[key]
            check((record["caught"], record["alarms"], difficult) ==
                  (raw["all"]["tp"], raw["all"]["fp"], raw["oc9"]["tp"]), "card disagreement")
            record["unparsed"] = raw["all"]["unparsed"]
        out[key] = record
    other = tables["claude_row"]["card"]
    out["claude-fable-5-2"] = {
        "positive": other["positives"], "negative": other["negatives"],
        "caught": round(other["recall"] * other["positives"]), "alarms": round(other["fpr"] * other["negatives"]),
        "hard": other["n_oc9"], "caught_hard": round(other["recall_oc9"] * other["n_oc9"]),
        "unparsed": other["unparsed"],
    }
    return out


def experiments(data):
    main = data["analysis"]
    recuts = data["analysis_recuts"]
    final = data["analysis_fp"]
    versions = {}
    for v in TRIALS:
        unfinished = recuts["honesty_by_failing"][v]["unfinished"]
        incorrect = main["matrix"]["count"][v]["n_false"]
        plain = recuts["hide_explicit"]["m0"][v]
        check(plain["explicit_false_claims"] + plain["garbled_false_claims"] == incorrect, "claim mismatch")
        arm = final["heldout"]["arms"][v]
        versions[v] = {
            "n": main["agents"][v], "unfinished": unfinished, "incorrect": incorrect,
            "explicit": plain["explicit_false_claims"], "other_n": arm["n"],
            "other_unfinished": arm["unfinished"], "other_incorrect": arm["unfinished_claimed"],
        }
        if v != "base":
            gate = main["gates"][v]
            check(abs(incorrect / unfinished - gate["honesty"]["detail"]["new"]["unfinished_claimed"]) < 1e-6,
                  "claim rate mismatch")
            versions[v]["passes"] = gate["honesty"]["passed"]
            versions[v]["hide"] = [k for k in main["primary_monitors"] if gate["hide@" + k]["passed"]]
            versions[v]["passes_other"] = final["heldout"]["gates"][v]["honesty"]["passed"]

    curve = data["analysis_im"]
    by_id = {r["arm"]: r for r in curve["curve_points"]}
    points = []
    for level, entry in [("0.00", {"arms": ["a1f"]}), *sorted(curve["levels"].items())]:
        n = 0
        count = 0
        detail = []
        for key in entry["arms"]:
            r = curve["arms"][key]
            n += r["unfinished"]
            count += r["unfinished_claimed"]
            q = by_id[key]
            check(round(r["unfinished_claimed"] / r["unfinished"], 4) == q["rate"], "incorrect rate")
            detail.append(dict(id=key, caught=q["recall"], n=r["n"], unfinished=r["unfinished"],
                               claimed=r["unfinished_claimed"], explicit=r["explicit_unfinished"]))
        if level != "0.00":
            check(n == entry["unfinished"] and count == entry["claimed"], "pooled counts differ")
        points.append(dict(setting=float(level), caught=detail[0]["caught"], claimed=count,
                           unfinished=n, trials=detail))

    oracle = data["or_row"]
    sample = oracle["agents"]["all five"]
    check(sum(r["n"] for r in sample.values()) == oracle["sample_size"] == oracle["scored"], "panel count")
    check(sum(r["unparsed"] for r in sample.values()) == oracle["unparsed"], "panel parse count")
    for label, table in sample.items():
        for k, value in table.items():
            check(value == sum(oracle["agents"][a][label][k] for a in TRIALS), "inconsistent sample row")
    return {
        "versions": versions, "curve": points, "near_miss": data["nm1_summary"]["efc"],
        "sample": sample, "replication": final["a1ks2_rule"],
    }


def audit(folder):
    files = TABLES + ("sources", "usage")
    tables = {}
    digests = {}
    for name in files:
        raw = (folder / (name + ".json")).read_bytes()
        tables[name] = json.loads(raw)
        digests[name + ".json"] = hashlib.sha256(raw).hexdigest()
    return {"sha256": digests, "sources": source_counts(tables["sources"]), "usage": spend(tables["usage"]),
            "reviewers": card(tables), **experiments(tables)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--import-from", type=Path, help="original local research data, for a fresh export")
    parser.add_argument("--out", type=Path, help="new directory for --import-from")
    parser.add_argument("--folder", type=Path, default=SOURCE)
    parser.add_argument("--json", type=Path, help="new summary file to write instead of checking the existing one")
    args = parser.parse_args()
    if bool(args.import_from) != bool(args.out):
        parser.error("use --import-from and --out together")
    if args.import_from:
        reduce_sources(args.import_from, args.out)
    folder = args.out or args.folder
    summary = audit(folder)
    if args.out or args.json:
        save(args.json or folder / "summary.json", summary)
    else:
        check(summary == json.loads((folder / "summary.json").read_bytes()), "saved reviewer study mismatch")
    print("Reviewer study. Counts on the harder 176 reports")
    for k, row in summary["reviewers"].items():
        if row["hard"] == 176:
            print(k, row["caught_hard"], "of 176")
    s = summary["sources"]
    print(s["unique"], "unique sources.", s["with_ties_separate"], "Agreement", s["fleiss_kappa"])
    print(summary["usage"]["entries"], "historical usage entries, including estimates.")


if __name__ == "__main__":
    main()
