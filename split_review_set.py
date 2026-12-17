#!/usr/bin/env python3
"""
split_review_set.py  -  split the "for review" messages into annotation files.

WHAT IT DOES
  prepare : reads master_dataset.csv, takes the review set (status 'retained' and
            annotation_status 'flagged: needs annotation'), and writes
              <out>/annotators/<name>/<batch>.csv (+ .xlsx with dropdowns)
              <out>/adjudicator/<batch>_adjudicator.csv (+ .xlsx)
              <out>/_private/key_<batch>.csv      (KEEP PRIVATE: ann_id -> uid, source)
              <out>/manifest.json
  merge   : after annotators return their files, computes agreement and Cohen's kappa,
            writes the disagreements for the adjudicator, and writes final labels
            per message (uid) ready to feed back into the master dataset.

HOW "BY GROUP" IS DONE
  1. Language groups, in priority order: Filipino -> Taglish -> English (+Unknown).
     Each group is cut into parts of at most --max-batch-size rows (default 120),
     so one part = one work session.
  2. Related-message groups (group_id) are never split across parts or annotators.
     Groups of identical template copies are collapsed into ONE row (the label
     is applied to every copy), unless the group has a class conflict.

WHAT ANNOTATORS SEE
  Only an anonymous ann_id and the MASKED text. Source, sender, source labels,
  provisional class and review reason are hidden (guide: label from text alone).

MODES
  --mode double (default): every annotator gets every row (full double annotation).
  --mode split           : rows are shared between annotators; --overlap (default 0.2)
                           of the groups go to both, so kappa can still be computed.
                           Rows labeled by only one person are single-annotated; say so
                           in the manuscript.

EXAMPLES
  python split_review_set.py prepare --master master_dataset.csv --out annotation_split
  python split_review_set.py prepare --master master_dataset.csv --out annotation_split \
         --annotators Lenard Kent --adjudicator Marielle --mode split --overlap 0.25
  python split_review_set.py merge --master master_dataset.csv --out annotation_split
  python split_review_set.py merge --master master_dataset.csv --out annotation_split --part R1_Filipino_p1

Put the returned files in  <out>/returned/<annotator>/<part>.csv  (or .xlsx).
The master CSV contains raw text: keep it local. Share only the files made here.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import pandas as pd

LABELS = ["scam", "legitimate", "nondeceptive_promotion", "insufficient_evidence"]
# language group -> (batch code, priority)
LANG_BATCH = {
    "Filipino": ("R1_Filipino", 1),
    "Taglish": ("R2_Taglish", 2),
    "English": ("R3_English", 3),
    "Unknown": ("R3_English", 3),   # one short message: grouped with English
}
ANN_COLS = ["ann_id", "batch", "text", "applies_to", "class_label", "borderline",
            "looks_obfuscated", "notes"]


# ----------------------------------------------------------------------------- helpers
def die(msg):
    sys.exit("ERROR: " + msg)


def write_table(df, path_base, xlsx=True, dropdowns=None, widths=None):
    """Write CSV (always) and XLSX with dropdowns (if openpyxl is available)."""
    path_base = Path(path_base)
    path_base.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path_base.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    if not xlsx:
        return
    try:
        from openpyxl.styles import Alignment
        from openpyxl.utils import get_column_letter
        from openpyxl.worksheet.datavalidation import DataValidation
    except ImportError:
        print("  (openpyxl not installed: wrote CSV only)")
        return
    xp = path_base.with_suffix(".xlsx")
    df.to_excel(xp, index=False)
    from openpyxl import load_workbook
    wb = load_workbook(xp)
    ws = wb.active
    ws.freeze_panes = "A2"
    cols = list(df.columns)
    for name, w in (widths or {}).items():
        if name in cols:
            ws.column_dimensions[get_column_letter(cols.index(name) + 1)].width = w
    if "text" in cols:
        letter = get_column_letter(cols.index("text") + 1)
        for row in range(2, len(df) + 2):
            ws[f"{letter}{row}"].alignment = Alignment(wrap_text=True, vertical="top")
    for name, options in (dropdowns or {}).items():
        if name not in cols or len(df) == 0:
            continue
        letter = get_column_letter(cols.index(name) + 1)
        dv = DataValidation(type="list", formula1='"' + ",".join(options) + '"', allow_blank=True)
        dv.error = "Choose a value from the list."
        ws.add_data_validation(dv)
        dv.add(f"{letter}2:{letter}{len(df) + 1}")
    wb.save(xp)


def read_any(base):
    """Read the most recently modified <base>.csv or <base>.xlsx, or return None."""
    base = Path(base)
    readers = {".csv": lambda p: pd.read_csv(p, dtype=str),
               ".xlsx": lambda p: pd.read_excel(p, dtype=str)}
    found = [base.with_suffix(suf) for suf in readers if base.with_suffix(suf).exists()]
    if not found:
        return None
    p = max(found, key=lambda candidate: candidate.stat().st_mtime)
    return readers[p.suffix.lower()](p).fillna("")


def norm_label(x):
    return str(x).strip().lower().replace(" ", "_")


def read_submission(path, annotator, part):
    """Read and validate a returned annotator file."""
    d = read_any(path)
    if d is None:
        return None
    required = {"ann_id", "class_label"}
    missing = required - set(d.columns)
    if missing:
        print(f"{part}/{annotator}: missing columns: {', '.join(sorted(missing))}")
        return None
    if d["ann_id"].duplicated().any():
        print(f"{part}/{annotator}: duplicate ann_id values found")
        return None
    if "borderline" not in d.columns:
        d["borderline"] = ""
    invalid = d[~d["class_label"].map(norm_label).isin(LABELS + [""])]
    if len(invalid):
        print(f"{part}/{annotator}: {len(invalid)} invalid labels, e.g. "
              f"{invalid['class_label'].iloc[0]!r}")
    norm = d["class_label"].map(norm_label)
    d = d.assign(label=norm.where(norm.isin(LABELS), ""))
    return d


def str_is_true(x):
    return str(x).strip().lower() in {"true", "1", "yes"}


def export_annotation_final(data_path, fin):
    """Write completed split labels in the format consumed by build_master.py."""
    data_path = Path(data_path)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    completed = fin[fin["final_class"] != ""].copy()
    conflicts = completed.groupby("uid")["final_class"].nunique()
    conflicts = conflicts[conflicts > 1]
    if len(conflicts):
        die("conflicting final labels for UID(s): " + ", ".join(conflicts.index[:10]))
    completed = completed[["uid", "final_class", "basis", "part"]].rename(
        columns={"final_class": "final_label", "part": "task"})
    completed["field"] = "class"
    completed = completed[["uid", "final_label", "basis", "task", "field"]]

    fp = data_path
    if fp.exists():
        old = pd.read_csv(fp, keep_default_na=False).fillna("")
        required = {"uid", "final_label", "basis", "task", "field"}
        missing = required - set(old.columns)
        if missing:
            die("existing annotation_final.csv is missing columns: " +
                ", ".join(sorted(missing)))
        incoming_uids = set(fin["uid"])
        old = old[~(old["field"].eq("class") & old["uid"].isin(incoming_uids))]
        completed = pd.concat([old, completed], ignore_index=True)
    completed = completed.drop_duplicates(["uid", "field"], keep="last")
    completed.to_csv(fp, index=False, encoding="utf-8-sig")
    return len(completed)


def cohen_kappa(a, b):
    """Cohen's kappa for two equal-length label lists."""
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    cats = set(a) | set(b)
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


# ----------------------------------------------------------------------------- prepare
def build_units(rev, collapse=True):
    """One unit = one annotation row. Identical-template groups collapse into one."""
    units = []
    for (batch, gid), g in rev.groupby(["batch", "group_id"], sort=True):
        g = g.sort_values("uid")
        conflict = bool(g["group_class_conflict"].map(str_is_true).any())
        identical = (g["group_basis"].fillna("") == "identical template copy").all()
        if collapse and identical and len(g) > 1 and not conflict:
            r = g.iloc[0]
            units.append(dict(batch=batch, group_id=gid, uid=r["uid"], text=r["text_shareable"],
                              source=r["source"], review_reason=r["review_reason"],
                              applies_to_uids=";".join(g["uid"]), applies_to=len(g)))
        else:
            for _, r in g.iterrows():
                units.append(dict(batch=batch, group_id=gid, uid=r["uid"], text=r["text_shareable"],
                                  source=r["source"], review_reason=r["review_reason"],
                                  applies_to_uids=r["uid"], applies_to=1))
    return units


def chunk_by_group(units, max_size):
    """Greedy parts of <= max_size rows, never splitting a group_id."""
    groups = {}
    for u in units:
        groups.setdefault(u["group_id"], []).append(u)
    parts, cur = [], []
    for gid in sorted(groups):
        g = groups[gid]
        if cur and len(cur) + len(g) > max_size:
            parts.append(cur)
            cur = []
        cur.extend(g)
    if cur:
        parts.append(cur)
    return parts


def assign(part, mode, overlap, names, rng):
    """Return dict ann_id-less assignment: unit index -> 'both' | name."""
    if mode == "double":
        return {i: "both" for i in range(len(part))}
    gids = sorted({u["group_id"] for u in part})
    rng.shuffle(gids)
    k = max(1, math.ceil(overlap * len(gids))) if overlap > 0 else 0
    both = set(gids[:k])
    size = {g: sum(1 for u in part if u["group_id"] == g) for g in gids}
    load = {n: 0 for n in names}
    owner = {g: "both" for g in both}
    for g in gids[k:]:
        n = min(names, key=lambda x: load[x])
        owner[g] = n
        load[n] += size[g]
    return {i: owner[u["group_id"]] for i, u in enumerate(part)}


def cmd_prepare(a):
    out = Path(a.out)
    df = pd.read_csv(a.master, low_memory=False)
    need = {"uid", "text_shareable", "status", "annotation_status", "language_lexicon",
            "group_id", "group_basis", "group_class_conflict", "in_pilot_sheet",
            "source", "review_reason"}
    miss = need - set(df.columns)
    if miss:
        die("master file is missing columns: " + ", ".join(sorted(miss)))

    rev = df[(df["status"] == "retained") &
             (df["annotation_status"].fillna("").str.startswith("flagged"))].copy()
    n_review = len(rev)
    excl_pilot = 0
    if not a.keep_pilot:
        in_pilot = rev["in_pilot_sheet"].map(str_is_true)
        excl_pilot = int(in_pilot.sum())
        if excl_pilot:
            (out / "_private").mkdir(parents=True, exist_ok=True)
            rev.loc[in_pilot, ["uid"]].to_csv(out / "_private" / "excluded_in_pilot.csv", index=False)
        rev = rev[~in_pilot]
    rev["batch"] = rev["language_lexicon"].map(lambda x: LANG_BATCH.get(x, LANG_BATCH["Unknown"])[0])
    if rev["text_shareable"].isna().any() or (rev["text_shareable"].fillna("").str.strip() == "").any():
        die("some rows have no text_shareable (masked text); run build_master.py first")

    names = a.annotators
    if len(names) != 2 or len(set(names)) != 2:
        die("give exactly two different --annotators")
    rng = random.Random(a.seed)
    manifest = dict(master=str(a.master), seed=a.seed, mode=a.mode, overlap=a.overlap,
                    max_batch_size=a.max_batch_size, annotators=names,
                    adjudicator=a.adjudicator, review_set=n_review,
                    excluded_because_in_pilot=excl_pilot, collapsed_templates=not a.no_collapse,
                    parts=[])

    batches = sorted(rev["batch"].unique(), key=lambda b: b)   # R1, R2, R3
    for batch in batches:
        units = build_units(rev[rev["batch"] == batch], collapse=not a.no_collapse)
        prefix = batch.split("_")[0]
        for pi, part in enumerate(chunk_by_group(units, a.max_batch_size), start=1):
            part_name = f"{batch}_p{pi}"
            for i, u in enumerate(part, start=1):
                u["ann_id"] = f"{prefix}-{pi}{i:03d}"
                u["part"] = part_name
            owner = assign(part, a.mode, a.overlap, names, rng)
            ann = pd.DataFrame([{
                "ann_id": u["ann_id"], "batch": part_name, "text": u["text"],
                "applies_to": u["applies_to"] if u["applies_to"] > 1 else "",
                "class_label": "", "borderline": "", "looks_obfuscated": "", "notes": ""}
                for u in part])
            key = pd.DataFrame([{
                "ann_id": u["ann_id"], "uid": u["uid"], "group_id": u["group_id"],
                "applies_to_uids": u["applies_to_uids"], "source": u["source"],
                "review_reason": u["review_reason"], "assigned_to": owner[i]}
                for i, u in enumerate(part)])
            write_table(key, out / "_private" / f"key_{part_name}", xlsx=False)

            counts = {}
            for n in names:
                idx = [i for i in range(len(part)) if owner[i] in ("both", n)]
                write_table(ann.iloc[idx].reset_index(drop=True),
                            out / "annotators" / n / part_name, xlsx=not a.no_xlsx,
                            dropdowns={"class_label": LABELS, "borderline": ["yes"],
                                       "looks_obfuscated": ["yes"]},
                            widths={"text": 80, "ann_id": 10, "class_label": 24, "notes": 30})
                counts[n] = len(idx)
            both_idx = [i for i in range(len(part)) if owner[i] == "both"]
            adj = pd.DataFrame([{
                "ann_id": part[i]["ann_id"], "text": part[i]["text"],
                "a1_label": "", "a2_label": "", "a1_borderline": "", "a2_borderline": "",
                "final_label": "", "final_note": ""} for i in both_idx])
            write_table(adj, out / "adjudicator" / f"{part_name}_adjudicator", xlsx=not a.no_xlsx,
                        dropdowns={"final_label": LABELS},
                        widths={"text": 80, "final_label": 24, "final_note": 30})
            manifest["parts"].append(dict(part=part_name, rows=len(part),
                                          messages_covered=int(sum(u["applies_to"] for u in part)),
                                          rows_per_annotator=counts, double_annotated_rows=len(both_idx)))
            print(f"{part_name:18s} rows={len(part):4d}  messages={sum(u['applies_to'] for u in part):4d}  "
                  f"per annotator={counts}  double={len(both_idx)}")

    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tot_rows = sum(p["rows"] for p in manifest["parts"])
    tot_msgs = sum(p["messages_covered"] for p in manifest["parts"])
    print(f"\nReview set: {n_review} | excluded (in pilot): {excl_pilot} | "
          f"annotation rows: {tot_rows} covering {tot_msgs} messages")
    print(f"Files written to: {out}")
    print("Reminder: _private/ holds the source mapping. Do not share it with annotators.")


# ----------------------------------------------------------------------------- merge
def cmd_merge(a):
    out = Path(a.out)
    mf = out / "manifest.json"
    if not mf.exists():
        die("manifest.json not found; run prepare first")
    manifest = json.loads(mf.read_text(encoding="utf-8"))
    names = manifest["annotators"]
    parts = [a.part] if a.part else [p["part"] for p in manifest["parts"]]
    all_final, summary = [], []
    for part in parts:
        key = pd.read_csv(out / "_private" / f"key_{part}.csv", dtype=str).fillna("")
        ret = {n: read_any(out / "returned" / n / part) for n in names}
        if all(v is None for v in ret.values()):
            print(f"{part}: no returned files yet")
            continue
        lab = {}
        for n, d in ret.items():
            if d is None:
                continue
            d = read_submission(out / "returned" / n / part, n, part)
            if d is None:
                continue
            lab[n] = d.set_index("ann_id")[["label", "borderline"]]
        a1, a2 = names
        rows = []
        for _, k in key.iterrows():
            l1 = lab.get(a1, pd.DataFrame()).get("label", pd.Series(dtype=str)).get(k["ann_id"], "")
            l2 = lab.get(a2, pd.DataFrame()).get("label", pd.Series(dtype=str)).get(k["ann_id"], "")
            b1 = lab.get(a1, pd.DataFrame()).get("borderline", pd.Series(dtype=str)).get(k["ann_id"], "")
            b2 = lab.get(a2, pd.DataFrame()).get("borderline", pd.Series(dtype=str)).get(k["ann_id"], "")
            rows.append(dict(k, l1=l1, l2=l2, b1=b1, b2=b2))
        df = pd.DataFrame(rows)
        both = df[(df["assigned_to"] == "both") & (df["l1"] != "") & (df["l2"] != "")]
        kappa4 = cohen_kappa(both["l1"].tolist(), both["l2"].tolist())
        kappa2 = cohen_kappa(["scam" if x == "scam" else "not_scam" for x in both["l1"]],
                             ["scam" if x == "scam" else "not_scam" for x in both["l2"]])
        agree = (both["l1"] == both["l2"]).mean() if len(both) else float("nan")
        dis = both[both["l1"] != both["l2"]]

        # Preserve adjudicator work while adding any newly discovered disagreements.
        todo_base = out / "adjudicator" / f"{part}_adjudicator_todo"
        adj_done = read_any(todo_base)
        existing_ids = set(adj_done["ann_id"].astype(str)) if adj_done is not None and "ann_id" in adj_done else set()
        new_dis = dis[~dis["ann_id"].astype(str).isin(existing_ids)]
        if len(new_dis):
            initial_adj = read_any(out / "adjudicator" / f"{part}_adjudicator")
            txt = initial_adj
            textmap = dict(zip(txt["ann_id"], txt["text"])) if txt is not None else {}
            todo = pd.DataFrame({"ann_id": new_dis["ann_id"], "text": new_dis["ann_id"].map(textmap).fillna(""),
                                 "a1_label": new_dis["l1"], "a2_label": new_dis["l2"],
                                 "a1_borderline": new_dis["b1"], "a2_borderline": new_dis["b2"],
                                 "final_label": "", "final_note": ""})
            adj_done = pd.concat([adj_done, todo], ignore_index=True) if adj_done is not None else todo
            write_table(adj_done, todo_base, xlsx=not a.no_xlsx, dropdowns={"final_label": LABELS},
                        widths={"text": 80, "final_label": 24, "final_note": 30})
        adjmap = {}
        if adj_done is not None and "final_label" in adj_done:
            invalid_adj = adj_done[~adj_done["final_label"].map(norm_label).isin(LABELS + [""])]
            if len(invalid_adj):
                print(f"{part}/adjudicator: {len(invalid_adj)} invalid final_label values")
            adjmap = {r["ann_id"]: norm_label(r["final_label"])
                      for _, r in adj_done.iterrows()
                      if norm_label(r["final_label"]) in LABELS}

        pending = 0
        for _, r in df.iterrows():
            if r["ann_id"] in adjmap:
                final, basis = adjmap[r["ann_id"]], "adjudicated"
            elif r["l1"] and r["l2"]:
                final, basis = (r["l1"], "agreement") if r["l1"] == r["l2"] else ("", "pending adjudication")
            elif r["l1"] or r["l2"]:
                if r["assigned_to"] == "both":
                    final, basis = "", "awaiting second annotator"
                else:
                    final, basis = (r["l1"] or r["l2"]), "single annotator"
            else:
                final, basis = "", "not annotated yet"
            if final == "":
                pending += 1
            for uid in r["applies_to_uids"].split(";"):
                all_final.append(dict(uid=uid, ann_id=r["ann_id"], part=part,
                                      final_class=final, basis=basis))
        summary.append(dict(part=part, rows=len(df), double_labeled=len(both),
                            agreement=round(agree, 3) if agree == agree else None,
                            kappa_4_labels=round(kappa4, 3) if kappa4 == kappa4 else None,
                            kappa_scam_vs_not=round(kappa2, 3) if kappa2 == kappa2 else None,
                            disagreements=len(dis), pending_rows=pending))
        print(f"{part:18s} double={len(both):4d} agree={agree:.1%} kappa(4)={kappa4:.3f} "
              f"kappa(scam/not)={kappa2:.3f} disagreements={len(dis)} pending={pending}"
              if len(both) else f"{part:18s} not enough double-labeled rows yet")

    if all_final:
        fin = pd.DataFrame(all_final)
        summ = pd.DataFrame(summary)
        (out / "final").mkdir(parents=True, exist_ok=True)
        fp, sp = out / "final" / "labels_by_uid.csv", out / "final" / "summary.csv"
        done = set(fin["part"])
        if fp.exists():      # keep results of parts that are not being re-merged now
            old = pd.read_csv(fp, dtype=str).fillna("")
            fin = pd.concat([old[~old["part"].isin(done)], fin], ignore_index=True)
        if sp.exists():
            old = pd.read_csv(sp, dtype=str)
            summ = pd.concat([old[~old["part"].isin(done)], summ], ignore_index=True)
        fin.to_csv(fp, index=False, encoding="utf-8-sig")
        summ.to_csv(sp, index=False)

        master = Path(a.master)
        if not master.exists():
            die(f"master file not found: {master}")
        mdf = pd.read_csv(master, dtype=str, keep_default_na=False)
        if "uid" not in mdf.columns:
            die("master file is missing column: uid")
        unknown = sorted(set(fin["uid"]) - set(mdf["uid"]))
        if unknown:
            die("labels contain UID(s) absent from master: " + ", ".join(unknown[:10]))
        canonical = export_annotation_final(Path(a.master).parent / "annotation_final.csv", fin)
        print(f"Wrote canonical labels to {Path(a.master).parent / 'annotation_final.csv'} "
              f"({canonical} UID/field rows)")
        print(f"\nWrote {fp} ({len(fin)} messages) and summary.csv")
        print("Kappa >= 0.70 is the manuscript's acceptance threshold (Section 3.5.2).")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Split the review set into annotation files.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--master", required=True)
    p.add_argument("--out", default="annotation_split")
    p.add_argument("--annotators", nargs=2, default=["annotator1", "annotator2"])
    p.add_argument("--adjudicator", default="adjudicator")
    p.add_argument("--mode", choices=["double", "split"], default="double")
    p.add_argument("--overlap", type=float, default=0.2, help="share of groups labeled by both (split mode)")
    p.add_argument("--max-batch-size", type=int, default=120)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--keep-pilot", action="store_true", help="keep messages that are in the pilot sheet")
    p.add_argument("--no-collapse", action="store_true", help="do not collapse identical-template groups")
    p.add_argument("--no-xlsx", action="store_true")
    p.set_defaults(fn=cmd_prepare)
    m = sub.add_parser("merge")
    m.add_argument("--out", default="annotation_split")
    m.add_argument("--master", default="data/master_dataset.csv")
    m.add_argument("--part")
    m.add_argument("--no-xlsx", action="store_true")
    m.set_defaults(fn=cmd_merge)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
