"""ocrbench run    --data samples --engines paddle,nuqta,gemini --out results
ocrbench report --out results [--fallback gemini-2.5-pro]"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

from .dataset import load_samples
from .metrics import score


def cmd_run(args) -> None:
    from .engines import make_engine
    from .loaders import load_pages

    samples = load_samples(Path(args.data))
    if not samples:
        raise SystemExit(f"No samples with ground truth found in {args.data}")
    out = Path(args.out)
    for spec in args.engines.split(","):
        engine = make_engine(spec.strip())
        edir = out / engine.name
        edir.mkdir(parents=True, exist_ok=True)
        print(f"== {engine.name}: {len(samples)} samples")
        for s in samples:
            rec_path = edir / f"{s.id}.json"
            if rec_path.exists() and not args.force:
                continue  # resume: already done
            t0 = time.time()
            pages = [engine.recognize(p) for p in load_pages(s.path, dpi=args.dpi)]
            text = "\n\n".join(r.text for r in pages)
            confs = [r.confidence for r in pages if r.confidence is not None]
            rec = {
                "id": s.id, "file": s.path.name, "lang": s.lang, "doc_type": s.doc_type,
                "engine": engine.name, "pages": len(pages), "seconds": round(time.time() - t0, 2),
                "confidence": min(confs) if confs else None,  # worst page drives fallback
                **score(s.truth, text),
            }
            (edir / f"{s.id}.txt").write_text(text, encoding="utf-8")
            rec_path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"  {s.id}: cer={rec['cer']:.3f} cer_rag={rec['cer_rag']:.3f} conf={rec['confidence']} "
                  f"({rec['seconds']}s)")
        del engine
    cmd_report(args)


def _load(out: Path, data: Path | None = None) -> dict[str, dict[str, dict]]:
    """With data, re-score the saved OCR text against the current ground truth and metrics."""
    truth = {s.id: s for s in load_samples(data)} if data else {}
    res: dict[str, dict[str, dict]] = defaultdict(dict)
    for f in out.glob("*/*.json"):
        r = json.loads(f.read_text(encoding="utf-8"))
        s = truth.get(r["id"])
        if s:
            r.update(lang=s.lang, doc_type=s.doc_type, gt_source=s.gt_source,
                     **score(s.truth, f.with_suffix(".txt").read_text(encoding="utf-8")))
        res[r["engine"]][r["id"]] = r
    return res


def _mean(xs):
    xs = list(xs)
    return statistics.fmean(xs) if xs else float("nan")


def cmd_report(args) -> None:
    out = Path(args.out)
    res = _load(out, Path(args.data) if getattr(args, "data", None) else None)
    if not res:
        raise SystemExit(f"No results in {out}")
    lines = ["# OCR engine comparison", "",
             "CER/WER are means over files (lower is better). *_rag ignores diacritics, tatweel and "
             "alef/ya/ta-marbuta variants, which is what matters for RAG search.", "",
             "| Engine | Files | CER | CER (RAG) | WER (RAG) | Sec/page |", "|---|---|---|---|---|---|"]
    def table(res, title):
        out = [title, "", "| Engine | Files | CER | CER (RAG) | WER (RAG) | Sec/page |", "|---|---|---|---|---|---|"]
        for eng, recs in sorted(res.items(), key=lambda kv: _mean(r["cer_rag"] for r in kv[1].values())):
            rs = list(recs.values())
            spp = sum(r["seconds"] for r in rs) / max(1, sum(r["pages"] for r in rs))
            out.append(f"| {eng} | {len(rs)} | {_mean(r['cer'] for r in rs):.3f} | "
                       f"{_mean(r['cer_rag'] for r in rs):.3f} | {_mean(r['wer_rag'] for r in rs):.3f} | {spp:.1f} |")
        return out

    lines = lines[:4] + table(res, "## All files each engine has done")[2:]
    common = set.intersection(*(set(recs) for recs in res.values()))
    if any(len(recs) != len(common) for recs in res.values()):
        lines += [""] + table({e: {i: r for i, r in recs.items() if i in common} for e, recs in res.items()},
                              f"## Only the {len(common)} files every engine has done (fair comparison)")

    groups = sorted({(r["lang"], r["doc_type"]) for recs in res.values() for r in recs.values()})
    if len(groups) > 1:
        lines += ["", "## CER (RAG) by language and document type", "",
                  "| Engine | " + " | ".join(f"{l}/{d}" for l, d in groups) + " |",
                  "|---|" + "---|" * len(groups)]
        for eng, recs in sorted(res.items()):
            cells = [_mean(r["cer_rag"] for r in recs.values() if (r["lang"], r["doc_type"]) == g) for g in groups]
            lines.append(f"| {eng} | " + " | ".join(f"{c:.3f}" for c in cells) + " |")

    srcs = sorted({r.get("gt_source", "?") for recs in res.values() for r in recs.values()})
    if len(srcs) > 1:
        lines += ["", "## CER (RAG) by how the ground truth was made", "",
                  "| Engine | " + " | ".join(srcs) + " |", "|---|" + "---|" * len(srcs)]
        for eng, recs in sorted(res.items()):
            cells = [_mean(r["cer_rag"] for r in recs.values() if r.get("gt_source", "?") == g) for g in srcs]
            lines.append(f"| {eng} | " + " | ".join(f"{c:.3f}" for c in cells) + " |")

    fb = args.fallback
    if fb and fb in res:
        lines += ["", f"## Fallback simulation (local engine, then {fb} below the threshold)", ""]
        for eng, recs in sorted(res.items()):
            if eng == fb or all(r["confidence"] is None for r in recs.values()):
                continue
            common = [i for i in recs if i in res[fb] and recs[i]["confidence"] is not None]
            if not common:
                continue
            lines += [f"**{eng}**", "", "| Threshold | Sent to LLM | CER (RAG) |", "|---|---|---|"]
            for t in [0.0, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99, 1.01]:
                sent = [i for i in common if recs[i]["confidence"] < t]
                c = _mean((res[fb][i] if i in sent else recs[i])["cer_rag"] for i in common)
                lines.append(f"| {t:.2f} | {len(sent)}/{len(common)} | {c:.3f} |")
            lines.append("")

    worst = sorted((r for recs in res.values() for r in recs.values()), key=lambda r: -r["cer_rag"])[:10]
    lines += ["", "## Worst files", "", "| Engine | File | CER (RAG) | Confidence |", "|---|---|---|---|"]
    lines += [f"| {r['engine']} | {r['file']} | {r['cer_rag']:.3f} | {r['confidence']} |" for r in worst]

    with (out / "results.csv").open("w", newline="", encoding="utf-8") as f:
        rows = [r for recs in res.values() for r in recs.values()]
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="ocrbench")
    sub = ap.add_subparsers(required=True)
    r = sub.add_parser("run", help="run engines on the test set, then write the report")
    r.add_argument("--data", default="samples")
    r.add_argument("--engines", default="paddle,nuqta,gemini")
    r.add_argument("--out", default="results")
    r.add_argument("--dpi", type=int, default=300)
    r.add_argument("--force", action="store_true", help="re-run files that already have results")
    r.add_argument("--fallback", default="gemini-3.8-flash")
    r.set_defaults(func=cmd_run)
    p = sub.add_parser("report", help="rebuild report.md from saved results")
    p.add_argument("--out", default="results")
    p.add_argument("--data", help="re-score saved outputs against this test set (after metric or truth changes)")
    p.add_argument("--fallback", default="gemini-3.8-flash")
    p.set_defaults(func=cmd_report)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
