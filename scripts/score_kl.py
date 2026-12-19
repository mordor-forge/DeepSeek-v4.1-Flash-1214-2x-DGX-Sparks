#!/usr/bin/env python3
"""Exact FP64 KL(P_gold || P_cand) verifier for DeepSeek-V4.1-Flash-1214 logit dumps."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

VOCAB = 129280


def score_dump(gold_path: Path, cand_path: Path, payload_path: Path) -> dict:
    payload = json.loads(payload_path.read_text())
    items = payload["items"]
    n = len(items)
    gold = np.fromfile(gold_path, dtype=np.float32).reshape(n, VOCAB)
    cand = np.fromfile(cand_path, dtype=np.float32).reshape(n, VOCAB)

    kls: list[float] = []
    top1_hits = 0
    per_path: dict[str, list[float]] = {}
    per_domain: dict[str, list[float]] = {}
    worst: list[dict] = []

    for i, it in enumerate(items):
        g = gold[i].astype(np.float64)
        c = cand[i].astype(np.float64)
        g -= g.max()
        c -= c.max()
        lg = g - np.log(np.exp(g).sum())
        lc = c - np.log(np.exp(c).sum())
        pg = np.exp(lg)
        kl = float(np.sum(pg * (lg - lc)))
        hit = int(np.argmax(g) == np.argmax(c))
        top1_hits += hit
        kls.append(kl)
        path = it.get("path", "all")
        dom = it.get("domain", "unknown")
        per_path.setdefault(path, []).append(kl)
        per_domain.setdefault(dom, []).append(kl)
        worst.append({"idx": i, "id": it["id"], "domain": dom, "path": path, "kl": kl, "top1_match": bool(hit)})

    arr = np.array(kls, dtype=np.float64)
    worst.sort(key=lambda r: r["kl"], reverse=True)
    return {
        "n_items": n,
        "top1_match": top1_hits,
        "top1_pct": round(100.0 * top1_hits / n, 2),
        "mean_kl": float(arr.mean()),
        "median_kl": float(np.median(arr)),
        "p90_kl": float(np.percentile(arr, 90)),
        "max_kl": float(arr.max()),
        "by_path": {
            k: {"n": len(v), "mean_kl": float(np.mean(v)), "median_kl": float(np.median(v)), "max_kl": float(np.max(v))}
            for k, v in sorted(per_path.items())
        },
        "by_domain": {
            k: {"n": len(v), "mean_kl": float(np.mean(v)), "median_kl": float(np.median(v)), "max_kl": float(np.max(v))}
            for k, v in sorted(per_domain.items())
        },
        "worst_5": worst[:5],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gold", type=Path, required=True, help="Gold float32 [N, 129280] logits file")
    ap.add_argument("--cand", type=Path, required=True, help="Candidate float32 [N, 129280] logits file")
    ap.add_argument("--payload", type=Path, required=True, help="Prompt payload JSON")
    ap.add_argument("--out", type=Path, required=True, help="Output summary JSON")
    args = ap.parse_args()

    res = score_dump(args.gold, args.cand, args.payload)
    args.out.write_text(json.dumps(res, indent=2) + "\n")
    print(
        f"top-1: {res['top1_match']}/{res['n_items']} ({res['top1_pct']:.1f}%) | "
        f"mean KL={res['mean_kl']:.6f} | med={res['median_kl']:.6f} | p90={res['p90_kl']:.6f} | max={res['max_kl']:.6f}"
    )


if __name__ == "__main__":
    main()
