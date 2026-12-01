#!/usr/bin/env python3
"""Score an engine bench JSON (utts with ref/hyp) with the same CER code as the NeMo baseline,
and optionally compare hypothesis-by-hypothesis with a NeMo result file.

  python score.py engine_gs2_bench.json [--nemo nemo_cer_gs2_bench.json]
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "baseline"))
from asr_metrics import both_cers, norm_raw  # noqa: E402



def jload(path):
    """json.load for plain or gzip-compressed files."""
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.load(open(path, encoding="utf-8"))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result")
    ap.add_argument("--nemo", help="NeMo result JSON with utts[].hyp for the same ids")
    args = ap.parse_args()
    d = jload(args.result)
    utts = d["utts"]
    refs = [u["ref"] for u in utts]
    hyps = [u["hyp"] for u in utts]
    c = both_cers(refs, hyps)
    print(json.dumps({"file": args.result, "n": len(utts), "cer_raw": c["cer_raw"], "cer_norm": c["cer_norm"],
                      "cer_macro": c["cer_macro"], "cer_macro_sp": c["cer_macro_sp"]}, ensure_ascii=False))
    if args.nemo:
        n = jload(args.nemo)
        nh = {u["id"]: u["hyp"] for u in n["utts"]}
        same = diff = missing = 0
        examples = []
        for u in utts:
            if u["id"] not in nh:
                missing += 1
                continue
            if norm_raw(nh[u["id"]]) == norm_raw(u["hyp"]):
                same += 1
            else:
                diff += 1
                if len(examples) < 5:
                    examples.append((u["id"], nh[u["id"]], u["hyp"]))
        sub = [u for u in utts if u["id"] in nh]
        cn = both_cers([u["ref"] for u in sub], [nh[u["id"]] for u in sub])
        print(json.dumps({"vs_nemo": {"same": same, "diff": diff, "missing": missing,
                                      "exact_match_rate": same / max(same + diff, 1),
                                      "nemo_cer_norm_same_subset": cn["cer_norm"],
                                      "nemo_cer_macro_same_subset": cn["cer_macro"]}}, ensure_ascii=False))
        for i, a, b in examples:
            print(f"  {i}\n    nemo: {a}\n    rust: {b}")


if __name__ == "__main__":
    main()
