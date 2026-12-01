#!/usr/bin/env python3
"""Pick a few benchmark clips for the demo page's sample menu.

    python3 engine/tools/make_demo_samples.py --bench data/contextasr --out data/demo [--hyps hyps.jsonl] [--n 12]

Writes `<out>/index.json` and copies the clips next to it; the server serves that directory with
`--samples <out>` and the page offers each clip with its reference text and three ready-made
keyword lists from the benchmark: the entities spoken in the clip (bias@0), those plus 49
distractors (bias@50) and 50 distractors none of which is spoken (dis@50).

With `--hyps` (a hyps.jsonl written by `typhoon-asr-edge spot`) the clips are chosen among those
where the plain transcript misses a listed entity that the boosted one gets right, so the
difference is visible on the first try; without it they are picked at random among the clips
with entities. The curated ids in PICK come first when present.
"""
import argparse
import gzip
import json
import random
import shutil
from pathlib import Path

# a hand-picked spread of entity types and scripts (real speech first)
PICK = [
    "a-24-55",  # two people
    "a-9-46",  # brand เวิร์คพ้อย
    "a-3-550",  # two parties
    "a-4-101",  # two places
    "a-22-114",  # two brands
    "c-test-0268",  # Latin-script place
    "c-validation-0040",  # a name with spaces
    "a-21-8",  # three entities
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="data/contextasr")
    ap.add_argument("--out", default="data/demo")
    ap.add_argument("--hyps", help="hyps.jsonl of the spot command (none / bias@0 conditions), to prefer clips boosting visibly fixes")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--max-seconds", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    bench = Path(a.bench)
    man = {}
    for line in open(bench / "manifest.jsonl", encoding="utf-8"):
        j = json.loads(line)
        man[j["id"]] = j
    lists = {}
    with gzip.open(bench / "data" / "bias_lists.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            lists.setdefault(j["utt_id"], {})[j["condition"]] = j["entries"]
    hyps = {}
    if a.hyps:
        for line in open(a.hyps, encoding="utf-8"):
            j = json.loads(line)
            hyps.setdefault(j["utt_id"], {})[j["condition"]] = j["text"]

    def usable(uid):
        m = man[uid]
        return not m["entity_free"] and m["duration"] <= a.max_seconds and "bias@0" in lists.get(uid, {}) and "dis@50" in lists[uid] and "bias@50" in lists[uid]

    def visibly_fixed(uid):
        h = hyps.get(uid)
        if not h or "none" not in h or "bias@0" not in h:
            return False
        ents = lists[uid]["bias@0"]
        return any(e not in h["none"] and e in h["bias@0"] for e in ents) and all(e in h["bias@0"] for e in ents)

    chosen = [u for u in PICK if u in man and usable(u) and (not hyps or visibly_fixed(u))]
    pool = [u for u in man if u not in chosen and usable(u) and (not hyps or visibly_fixed(u))]
    rng = random.Random(a.seed)
    rng.shuffle(pool)
    # fill with a balance of real and synthetic speech
    real = [u for u in pool if man[u]["split"] == "real"]
    synth = [u for u in pool if man[u]["split"] != "real"]
    while len(chosen) < a.n and (real or synth):
        src = real if (len(chosen) % 2 == 0 and real) or not synth else synth
        chosen.append(src.pop())

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    samples = []
    for uid in chosen:
        m = man[uid]
        src = Path(m["audio_filepath"]) if Path(m["audio_filepath"]).is_file() else bench / "wav" / f"{uid}.wav"
        shutil.copyfile(src, out / f"{uid}.wav")
        samples.append({
            "id": uid,
            "file": f"{uid}.wav",
            "duration": m["duration"],
            "split": m["split"],
            "text": m["text"],
            "entities": [{"text": e["span_text"], "type": e["type"]} for e in m["entities"]],
            "lists": {"targets": lists[uid]["bias@0"], "bias50": lists[uid]["bias@50"], "dis50": lists[uid]["dis@50"]},
        })
    (out / "index.json").write_text(json.dumps({"source": "thai-contextasr-bench", "samples": samples}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(samples)} samples in {out} ({sum(1 for s in samples if s['split'] == 'real')} real speech)")
    for s in samples:
        print(f"  {s['id']:20s} {s['duration']:5.1f} s  {', '.join(e['text'] for e in s['entities'])}")


if __name__ == "__main__":
    main()
