#!/usr/bin/env python3
"""Fit the keyword verifier on the candidate rows the engine dumps, and export it as the
plain JSON `verify.rs` reads.

  uv run --with scikit-learn --with numpy python -I engine/tools/kws_verifier_fit.py \
      --rows ctx_feats.jsonl more_feats.jsonl --out models/<hybrid-model>/kws_verifier.json \
      [--conds bias@50,dis@50] [--split dev|all] [--theta 0.4 --theta-latin 0.3] [--seed 0] [--folds-out DIR]

Rows: `spot --pipeline verified --dump-features` output — one line per gated candidate with `x`
(the feature vector of `verify::Evidence::features_ext`: the 38 base features, then the 20 of
`verify::EXTENDED`), `gold` (the entry is in the utterance's bias@0 list), `dev` (even-index
utterance), `condition`, `lat`. `--featset base` fits on the 38 base features only, `extended`
on all 58; the engine reads either (`n_features` in the JSON). Training keeps the dev halves of the
rows of `--conds` whose splice changed the text (as the reference Python pipeline does), fits a
scikit-learn HistGradientBoostingClassifier, reports out-of-fold dev metrics (5 folds by
utterance) and the test-half metrics, and writes the trees as arrays. The export is checked
against scikit-learn on every training row.

The rows say how the spotter was run for them (`spotter`: the most frames a path may wait on one character and
the skip budget, `null` = no limit; rows of an older dump say nothing and mean 6 frames and a quarter of the
characters). The fit copies that into the verifier file, and the engine then runs the spotter the same way
whenever it loads the file: a verifier is only good for candidates made the way its training rows were.

`--folds-out DIR` also writes the five fold models (`fold<k>.json`, each fitted without the
utterances whose `crc32(utt_id) % 5` is `k`): decoding every training utterance with the model that
never saw it gives thresholds chosen on out-of-fold output instead of on the fit itself.
"""
from __future__ import annotations
import argparse, json, os, zlib
import numpy as np


def load_rows(paths, conds):
    rows = []
    for p in paths:
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if conds and r["condition"] not in conds:
                continue
            if not r.get("x") or not r.get("evidence"):
                continue  # below the loose gates (no features) or no spot at all
            if not r["evidence"].get("changed", True):
                continue
            rows.append(r)
    return rows


LEGACY_SPOTTER = {"max_gap": 6, "skip_div": 4}  # verify.rs SpotterCfg::LEGACY: what a row without `spotter` was dumped with


def spotter_of(rows):
    """The spotter settings the rows were dumped with; all rows of a fit have to agree."""
    seen = {json.dumps(r.get("spotter") or LEGACY_SPOTTER, sort_keys=True) for r in rows}
    if len(seen) != 1:
        raise SystemExit(f"the rows were dumped with different spotter settings ({sorted(seen)}): fit on rows of one setting")
    return json.loads(seen.pop())


EARLY = "off"  # --early-stopping


def fit_gbdt(X, y, seed=0, lr=0.05, iters=300, leaves=15, min_leaf=40, l2=1.0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=iters, learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=min_leaf,
                                          l2_regularization=l2, random_state=seed, early_stopping={"auto": "auto", "on": True, "off": False}[EARLY]).fit(X, y)


def export(m):
    trees = []
    for stage in m._predictors:
        for t in stage:
            n = t.nodes
            trees.append({"feat": n["feature_idx"].astype(int).tolist(), "thr": n["num_threshold"].astype(float).tolist(),
                          "left": n["left"].astype(int).tolist(), "right": n["right"].astype(int).tolist(),
                          "leaf": n["is_leaf"].astype(bool).tolist(), "value": n["value"].astype(float).tolist(),
                          "miss_left": n["missing_go_to_left"].astype(bool).tolist()})
    return {"baseline": float(np.ravel(m._baseline_prediction)[0]), "trees": trees}


def raw_json(d, X):
    out = np.full(len(X), d["baseline"])
    for t in d["trees"]:
        feat, thr, left, right, leaf, val, miss = t["feat"], t["thr"], t["left"], t["right"], t["leaf"], t["value"], t["miss_left"]
        for i, x in enumerate(X):
            n = 0
            while not leaf[n]:
                v = x[feat[n]]
                n = (left[n] if miss[n] else right[n]) if np.isnan(v) else (left[n] if v <= thr[n] else right[n])
            out[i] += val[n]
    return out


def metrics(rows, p, theta, theta_latin):
    """Accept rate of gold and of decoys at the thresholds (per script), plus AUC."""
    out = {}
    for name, sel in (("thai", [not r["lat"] for r in rows]), ("latin", [r["lat"] for r in rows]), ("all", [True] * len(rows))):
        idx = [i for i, s in enumerate(sel) if s]
        if not idx:
            continue
        g = np.array([rows[i]["gold"] for i in idx])
        pp = np.array([p[i] for i in idx])
        th = np.array([theta_latin if rows[i]["lat"] else theta for i in idx])
        acc = pp >= th
        try:
            from sklearn.metrics import roc_auc_score
            auc = float(roc_auc_score(g, pp)) if 0 < g.sum() < len(g) else float("nan")
        except Exception:
            auc = float("nan")
        out[name] = {"n": len(idx), "gold": int(g.sum()), "gold_accepted": float(acc[g].mean()) if g.sum() else float("nan"),
                     "decoy_accepted": float(acc[~g].mean()) if (~g).sum() else float("nan"), "auc": auc}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conds", default="bias@50,dis@50")
    ap.add_argument("--split", default="dev", choices=["dev", "all"])
    ap.add_argument("--theta", type=float, default=0.4)
    ap.add_argument("--theta-latin", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label", default="helps", choices=["gold", "helps"], help="helps = the splice lowers the error against the reference (default); gold = the entry is in the bias@0 list")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--leaves", type=int, default=15)
    ap.add_argument("--min-leaf", type=int, default=40)
    ap.add_argument("--mask-tdt", action="store_true", help="first stage: zero the transducer-window features (verify.rs TDT_FEATURES) so the model can run before the window is computed")
    ap.add_argument("--keep-gold", type=float, default=None, help="with --mask-tdt: set theta to the largest probability that keeps this fraction of the dev gold rows (out of fold), i.e. a reject-only threshold")
    ap.add_argument("--featset", default="auto", choices=["auto", "base", "extended"], help="base = the 38 base features, extended = base + the 20 of verify.rs EXTENDED (58); auto = whatever the rows carry")
    ap.add_argument("--early-stopping", default="off", choices=["off", "on", "auto"], help="off = all --iters trees (default; as the reference pipeline fits); on = scikit-learn's early stopping on a tenth of the training rows; "
                    "auto = scikit-learn's own default, which turns it on above 10,000 rows - so the fold models of a fit can end up without it and the model on all rows with it")
    ap.add_argument("--folds-out", default=None, help="directory for the five fold models (fold<k>.json), for choosing thresholds on out-of-fold decodes")
    a = ap.parse_args()
    global EARLY
    EARLY = a.early_stopping
    conds = set(a.conds.split(",")) if a.conds else None
    rows = load_rows(a.rows, conds)
    N_BASE, N_EXT = 38, 58  # verify.rs N_FEATURES, N_FEATURES_EXT
    widths = sorted({len(r["x"]) for r in rows})
    if a.featset == "base":
        for r in rows:
            r["x"] = r["x"][:N_BASE]
    elif a.featset == "extended" and widths != [N_EXT]:
        raise SystemExit(f"--featset extended needs rows with {N_EXT} features (dumped by an engine with the extended block); these have {widths}")
    elif len(widths) != 1:
        raise SystemExit(f"rows of different widths {widths}: pass --featset base to use the first {N_BASE} features of every row")
    spotter = spotter_of(rows)
    train = [r for r in rows if r["dev"]] if a.split == "dev" else rows
    test = [r for r in rows if not r["dev"]]
    TDT_FEATURES = [4, 6, 11, 18, 20, 25, 36, 37]  # verify.rs TDT_FEATURES
    if a.mask_tdt:
        for r in rows:
            for i in TDT_FEATURES:
                r["x"][i] = 0.0
    X = np.array([r["x"] for r in train], dtype=float)
    for r in rows:
        r["gold"] = bool(r.get(a.label) if r.get(a.label) is not None else r["gold"])
    y = np.array([r["gold"] for r in train])
    print(f"rows {len(rows)} ({sum(r['gold'] for r in rows)} gold) from {a.rows}; train {len(train)} ({int(y.sum())} gold), {X.shape[1]} features; test half {len(test)}")
    print(f"spotter of the rows: max_gap {spotter['max_gap']}, skip_div {spotter['skip_div']} (None = no limit)")
    # out-of-fold dev probabilities (5 folds by utterance)
    folds = 5
    fid = np.array([zlib.crc32(r["utt_id"].encode()) % folds for r in train])
    oof = np.zeros(len(train))
    kind = ("gbdt-ext" if X.shape[1] == N_EXT else "gbdt") + ("-stage1" if a.mask_tdt else "")
    fit_info = {"rows": [os.path.basename(p) for p in a.rows], "conds": sorted(conds) if conds else "all", "split": a.split,
                "iters": a.iters, "lr": a.lr, "leaves": a.leaves, "min_leaf": a.min_leaf, "seed": a.seed, "mask_tdt": a.mask_tdt, "keep_gold": a.keep_gold, "label": a.label, "early_stopping": a.early_stopping}
    if a.folds_out:
        os.makedirs(a.folds_out, exist_ok=True)
    for k in range(folds):
        m = fit_gbdt(X[fid != k], y[fid != k], a.seed, a.lr, a.iters, a.leaves, a.min_leaf)
        oof[fid == k] = m.predict_proba(X[fid == k])[:, 1]
        if a.folds_out:
            d = {"kind": kind, "n_features": int(X.shape[1]), "theta": a.theta, "theta_latin": a.theta_latin, "spotter": spotter, **export(m),
                 "fit": {**fit_info, "n": int((fid != k).sum()), "n_gold": int(y[fid != k].sum()), "held_out_fold": k, "folds": folds}}
            json.dump(d, open(os.path.join(a.folds_out, f"fold{k}.json"), "w"))
    print("dev out-of-fold:", json.dumps(metrics(train, oof, a.theta, a.theta_latin)))
    if a.keep_gold is not None:
        gp = np.sort(oof[y])
        th = float(gp[int((1 - a.keep_gold) * len(gp))])
        a.theta = a.theta_latin = th
        kept = float((oof[y] >= th).mean())
        cut = float((oof[~y] < th).mean())
        print(f"reject-only threshold {th:.4f}: keeps {100 * kept:.2f}% of dev gold (out of fold), rejects {100 * cut:.1f}% of dev decoys before the transducer window")
    m = fit_gbdt(X, y, a.seed, a.lr, a.iters, a.leaves, a.min_leaf)
    if test:
        pt = m.predict_proba(np.array([r["x"] for r in test], dtype=float))[:, 1]
        print("test half:", json.dumps(metrics(test, pt, a.theta, a.theta_latin)))
    d = {"kind": kind, "n_features": int(X.shape[1]), "theta": a.theta, "theta_latin": a.theta_latin, "spotter": spotter, **export(m),
         "fit": {**fit_info, "n": len(train), "n_gold": int(y.sum())}}
    p_sk = m.predict_proba(X)[:, 1]
    p_js = 1 / (1 + np.exp(-raw_json(d, X)))
    err = float(np.abs(p_sk - p_js).max())
    assert err < 1e-6, f"exported trees disagree with scikit-learn (max |dp| {err})"
    json.dump(d, open(a.out, "w"))
    print(f"-> {a.out} ({len(d['trees'])} trees; export checked, max |dp| {err:.1e})")


if __name__ == "__main__":
    main()
