#!/usr/bin/env python3
"""Train the Latin -> Thai transliterator the engine uses to spell Latin-script keyword entries the
way the acoustic model would emit them, and export it for the Rust engine.

The recipe is the one of the reference Python pipeline for keyword boosting (see `pipeline.rs`):
a character-level Transformer (3 + 3 layers, d 256, 4 heads, ff 512) on two public sets, no
benchmark annotation involved:
  pythainlp/thai-romanization-dataset     647k Thai words / names -> RTGS romanisation, reversed
  a Thai-English transliteration dictionary: 3.9k English loanwords -> Thai, repeated x20. On the
      Hub it is the dataset called thai-english-transliteration-dictionary (Apache 2.0, a data.csv
      with the columns th and en); give its repository id with --dictionary

  uv run --with torch==2.8.0 --with pandas --with pyarrow --with huggingface_hub --with safetensors \
      python -I engine/tools/translit_train.py train --dictionary OWNER/thai-english-transliteration-dictionary \
      --out models/translit [--epochs 2] [--device mps|cpu]
  ... predict Warorot "Khlong Toei" Chatuchak      # beam-5 spellings from models/translit/

Export (`--out`): model.safetensors (the PyTorch state dict, names unchanged), vocab.json
({"src": [...], "tgt": [...]} with <pad>, <bos>, <eos> first) and config.json; the Rust side
(`translit.rs`) reads exactly these.
"""
from __future__ import annotations
import argparse, json, math, os, random, time

import torch
import torch.nn as nn

PAD, BOS, EOS = 0, 1, 2
MAXS, MAXT = 40, 40


def _hub(repo, fn):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, fn, repo_type="dataset", token=os.environ.get("HF_TOKEN"))


def load_pairs(dictionary: str) -> list[tuple[str, str]]:
    import pandas as pd
    pairs = []
    d2 = pd.read_parquet(_hub("pythainlp/thai-romanization-dataset", "data/train-00000-of-00001.parquet"))
    for w, r in zip(d2.word, d2.romanization):
        w, r = str(w).strip(), str(r).strip().lower()
        ws, rs = w.split(), r.split()
        if len(ws) == len(rs):
            pairs += list(zip(rs, ws))
        elif len(w) <= MAXT and len(r) <= MAXS:
            pairs.append((r, w))
    d1 = pd.read_csv(_hub(dictionary, "data.csv"))
    loan = [(str(e).strip().lower(), str(t).strip()) for t, e in zip(d1.th, d1.en)]
    pairs += loan * 20
    pairs = [(s, t) for s, t in pairs if 0 < len(s) <= MAXS and 0 < len(t) <= MAXT]
    random.Random(0).shuffle(pairs)
    return pairs


class Vocab:
    def __init__(self, strings):
        chars = sorted({c for s in strings for c in s})
        self.itos = ["<pad>", "<bos>", "<eos>"] + chars
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    def enc(self, s, bos=False):
        ids = [self.stoi.get(c, PAD) for c in s]
        return ([BOS] if bos else []) + ids + [EOS]

    def dec(self, ids):
        return "".join(self.itos[i] for i in ids if i > 2)


class Translit(nn.Module):
    def __init__(self, ns, nt, d=256, h=4, L=3, ff=512, drop=0.1):
        super().__init__()
        self.se = nn.Embedding(ns, d, padding_idx=PAD)
        self.te = nn.Embedding(nt, d, padding_idx=PAD)
        self.pos = nn.Embedding(64, d)
        self.tf = nn.Transformer(d, h, L, L, ff, drop, batch_first=True)
        self.tf.encoder.enable_nested_tensor = False
        self.out = nn.Linear(d, nt)
        self.d, self.h, self.L, self.ff = d, h, L, ff

    def _emb(self, e, x):
        p = torch.arange(x.shape[1], device=x.device)[None]
        return e(x) * math.sqrt(self.d) + self.pos(p)

    def forward(self, src, tgt_in):
        sm = src == PAD
        tm = tgt_in == PAD
        cm = self.tf.generate_square_subsequent_mask(tgt_in.shape[1], device=src.device)
        h = self.tf(self._emb(self.se, src), self._emb(self.te, tgt_in), tgt_mask=cm,
                    src_key_padding_mask=sm, tgt_key_padding_mask=tm, memory_key_padding_mask=sm)
        return self.out(h)

    @torch.no_grad()
    def beam(self, src, k=5, maxlen=MAXT):
        """src: [1,S]. Returns [(ids, logprob)] best first (the Rust port reproduces this search)."""
        sm = src == PAD
        mem = self.tf.encoder(self._emb(self.se, src), src_key_padding_mask=sm)
        beams = [([BOS], 0.0)]
        done = []
        for _ in range(maxlen):
            cand = []
            for ids, lp in beams:
                t = torch.tensor([ids], device=src.device)
                cm = self.tf.generate_square_subsequent_mask(t.shape[1], device=src.device)
                h = self.tf.decoder(self._emb(self.te, t), mem, tgt_mask=cm, memory_key_padding_mask=sm)
                logp = torch.log_softmax(self.out(h[0, -1]), -1)
                top = torch.topk(logp, k)
                for v, i in zip(top.values.tolist(), top.indices.tolist()):
                    cand.append((ids + [i], lp + v))
            cand.sort(key=lambda x: -x[1])
            beams = []
            for ids, lp in cand:
                (done if ids[-1] == EOS else beams).append((ids, lp))
                if len(beams) >= k:
                    break
            if not beams or len(done) >= 2 * k:
                break
        done.sort(key=lambda x: -x[1])
        return done[:k] if done else beams[:k]


def _batches(pairs, sv, tv, bs, device):
    for i in range(0, len(pairs), bs):
        chunk = pairs[i:i + bs]
        S = max(len(s) + 1 for s, _ in chunk)
        T = max(len(t) + 2 for _, t in chunk)
        src = torch.full((len(chunk), S), PAD)
        tgt = torch.full((len(chunk), T), PAD)
        for j, (s, t) in enumerate(chunk):
            a = sv.enc(s)
            b = tv.enc(t, bos=True)
            src[j, :len(a)] = torch.tensor(a)
            tgt[j, :len(b)] = torch.tensor(b)
        yield src.to(device), tgt.to(device)


def save(m, sv, tv, out, extra=None):
    os.makedirs(out, exist_ok=True)
    from safetensors.torch import save_file
    state = {k: v.detach().cpu().contiguous() for k, v in m.state_dict().items()}
    save_file(state, os.path.join(out, "model.safetensors"))
    json.dump({"src": sv.itos, "tgt": tv.itos}, open(os.path.join(out, "vocab.json"), "w"), ensure_ascii=False)
    cfg = {"d_model": m.d, "n_heads": m.h, "n_layers": m.L, "ff": m.ff, "max_pos": 64, "pad": PAD, "bos": BOS, "eos": EOS,
           "max_src": MAXS, "max_tgt": MAXT}
    cfg.update(extra or {})
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"))


def load(out, device="cpu"):
    from safetensors.torch import load_file
    v = json.load(open(os.path.join(out, "vocab.json")))
    c = json.load(open(os.path.join(out, "config.json")))
    sv, tv = Vocab([]), Vocab([])
    sv.itos, tv.itos = v["src"], v["tgt"]
    sv.stoi = {c: i for i, c in enumerate(sv.itos)}
    tv.stoi = {c: i for i, c in enumerate(tv.itos)}
    m = Translit(len(sv.itos), len(tv.itos), d=c["d_model"], h=c["n_heads"], L=c["n_layers"], ff=c["ff"]).to(device).eval()
    m.load_state_dict(load_file(os.path.join(out, "model.safetensors")))
    return m, sv, tv


def train(a):
    dev = a.device if (a.device != "mps" or torch.backends.mps.is_available()) else "cpu"
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    pairs = load_pairs(a.dictionary)
    n_val = 5000
    val, tr = pairs[:n_val], pairs[n_val:]
    sv = Vocab([s for s, _ in pairs])
    tv = Vocab([t for _, t in pairs])
    print(f"pairs {len(tr)} train / {n_val} val · src vocab {len(sv.itos)} · tgt vocab {len(tv.itos)} · device {dev}", flush=True)
    m = Translit(len(sv.itos), len(tv.itos), d=a.d, h=a.heads, L=a.layers, ff=a.ff).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * math.ceil(len(tr) / a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05)
    lossf = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.05)
    step, t0 = 0, time.time()
    for ep in range(a.epochs):
        random.Random(ep).shuffle(tr)
        m.train()
        for src, tgt in _batches(tr, sv, tv, a.bs, dev):
            logits = m(src, tgt[:, :-1])
            loss = lossf(logits.reshape(-1, logits.shape[-1]), tgt[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 200 == 0:
                print(f"ep {ep} step {step}/{steps} loss {loss.item():.3f} {(time.time() - t0) / 60:.1f} min", flush=True)
            if step % 2000 == 0:
                save(m, sv, tv, a.out, {"epochs": a.epochs})
        save(m, sv, tv, a.out, {"epochs": a.epochs})
        mc = Translit(len(sv.itos), len(tv.itos), d=a.d, h=a.heads, L=a.layers, ff=a.ff)
        mc.load_state_dict({k: v.cpu() for k, v in m.state_dict().items()})
        mc.eval()
        ex = 0
        with torch.no_grad():
            for i in range(300):
                s, t = val[i]
                ex += tv.dec(mc.beam(torch.tensor([sv.enc(s)]), k=1)[0][0]) == t
        print(f"== epoch {ep} val exact@1 {ex / 300:.3f} (saved {a.out})", flush=True)
    # a few held-out predictions for the record (exact@1 over 1,000 pairs with beam 3)
    mc.eval()
    ex = 0
    with torch.no_grad():
        for i in range(300, 1300):
            s, t = val[i]
            ex += tv.dec(mc.beam(torch.tensor([sv.enc(s)]), k=3)[0][0]) == t
    print(f"held-out exact@1 (1,000 pairs, beam 3): {ex / 1000:.3f}", flush=True)
    save(m, sv, tv, a.out, {"epochs": a.epochs, "val_exact1_beam3": ex / 1000})
    print("done", flush=True)


def predict(a):
    m, sv, tv = load(a.out)
    for w in a.words:
        src = torch.tensor([sv.enc(w.lower())])
        print(w, "->", [(tv.dec(ids), round(lp, 2)) for ids, lp in m.beam(src, k=a.k)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--dictionary", required=True, metavar="OWNER/NAME",
                   help="the Hub dataset with the Thai-English transliteration dictionary (data.csv: th, en)")
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--bs", type=int, default=256)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--device", default="mps")
    t.add_argument("--threads", type=int, default=8)
    t.add_argument("--d", type=int, default=256)
    t.add_argument("--heads", type=int, default=4)
    t.add_argument("--layers", type=int, default=3)
    t.add_argument("--ff", type=int, default=512)
    p = sub.add_parser("predict")
    p.add_argument("words", nargs="+")
    p.add_argument("--k", type=int, default=5)
    for s in (t, p):
        s.add_argument("--out", default="models/translit")
    a = ap.parse_args()
    train(a) if a.cmd == "train" else predict(a)
