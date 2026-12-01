#!/usr/bin/env python3
"""Dump NeMo intermediate activations + both heads' greedy outputs for a few utterances so the
Rust engine can be checked layer by layer (`typhoon-asr-edge verify`).  Runs in the NeMo venv.

  python dump_reference.py --nemo typhoon-asr-realtime.nemo \
      --manifest data/gs2_bench/manifest.jsonl --n 3 --out engine_ref/typhoon-asr-realtime

Per utterance <id>/ :  audio.f32  feats.f32  pre_encode.f32  pos_emb.f32  xscaled.f32  layer0.f32
                      encoder.f32  ctc_logprobs.f32  meta.json (shapes, TDT token ids + timestamps,
                      CTC token ids, texts, lengths)
Everything is raw little-endian f32, row-major, shapes in meta.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


def dump(arr, path):
    a = np.ascontiguousarray(arr.detach().cpu().float().numpy() if torch.is_tensor(arr) else arr, dtype=np.float32)
    a.tofile(path)
    return list(a.shape)


def as_list(x):
    if x is None:
        return None
    return [int(t) for t in (x.tolist() if torch.is_tensor(x) else x)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nemo", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--att-context", default=None, help="L,R: one of a multi-context streaming checkpoint's attention contexts instead of its default")
    args = ap.parse_args()
    import logging
    logging.getLogger("nemo_logger").setLevel(logging.ERROR)
    import nemo.collections.asr as nemo_asr
    torch.set_num_threads(4)
    model = nemo_asr.models.ASRModel.restore_from(args.nemo, map_location="cpu").eval()
    rows = [json.loads(l) for l in open(args.manifest, encoding="utf-8")][args.skip: args.skip + args.n]
    enc = model.encoder
    if args.att_context:
        enc.set_default_att_context_size([int(v) for v in args.att_context.split(",")])
    for r in rows:
        audio, sr = sf.read(r["audio_filepath"], dtype="float32")
        assert sr == 16000
        out = Path(args.out) / r["id"].replace("/", "_")
        out.mkdir(parents=True, exist_ok=True)
        meta = {"id": r["id"], "duration": r["duration"], "ref": r["text"], "n_samples": int(audio.shape[0])}
        meta["audio"] = dump(audio, out / "audio.f32")
        with torch.inference_mode():
            sig = torch.from_numpy(audio).unsqueeze(0)
            length = torch.tensor([audio.shape[0]])
            feats, flen = model.preprocessor(input_signal=sig, length=length)
            meta["feats"] = dump(feats[0], out / "feats.f32")           # [80, T]
            meta["feats_len"] = int(flen[0])
            x = feats.transpose(1, 2)                                     # [1, T, 80]
            x, xlen = enc.pre_encode(x=x, lengths=flen)
            meta["pre_encode"] = dump(x[0], out / "pre_encode.f32")     # [T3, d]
            meta["pre_encode_len"] = int(xlen[0])
            x, pos_emb = enc.pos_enc(x=x, cache_len=0)
            meta["pos_emb"] = dump(pos_emb[0], out / "pos_emb.f32")     # [2*T3-1, d]
            meta["xscaled"] = dump(x[0], out / "xscaled.f32")
            pad_mask, att_mask = enc._create_masks(att_context_size=enc.att_context_size, padding_length=xlen,
                                                   max_audio_length=x.size(1), offset=None, device=x.device)
            h = enc.layers[0](x=x, att_mask=att_mask, pos_emb=pos_emb, pad_mask=pad_mask)
            meta["layer0"] = dump(h[0], out / "layer0.f32")
            encoded, elen = enc(audio_signal=feats, length=flen)        # [1, d, T3]
            meta["encoder"] = dump(encoded[0].transpose(0, 1), out / "encoder.f32")  # [T3, d]
            meta["encoder_len"] = int(elen[0])
            # ---- TDT head (the model's default decoding: greedy_batch, label looping)
            hyps = model.decoding.rnnt_decoder_predictions_tensor(encoder_output=encoded, encoded_lengths=elen,
                                                                  return_hypotheses=True)
            if isinstance(hyps, tuple):
                hyps = hyps[0]
            h0 = hyps[0]
            meta["tokens"] = as_list(h0.y_sequence)
            meta["text"] = h0.text
            meta["timestamps"] = as_list(h0.timestamp) if h0.timestamp is not None else None
            # ---- CTC head
            if hasattr(model, "ctc_decoder"):
                logp = model.ctc_decoder(encoder_output=encoded)          # [1, T3, V+1] log-probs
                meta["ctc_logprobs"] = dump(logp[0], out / "ctc_logprobs.f32")
                ids = logp[0].argmax(-1).tolist()
                blank = logp.shape[-1] - 1
                toks, prev = [], None
                for k in ids:
                    if k != prev and k != blank:
                        toks.append(int(k))
                    prev = k
                meta["ctc_tokens"] = toks
                chyps = model.ctc_decoding.ctc_decoder_predictions_tensor(logp, decoder_lengths=elen, return_hypotheses=True)
                if isinstance(chyps, tuple):
                    chyps = chyps[0]
                meta["ctc_text"] = chyps[0].text
                meta["ctc_tokens_nemo"] = as_list(chyps[0].y_sequence)
        json.dump(meta, open(out / "meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(out, "|", meta["text"], "|", meta.get("ctc_text"))


if __name__ == "__main__":
    main()
