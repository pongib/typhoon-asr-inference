#!/usr/bin/env python3
"""Export a NeMo .nemo (FastConformer with an RNN-T head, or a hybrid TDT-transducer + CTC; BPE)
into what the Rust engine loads:

  <out>/model.safetensors   every tensor of model_weights.ckpt as f32 (BN stats included; the
                            engine folds BatchNorm into the depthwise conv at load time)
  <out>/config.json         the hyper-parameters the engine needs (incl. TDT durations and the
                            CTC head)
  <out>/vocab.json          id -> SentencePiece piece (2048 entries; blank id = 2048)

  <out>/tokenizer.json      the pieces with their SentencePiece scores and the tokenizer's own
                            normaliser (SentencePiece's default `nmt_nfkc`, or `identity` for a
                            tokenizer trained without one, which keeps SARA AM as one code point)
                            and, when the tokenizer stores one, its surface for `<unk>`: the
                            engine's text -> ids encoder for keyword boosting

Only needs torch + numpy + safetensors + sentencepiece + pyyaml (no NeMo, no protobuf).
  python export_weights.py typhoon-asr-realtime.nemo models/typhoon-asr-realtime

A cache-aware streaming checkpoint (att_context_style chunked_limited, causal convolutions and
subsampling) is exported the same way; its `encoder` section carries `att_context_style`,
`conv_context_size` and `causal_downsampling`. `--global-stats stats.pt` (a torch file with
`mean[80]`, `std[80]` of the unnormalised log-mel) adds `preprocessor.global_stats`, the
streamable alternative to the checkpoint's per-utterance `per_feature` normalisation.
Without the option, the statistics of a `config.json` that is already in the output directory are
kept, so exporting again into a model directory that came with them changes nothing.

A checkpoint trained with several attention contexts (one set of weights that serves, say, 0.96 s
and 0.48 s of look-ahead and full context) lists them all in `encoder.att_context_sizes`;
`att_context_size` is the one the exported model uses: the checkpoint's default (its first), or
`--att-context L,R` (encoder frames, -1 = unlimited). The engine can also switch at load time
(`TYPHOON_ATT_CONTEXT=L,R`, `--att-context` of the binaries).
"""
import json
import os
import sys
import tarfile
import tempfile
from pathlib import Path

import torch
import yaml
from safetensors.torch import save_file


def _pb_fields(buf):
    """(field number, wire type, value) of one protobuf message: enough to read the two specs of a
    SentencePiece model without the protobuf package."""
    def varint(i):
        v = shift = 0
        while True:
            b = buf[i]
            i += 1
            v |= (b & 0x7F) << shift
            shift += 7
            if b < 0x80:
                return v, i
    i = 0
    while i < len(buf):
        key, i = varint(i)
        field, wire = key >> 3, key & 7
        if wire == 0:
            v, i = varint(i)
        elif wire == 2:
            n, i = varint(i)
            v = buf[i:i + n]
            i += n
        elif wire == 5:
            v = buf[i:i + 4]
            i += 4
        elif wire == 1:
            v = buf[i:i + 8]
            i += 8
        else:
            raise ValueError(f"protobuf wire type {wire}")
        yield field, wire, v


def spm_specs(sp):
    """(model type, normaliser name, add_dummy_prefix, unk surface) of a SentencePiece model:
    ModelProto.trainer_spec (field 2).model_type (3) / unk_surface (44, None when the model keeps the
    default " ⁇ ") and ModelProto.normalizer_spec (field 3).name (1) / add_dummy_prefix (3)."""
    model_type, name, dummy, unk_surface = 1, "", True, None
    for f, w, v in _pb_fields(sp.serialized_model_proto()):
        if f == 2 and w == 2:
            for g, gw, x in _pb_fields(v):
                if g == 3 and gw == 0:
                    model_type = x
                elif g == 44 and gw == 2:
                    unk_surface = bytes(x).decode()
        elif f == 3 and w == 2:
            for g, gw, x in _pb_fields(v):
                if g == 1 and gw == 2:
                    name = bytes(x).decode()
                elif g == 3 and gw == 0:
                    dummy = bool(x)
    return {1: "unigram", 2: "bpe", 3: "word", 4: "char"}.get(model_type, str(model_type)), name or "nmt_nfkc", dummy, unk_surface


def main(nemo_path, out_dir, global_stats=None, att_context=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td, tarfile.open(nemo_path) as tf:
        tf.extractall(td, filter="data")
        td = Path(td)
        cfg = yaml.safe_load(open(td / "model_config.yaml"))
        sd = torch.load(td / "model_weights.ckpt", map_location="cpu", weights_only=True)
        spm_name = cfg["tokenizer"]["model_path"].split("nemo:")[-1]
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=str(td / spm_name))
        pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
        scores = [sp.get_score(i) for i in range(sp.get_piece_size())]   # BPE merge priorities (the engine's encoder)

    tensors = {}
    for k, v in sd.items():
        if v.dtype == torch.int64:  # num_batches_tracked
            continue
        tensors[k] = v.detach().contiguous().to(torch.float32)
    save_file(tensors, str(out / "model.safetensors"), metadata={"source": Path(nemo_path).name})
    # safetensors writes the file readable by its owner only; the server may run as another user
    # (a container that is not root), and the weights are no secret: readable like the JSON files
    os.chmod(out / "model.safetensors", 0o644)

    enc, pre, dec, joint = cfg["encoder"], cfg["preprocessor"], cfg["decoder"], cfg["joint"]
    # [left, right] in encoder frames (-1 = unlimited); NeMo also writes a list of lists (several
    # trained contexts, the first is the default)
    contexts = enc["att_context_size"]
    contexts = [list(c) for c in contexts] if isinstance(contexts[0], (list, tuple)) else [list(contexts)]
    if att_context is not None and att_context not in contexts:
        sys.exit(f"--att-context {att_context}: this checkpoint was trained with {contexts}")
    decoding = cfg.get("decoding", {})
    model_type = decoding.get("model_type", "rnnt")
    durations = list(decoding.get("durations") or cfg.get("model_defaults", {}).get("tdt_durations") or [])
    if model_type == "tdt" and not durations:
        sys.exit("tdt model without durations in the config")
    n_joint_out = tensors["joint.joint_net.2.weight"].shape[0]
    assert n_joint_out == joint["num_classes"] + 1 + len(durations), (n_joint_out, joint["num_classes"], durations)
    ctc = None
    if "ctc_decoder.decoder_layers.0.weight" in tensors:
        w = tensors["ctc_decoder.decoder_layers.0.weight"]
        ctc = {"feat_in": int(w.shape[1]), "num_classes": int(w.shape[0]) - 1, "blank_id": int(w.shape[0]) - 1}
    config = {
        "sample_rate": cfg["sample_rate"],
        "preprocessor": {
            "n_fft": pre["n_fft"], "win_length": int(pre["window_size"] * cfg["sample_rate"]),
            "hop_length": int(pre["window_stride"] * cfg["sample_rate"]), "n_mels": pre["features"],
            "window": pre["window"], "normalize": pre["normalize"], "preemph": 0.97,
            "log_zero_guard_type": "add", "log_zero_guard_value": 2.0 ** -24, "mag_power": 2.0,
            "dither": pre.get("dither", 0.0), "pad_to": pre.get("pad_to", 0), "center": True,
        },
        "encoder": {
            "feat_in": enc["feat_in"], "n_layers": enc["n_layers"], "d_model": enc["d_model"],
            "n_heads": enc["n_heads"], "ff_expansion_factor": enc["ff_expansion_factor"],
            "subsampling": enc["subsampling"], "subsampling_factor": enc["subsampling_factor"],
            "subsampling_conv_channels": enc["subsampling_conv_channels"],
            "conv_kernel_size": enc["conv_kernel_size"], "conv_norm_type": enc["conv_norm_type"],
            "self_attention_model": enc["self_attention_model"], "xscaling": enc["xscaling"],
            "untie_biases": enc["untie_biases"], "pos_emb_max_len": enc["pos_emb_max_len"],
            "att_context_size": att_context if att_context is not None else contexts[0],
            "att_context_style": enc.get("att_context_style", "regular"),
            # "causal" / [left, right] / null (= symmetric)
            "conv_context_size": enc.get("conv_context_size"),
            "causal_downsampling": bool(enc.get("causal_downsampling", False)),
        },
        "decoder": {"pred_hidden": dec["prednet"]["pred_hidden"], "pred_rnn_layers": dec["prednet"]["pred_rnn_layers"],
                    "vocab_size": dec["vocab_size"], "blank_as_pad": dec["blank_as_pad"]},
        "joint": {"joint_hidden": joint["jointnet"]["joint_hidden"], "activation": joint["jointnet"]["activation"],
                  "num_classes": joint["num_classes"], "encoder_hidden": joint["jointnet"]["encoder_hidden"]},
        "decoding": {"model_type": model_type, "strategy": decoding.get("strategy", "greedy_batch"),
                     "max_symbols": decoding.get("greedy", {}).get("max_symbols", 10), "durations": durations},
        "ctc": ctc,
        "blank_id": joint["num_classes"],
        "n_tensors": len(tensors),
    }
    if len(contexts) > 1:
        config["encoder"]["att_context_sizes"] = contexts
    if global_stats:
        st = torch.load(global_stats, map_location="cpu", weights_only=False)
        mean, std = [float(v) for v in st["mean"]], [float(v) for v in st["std"]]
        assert len(mean) == pre["features"] and len(std) == pre["features"], (len(mean), len(std))
        config["preprocessor"]["global_stats"] = {"mean": mean, "std": std, "source": Path(global_stats).name}
    elif (out / "config.json").exists():  # keep the statistics this model directory already has
        try:
            kept = json.load(open(out / "config.json")).get("preprocessor", {}).get("global_stats")
        except (OSError, ValueError):
            kept = None
        if kept and len(kept.get("mean", [])) == pre["features"] and len(kept.get("std", [])) == pre["features"]:
            config["preprocessor"]["global_stats"] = kept
            print(f"kept the global log-mel statistics of the existing {out / 'config.json'} ({kept.get('source', 'no source recorded')})")
    json.dump(config, open(out / "config.json", "w"), indent=1)
    json.dump(pieces, open(out / "vocab.json", "w", encoding="utf-8"), ensure_ascii=False)
    # text -> ids in the engine (keyword verification): the pieces with their SentencePiece
    # scores and the tokenizer's own normaliser, read from the model file (usually BPE with nmt_nfkc; with
    # identity SARA AM stays one code point)
    spm_type, spm_norm, dummy_prefix, unk_surface = spm_specs(sp)
    tok = {"type": spm_type, "normalizer": spm_norm, "add_dummy_prefix": dummy_prefix, "unk_id": sp.unk_id()}
    if unk_surface is not None:  # what the engine writes for <unk> (e.g. "⁇" without the default's spaces)
        tok["unk_surface"] = unk_surface
    json.dump({**tok, "pieces": pieces, "scores": scores}, open(out / "tokenizer.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"wrote {len(tensors)} tensors, {sum(t.numel() for t in tensors.values()) / 1e6:.1f}M params, "
          f"{len(pieces)} pieces ({spm_type}, normaliser {spm_norm}), model_type={model_type} durations={durations} ctc={'yes' if ctc else 'no'} -> {out}")


if __name__ == "__main__":
    args = sys.argv[1:]
    stats = context = None
    if "--global-stats" in args:
        i = args.index("--global-stats")
        stats = args[i + 1]
        del args[i:i + 2]
    if "--att-context" in args:
        i = args.index("--att-context")
        context = [int(v) for v in args[i + 1].split(",")]
        del args[i:i + 2]
    main(args[0], args[1], stats, context)
