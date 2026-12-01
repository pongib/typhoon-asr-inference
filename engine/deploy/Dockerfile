# Build: docker build -f engine/deploy/Dockerfile -t typhoon-asr-server:latest .
#        bakes in every models/<name>/{model.safetensors,config.json,vocab.json,tokenizer.json}; a subset:
#        docker build --build-arg MODELS=models_thai ... (a directory holding only the wanted models)
# Run:   docker run --rm -p 8080:8080 -e TYPHOON_API_KEY=... typhoon-asr-server:latest --workers 4
#        models on the host instead of in the image: build with --build-arg MODELS=engine/deploy/no_models
#        and run with -v /opt/models:/models (every /opt/models/<name>/ with config.json + model.safetensors is served)
#
# By default the binary is compiled for Sapphire/Emerald Rapids (AVX-512 + AMX). On a CPU with AVX-512
# but no AMX the engine detects that at start-up and falls back to the f32 path (several times slower
# per core, same output); a CPU without AVX-512 cannot run this build at all. For other hosts pass
# --build-arg TARGET_CPU=...: x86-64-v3 for any AVX2 machine (AMX is still used where the CPU has it),
# native for the machine that builds (also the choice on arm64).
# ffmpeg is included so the server accepts mp3/m4a/webm/ogg and any sample rate, not only 16 kHz wav.

FROM rust:1.90-bookworm AS build
WORKDIR /src
COPY engine/Cargo.toml engine/Cargo.lock* ./
COPY engine/crates ./crates
# target-cpu=sapphirerapids enables AVX-512 + AMX code generation (the repo's .cargo/config.toml uses
# target-cpu=native for local builds). The build names its target explicitly, which makes cargo
# apply the flags to the engine only: build scripts and procedural macros run on the machine that
# builds, and that machine need not have the instructions of the target CPU (a laptop, a CI
# runner, an emulated build).
ARG TARGET_CPU=sapphirerapids
ENV RUSTFLAGS="-C target-cpu=${TARGET_CPU}"
RUN TARGET="$(rustc -vV | sed -n 's/^host: //p')" \
    && cargo build --release -p typhoon-asr --target "$TARGET" \
    && mkdir /out \
    && cp "target/$TARGET/release/typhoon-asr-server" "target/$TARGET/release/typhoon-asr" /out/ \
    && strip /out/typhoon-asr-server /out/typhoon-asr

# MODELS = directory in the build context whose sub-directories are the models to bake in
# (default: models/ = every exported model; e.g. --build-arg MODELS=models_thai for a Thai-only image).
# They pass through a stage of their own that makes them readable by every user: exported weights
# are often readable by their owner only, and a container that does not run as root (the Helm
# chart's pods) could not open them. A stage, so that the final image holds them once.
FROM debian:bookworm-slim AS models
ARG MODELS=models
COPY ${MODELS} /models
RUN chmod -R a+rX /models

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl ffmpeg && rm -rf /var/lib/apt/lists/*
COPY --from=build /out/typhoon-asr-server /usr/local/bin/typhoon-asr-server
COPY --from=build /out/typhoon-asr /usr/local/bin/typhoon-asr
COPY --from=models /models /models
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s CMD curl -sf http://127.0.0.1:8080/healthz || exit 1
ENTRYPOINT ["typhoon-asr-server", "--port", "8080", "--models-dir", "/models"]
CMD ["--workers", "4"]
