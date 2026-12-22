# bloomery's server image: the prebuilt release on Ubuntu 24.04 (glibc 2.39, above the
# release's 2.34 floor). The GPU comes from the host's NVIDIA Container Toolkit
# (run with `--gpus all`); libcuda is injected by that runtime, never baked in.
# linux/amd64 carries the x86-64 sm_86 archive (SHA256) and, where the release has one, the
# sm_120a archive (SHA256_SM120A), which alone holds the RTX 50 series' native FP4 and FP8
# products: each bin picks between them at start (image-pick.sh, by install.sh's own rule).
# linux/arm64 takes the GB10 archive (SHA256_ARM64).
#
# Build:  docker build --platform linux/amd64 -t ghcr.io/midagedev/bloomery:0.2.0 \
#             --build-arg VERSION=0.2.0 \
#             --build-arg SHA256=<the release's own sha256> \
#             --build-arg SHA256_SM120A=<the sm_120a archive's> tools/release
# Run:    docker run --gpus all -p 8080:8080 -v bloomery-cache:/root/.cache/bloomery \
#             ghcr.io/midagedev/bloomery:0.2.0 --hf unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M
# (model downloads and the driver's compiled GPU code land in the bloomery-cache volume;
# arguments after the image name reach bloomery-serve itself, after the entrypoint's
# --host 0.0.0.0, which every seat needs to answer through the published port).
FROM ubuntu:24.04
ARG VERSION=0.2.0
ARG SHA256=cca1271b093cd2610660c700dd3d48b1ded272b7c8f377faa7dc5a93d2b13de8
ARG SHA256_SM120A=
ARG SHA256_ARM64=
ARG TARGETARCH
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl \
 && rm -rf /var/lib/apt/lists/*
COPY install.sh image-pick.sh /usr/local/lib/bloomery/
RUN set -eu; \
    get() { \
        asset="bloomery-${VERSION}-$1.tar.gz"; \
        curl -fsSL -o "/tmp/${asset}" "https://github.com/midagedev/bloomery/releases/download/v${VERSION}/${asset}"; \
        echo "$2  /tmp/${asset}" | sha256sum -c -; \
        mkdir -p "/opt/bloomery/$1"; \
        tar -xzf "/tmp/${asset}" -C "/opt/bloomery/$1" --strip-components=1; \
        rm "/tmp/${asset}"; \
    }; \
    case "${TARGETARCH}" in \
        amd64) \
            get linux-x86_64-cuda-sm86 "${SHA256}"; \
            if [ -n "${SHA256_SM120A}" ]; then get linux-x86_64-cuda-sm120a "${SHA256_SM120A}"; fi ;; \
        arm64) \
            [ -n "${SHA256_ARM64}" ] || { echo "the arm64 image needs the archive's sha256 (--build-arg SHA256_ARM64)" >&2; exit 1; }; \
            get linux-aarch64-cuda-sm121a "${SHA256_ARM64}" ;; \
        *) echo "no bloomery release for ${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    chmod +x /usr/local/lib/bloomery/image-pick.sh; \
    for bin in bloomery-serve bloomery-quantize; do ln -s /usr/local/lib/bloomery/image-pick.sh "/usr/local/bin/${bin}"; done
ENV CUDA_CACHE_PATH=/root/.cache/bloomery/nv
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/bloomery-serve", "--host", "0.0.0.0"]
CMD ["--port", "8080"]
