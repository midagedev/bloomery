#!/usr/bin/env bash
# shellcheck shell=bash
# The seat the image-input oracle runs for: what clefvis.sh and build-clefvis.sh need that is a property of the seat, not of
# the machine. Sourced after tools/ref/ref-paths.sh, which has picked the model profile (BLOOMERY_MODEL); never executed,
# and it exports nothing. A seat is a family of the Qwen3-VL tower (mtmd `qwen3vl_merger`) and its text model, of the GLM
# tower (`glm5v`) and its, of the MiniCPM-V 4.7 tower (`minicpmv4_7`) and its, of the RADIO tower (`nemotron_omni`), the
# Pixtral tower (`pixtral`), the Hy4-flash tower (`hy_v4_flash`) or the Inkling 2 tower (`inkling2v`) and the vocabulary of its text model, or EmbeddingGemma 2
# (`gemma4v` and the encoder), which has a dumper of its own:
#
#   qwen35     Clef-Flash         sets ref_clefvis_*             mainline 53ed051ce (the model profile's LCPP)
#   qwen35moe  Qwen3.6-35B-A3B    sets fx_ref_qwen35moe_vis_*    mainline 36a73916e (QVIS_LCPP), the fixture tier only (the
#                                 fixture text model + the synthetic mmproj; the real seat retired with its file)
#   qwen4exp   Qwen3.8-Flash-Next sets ref_qwen4exp_vis_*        mainline 36a73916e (QVIS_LCPP)
#   glm5next   GLM-5.3-Flash      sets fx_ref_glm5next_vis_*     mainline 36a73916e (QVIS_LCPP), the fixture tier only
#   minicpmv47 MiniCPM-V 4.7      sets ref_minicpmv47_vis_*      mainline 358a420ec (MC47_LCPP), the tower arm only
#   gemma-embedding2  EmbeddingGemma 2  sets ref_gemma_embedding2_*  mainline 6868a52cb (the model profile's LCPP), dumped by
#                                 tools/ref/emb2/emb2.sh; build-clefvis.sh builds its binary, clefvis.sh refuses the seat
#   nemotron_h_moe  Nemotron 3.5 Bolt  sets ref_nemotron_h_moe_vis_*  mainline cd0a5b6a1 (L5_LCPP), a CPU build: the sets are the CPU run,
#                                 the tower arm only (preproc and taps)
#   mistral-large4  Mistral Large 4  sets ref_mistrallarge4_vis_*  mainline 78feec062 (the model profile's LCPP), a CPU build: the sets
#                                 are the CPU run, the tower arm only (preproc and taps, the output end)
#   hy_v4_flash  Hy4-flash        sets ref_hy4_vis_*             PR #32517's head 0a054d0b0 (the model profile's LCPP), a CPU build: the
#                                 sets are the CPU run, the tower arm only (preproc and taps, the output end)
#   inkling2    Inkling 2 Mini    sets ref_inkling2_vis_*        mainline 59b716523 (INK2V_LCPP), a CUDA build: the tower arm in full (preproc, taps, and
#                                 the twin) and the chat ids (`--ids`) of tools/ref/clefvis/requests-inkling2.jsonl
#
# The row is picked by BLOOMERY_MODEL, the model profile's name: MiniCPM-V 4.7's text profile (models/minicpmv47.sh) is a
# qwen35moe file and says MODEL_NAME=qwen35moe, which is Qwen3.6's row. The Qwen seats and the GLM seat share the mainline tree
# and so the binary; the Clef seat keeps its own tree and binary, so its sets' bytes do not move with the Qwen seats' pin, and
# MiniCPM's tree (mainline gained `minicpmv4_7` at 69f201a20, after 36a73916e) has its own, dump_mtmd_mc47. The values below are the ones crates/refset names for the same seat
# (arch/qwen35/clefvis.rs, arch/qwen35moe/vis.rs, arch/qwen4exp/vis.rs): the family checks a set's `# model`, `# mmproj`,
# `# build` lines against them.
#
#   FAMILY          clef | qvis | mcvis | emb2: which arms the seat has. emb2: emb2.sh's steps, none of clefvis.sh's;
#                   clef: set A (preproc), the release's ids (clef_ref.py), set D;
#                   qvis: the chat ids (E) and the decode steps (F), the tower tapped to its output end; mcvis: sets A and B per
#                   tile (dump_mtmd's canvas seat), the chat ids (E, kind canvas-chatids) and the hidden rows (C, canvas-hidden),
#                   no prose, bf16 or decode arm
#   PREPROC         1: the tower arm writes set A (preproc, the card run only): Clef and the GLM seat; 0: the Qwen seats
#   ARMS            the prompt kinds a case dumps: hidden (C), prose (C', with PROSE_IDS), bf16rows (C''); the GLM seat's is hidden
#   IMAGES_EXTRA    a file of more image rows (images.tsv's format) the tower arm takes after images.tsv: the GLM seat's cap case
#   IMAGES_LIST     the file of image rows the tower arm takes (images.tsv's format; default images.tsv): MiniCPM's three images
#   SEAT            the projector the seat is for, passed to dump_mtmd as --seat: it refuses another projector's mmproj by name
#                   (empty: the seat is whatever the mmproj's projector says, as the Qwen and GLM seats have always run)
#   IMAGE_PAD_ID    the id of the text model's image token, passed to dump_mtmd as --image-pad-id (empty: its Qwen default)
#   STAGE_NAME      the name of the chat run's staging directory (empty: MODEL_NAME): MiniCPM's text profile is a qwen35moe file, and
#                   Qwen3.6's chat run stages under that name
#   RESPELL_SOURCE  the fixture's first shard the text model is a respelled copy of (tools/ref/gguf-respell.py): the set's
#                   `# fixture` line is that file's, and dump_mtmd refuses a copy whose bloomery.respell.source names another
#   SETPFX          the sets' common name
#   ORACLE          the mainline tree the sets are dumped from, its build/bin holding libmtmd, libllama and libggml
#   BIN             the dumper binary of that tree
#   DUMPER          the dumper's source (default tools/ref/clefvis/dump_mtmd.cpp; EmbeddingGemma 2's tools/ref/emb2/dump_emb2.cpp)
#   MMPROJ, MMPROJ_SHA256, TEXT, PROSE_IDS, PROSE_SHA256   the files the sets are dumped from and their digests
#   CASES, REQUESTS the cases (case, images, decode steps) and the chat requests the ids come from (qvis)
#   REF             where a case's ids file is
#   NCMOE_A6000, NCMOE_3090   the experts of this many blocks stay in host memory on that card (0: the model fits)
#   ROWS_FROM       dump_mtmd hidden --rows-from: where result_norm is read. embd: the context's embeddings (Clef, Qwen3.6);
#                   node: the graph node through cb_eval (Qwen3.8: qwen4exp's n_embd_out is hc * n_embd, so mainline's embedding
#                   extraction reads past result_norm). A node-read set says `# rows_from node`; asking for a node splits the
#                   scheduler's graph, so its rows differ from the embeddings' by rounding
#   CPU_ONLY        1: the oracle tree has no CUDA backend, so the base sets are written by the CPU run (`clefvis.sh --cpu`, no
#                   card lock, no twin); 0: the base sets are the card run and `--cpu-twin` writes the twin
#   TAPS            the tower arm's taps of a qvis-family seat: final (the output end) or full (the seat's per-block nodes)
#   THREADS         the CPU threads of a card run's host-side experts and of the twin
#
# SC2034: every name here is read by the files that source this one.
# shellcheck disable=SC2034
: "${QVIS_LCPP:=/home/user/llama.cpp-36a73916}"
# MiniCPM-V 4.7's tree: mainline at 358a420e (just build-mc47-lcpp), the first one this seat's sets were dumped from
: "${MC47_LCPP:=/home/user/llama.cpp-358a420e}"
# The nemotron_h_moe profile's tree: mainline at cd0a5b6a1 (a CPU build; its `nemotron_omni` projector, the RADIO tower of Nemotron
# 3.5 Bolt, is in mainline from that commit)
: "${L5_LCPP:=/home/user/llama.cpp-mainline-bolt}"
# The inkling2 profile's tower and chat-template tree: mainline at 59b716523, the first one with mtmd's `inkling2v`; the Mini's text file is
# opened vocabulary-only (its tensor layout is the PR tree's, mainline's loader refuses a full load). A CUDA build. On the 5090 workstation
# the tree is /root/lcpp-qwen4: set INK2V_LCPP there (BLOOMERY_BOX_ENV).
: "${INK2V_LCPP:=/home/user/llama.cpp-59b71652}"
DATA=${BLOOMERY_DATA:-/root/bloomery-data}
# CLEFVIS_OUT moves the binary's directory, as build-clefvis.sh reads it (a scratch build under test).
BINDIR=${CLEFVIS_OUT:-$DATA/bin}
NCMOE_A6000=0 NCMOE_3090=0 ROWS_FROM=embd THREADS=16 CASES=tools/ref/clefvis/cases.tsv REQUESTS= CPU_ONLY=0 TAPS=final
PREPROC=0 ARMS="hidden prose bf16rows" IMAGES_EXTRA="" IMAGE_PAD_ID="" RESPELL_SOURCE="" SEAT="" IMAGES_LIST=tools/ref/clefvis/images.tsv STAGE_NAME=""
DUMPER=tools/ref/clefvis/dump_mtmd.cpp
case ${BLOOMERY_MODEL:-} in
  qwen35)
    FAMILY=clef PREPROC=1 SETPFX=ref_clefvis ORACLE=$LCPP BIN=$BINDIR/dump_mtmd
    MMPROJ=/root/models/clef-flash/mmproj-Cloudflare_clef-flash-bf16.gguf
    MMPROJ_SHA256=3c45b34aee6f353a0d41d6b96ba712a498a17a82f0a6152bf68a5021f9652c0f
    TEXT=$FLASH_Q8
    REF=${CLEFVIS_REF:-$DATA/clefvis/ref}
    ;;
  qwen35moe)
    # Qwen3.6 on the fixture tier (the seat's real file retired 2026-11-18): the text model is the fixture file itself, read
    # by mainline as it is (the fixture says qwen35moe, mainline's own spelling, so no respelled copy), and the projector is
    # the synthetic encoder file (just fixture-mmproj, vision::arch::qwen3vl::fixture), pinned by the sha the fx families of
    # crates/refset/src/arch/qwen35moe/vis.rs pin. No prose arm: the fixture seat's gate reads no C' set. The ids go to
    # $DATA/qvis/fx_qwen35moe, beside the real seat's (its sets stay in place until deleted with their families).
    fixture_dump_tier clefvis.sh
    [ -n "$SET_PREFIX" ] || { echo "profile.sh: the qwen35moe image-input seat runs on the fixture tier (BLOOMERY_TIER=fixture; just dump-ref-qvis qwen35moe sets it); the real seat retired with its file (exit 66)" >&2; exit 66; }
    FAMILY=qvis ARMS="hidden bf16rows" SETPFX=${SET_PREFIX}ref_qwen35moe_vis ORACLE=$QVIS_LCPP BIN=$BINDIR/dump_mtmd_qvis
    MMPROJ=/models/fixtures-mainline/qwen35moe/mmproj-fixture-bf16.gguf
    MMPROJ_SHA256=8fb7ca9c074a62131187e6641a753b3debcda108397128a73fff0fe962d08ac7
    TEXT=$MODEL
    CASES=tools/ref/qvis/cases.tsv REQUESTS=tools/ref/qvis/requests.jsonl
    REF=${QVIS_REF:-$DATA/qvis/${SET_PREFIX}qwen35moe}
    # the 2.6 GB fixture fits a card whole with the tower and a 4,096 context: no experts stay on the host
    THREADS=16
    ;;
  qwen4exp)
    ROWS_FROM=node FAMILY=qvis SETPFX=ref_qwen4exp_vis ORACLE=$QVIS_LCPP BIN=$BINDIR/dump_mtmd_qvis
    MMPROJ=/models/mmproj/Qwen3.8-Flash-Next-GGUF/mmproj-BF16.gguf
    MMPROJ_SHA256=2e788f8c511d8093c7b43cb87b2fd7e14228340318057f8fb20c86df2efe2355
    TEXT=/data/models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
    PROSE_IDS=$DATA/qwen4exp/corpus-prose.ids
    PROSE_SHA256=dca5f89b2903f9ffd2f4e20eec18a9fdf3561bcb531a721a114e4fab68e925be
    CASES=tools/ref/qvis/cases.tsv REQUESTS=tools/ref/qvis/requests.jsonl
    REF=${QVIS_REF:-$DATA/qvis/qwen4exp}
    # the 111 GB file does not fit a card: the experts of the first blocks stay on the host (tools/ref/models/qwen4exp.sh
    # sizes llama-bench 26 and 43 for a 512-token context; the dump's 4,096 context and tower want a block or two more)
    NCMOE_A6000=${QVIS_NCMOE_A6000:-28} NCMOE_3090=${QVIS_NCMOE_3090:-45}
    THREADS=24
    ;;
  glm5next)
    # GLM-5.3-Flash on the fixture tier: the text model is the fixture's copy in mainline's spelling `glm5-next`
    # (tools/ref/gguf-respell.py: only the header differs), read vocab-only by the tower arm; sets carry the fx_ prefix
    # (ref-paths.sh SET_PREFIX). The real tier waits for its file's spelling and offload plan (a release-batch round).
    fixture_dump_tier clefvis.sh
    [ -n "$SET_PREFIX" ] || { echo "profile.sh: the glm5next image-input seat runs on the fixture tier (BLOOMERY_TIER=fixture); the real file is a later round (exit 66)" >&2; exit 66; }
    FAMILY=qvis PREPROC=1 ARMS=hidden SETPFX=${SET_PREFIX}ref_glm5next_vis ORACLE=$QVIS_LCPP BIN=$BINDIR/dump_mtmd_qvis
    MMPROJ=/models/mmproj/unsloth--GLM-5.3-Flash-GGUF/mmproj-BF16.gguf
    MMPROJ_SHA256=82b7adb44411dbb298b1c689567804e5ed0790d80f308ed8b5b6b8ac0527d2ac
    TEXT=${QVIS_FIXTURE_MAINLINE_ROOT:-/models/fixtures-mainline}/glm5next/$(basename "$MODEL")
    RESPELL_SOURCE=$MODEL
    IMAGE_PAD_ID=154854
    IMAGES_EXTRA=tools/ref/clefvis/images-glm5v.tsv
    CASES=tools/ref/qvis/cases.tsv REQUESTS=tools/ref/qvis/requests.jsonl
    REF=${QVIS_REF:-$DATA/qvis/${SET_PREFIX}glm5next}
    # the 8 GB fixture fits a card whole with the tower and a 4,096 context: no experts stay on the host
    THREADS=16
    ;;
  minicpmv47)
    # the text model is a qwen35moe file with its own vocabulary (models/minicpmv47.sh): the tower and chat arms load the
    # vocabulary only, the hidden arm the whole 21.2 GB file, which a 48 GB card holds with the tower and a 4,096 context (the
    # 24 GB card does not: NCMOE_3090 keeps the experts of that many blocks on the host). The image token is `<unk>`, id 248077
    # (llama-tokenize of the file). The sets: preproc and taps per tile, chatids_mc1..3 (--ids) and hidden_mc1..3
    FAMILY=mcvis PREPROC=1 ARMS="hidden" SEAT=minicpmv4_7 SETPFX=ref_minicpmv47_vis ORACLE=$MC47_LCPP BIN=$BINDIR/dump_mtmd_mc47
    IMAGE_PAD_ID=248077 STAGE_NAME=minicpmv47 REF=${MCVIS_REF:-$DATA/mcvis/minicpmv47}
    NCMOE_3090=${MCVIS_NCMOE_3090:-4}
    MMPROJ=/data/models/MiniCPM-V-4.7-35B-A3B/mmproj-model-f16.gguf
    MMPROJ_SHA256=bff3b688e14c300eca273092c37c50a0ddfcc2054e079af1a0480edeed5d20f1
    TEXT=/data/models/MiniCPM-V-4.7-35B-A3B/MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf
    IMAGES_LIST=tools/ref/clefvis/images-minicpmv47.tsv
    CASES=tools/ref/clefvis/cases-minicpmv47.tsv REQUESTS=tools/ref/clefvis/requests-minicpmv47.jsonl
    THREADS=16
    ;;
  gemma-embedding | gemma-embedding2)
    # the model profile names the files, their digests, the tree and the steps; emb2.sh writes the sets
    FAMILY=emb2 SETPFX=ref_${MODEL_NAME//-/_} ORACLE=$LCPP BIN=$BINDIR/dump_emb2 DUMPER=tools/ref/emb2/dump_emb2.cpp
    ;;
  nemotron_h_moe)
    # The RADIO tower of Bolt's mmproj (mtmd's `nemotron_omni`: patch 16, merge 2, align 32, an image 262,144 to 3,407,872 pixels,
    # normal positions, the image token `<image>`, id 18). The text model is read for its vocabulary only (the tower arm), so the
    # 24 GB file is not loaded; the oracle tree is a CPU build, so the sets are the CPU run (CPU_ONLY) and the tower arm taps the
    # per-block nodes (TAPS=full). The sets: preproc and taps; the prompt arms are the media round's.
    FAMILY=qvis CPU_ONLY=1 TAPS=full PREPROC=1 ARMS="" SEAT=nemotron_omni SETPFX=ref_nemotron_h_moe_vis ORACLE=$L5_LCPP BIN=$BINDIR/dump_mtmd_l5
    IMAGE_PAD_ID=18 STAGE_NAME=nemotron_h_moe REF=${BOLTVIS_REF:-$DATA/qvis/nemotron_h_moe}
    MMPROJ=/data/models/nemotron-3.5-bolt/mmproj-NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf
    MMPROJ_SHA256=0ee891eadc7bf0cae6289b249c74eb1ef420534351f6ef8b64d49f0ca6a926b0
    TEXT=$MODEL
    IMAGES_LIST=${BOLTVIS_IMAGES:-tools/ref/clefvis/images-bolt.tsv}
    THREADS=${BOLTVIS_THREADS:-16}
    ;;
  mistral-large4)
    # The Pixtral tower of Mistral Large 4's mmproj (mtmd's `pixtral`: patch 14, merge 2, align 28, an image 6,272 to 802,816
    # pixels, normal positions, the image token `[IMG]`, id 10, an `[IMG_BREAK]` row after each row of tokens but the last). The
    # text model is read for its vocabulary only (the tower arm), so the 223 GB split set is not loaded; the oracle tree is a CPU
    # build, so the sets are the CPU run (CPU_ONLY) and the tower arm taps the output end (TAPS=final: the last block's
    # `layer_out` and `embd`). The sets: preproc and taps; the prompt arms wait for the seat's placed load.
    FAMILY=qvis CPU_ONLY=1 TAPS=final PREPROC=1 ARMS="" SEAT=pixtral SETPFX=ref_mistrallarge4_vis ORACLE=$LCPP BIN=$BINDIR/dump_mtmd_ml4
    IMAGE_PAD_ID=10 STAGE_NAME=mistral-large4 REF=${ML4VIS_REF:-$DATA/qvis/mistral-large4}
    MMPROJ=/models/Mistral-Large-4-1T-A52B-UD-IQ1_S/mmproj-BF16.gguf
    MMPROJ_SHA256=1a21339f215e565850a7565a794e4ed43dde1d1097eddcfe8b9183cca7e4a307
    TEXT=$MODEL
    IMAGES_LIST=${ML4VIS_IMAGES:-tools/ref/clefvis/images-ml4.tsv}
    THREADS=${ML4VIS_THREADS:-16}
    ;;
  hy_v4_flash)
    # The SigLIP tower of Hy4-flash's mmproj (mtmd's `hy_v4_flash`: patch 16, merge 2, align 32, an image 4,096 to 4,194,304
    # pixels, normal positions, the image token `<｜hy_image▁pad:6124c78e｜>`, id 120120, a newline row after each row of tokens).
    # The text model is read for its vocabulary only (the tower arm), so the 168 GB split set is not loaded; the oracle tree is a
    # CPU build, so the sets are the CPU run (CPU_ONLY) and the tower arm taps the output end (TAPS=final: the last block's
    # `layer_out` and `embd`). The sets: preproc and taps; the prompt arms wait for the seat's placed load.
    FAMILY=qvis CPU_ONLY=1 TAPS=final PREPROC=1 ARMS="" SEAT=hy_v4_flash SETPFX=ref_hy4_vis ORACLE=$LCPP BIN=$BINDIR/dump_mtmd_hy4
    IMAGE_PAD_ID=120120 STAGE_NAME=hy_v4_flash REF=${HY4VIS_REF:-$DATA/qvis/hy_v4_flash}
    MMPROJ=/models/mmproj/AngelSlim--Hy4-flash-GGUF/mmproj-Hy4-flash-bf16.gguf
    MMPROJ_SHA256=8c33a48ef57480abf4854126964058a2015b5da3b773b14c847c995cf8899bda
    TEXT=$MODEL
    IMAGES_LIST=${HY4VIS_IMAGES:-tools/ref/clefvis/images-hy4.tsv}
    THREADS=${HY4VIS_THREADS:-16}
    ;;
  inkling2)
    # The ViT of Inkling 2 Mini's mmproj (mtmd's `inkling2v`: patch 20, merge 2, align 40, an image 1,600 to 6,553,600 pixels = 1..4096 tokens, normal
    # positions, the image token `<|unused_200054|>`, id 200054, no resize inside the budget, a -1.0 pad right and below). The text model is read for
    # its vocabulary and chat template only (the tower and chat arms), so the 17.6 GB file is not loaded; the oracle tree is a CUDA build, so the
    # base sets are the card run and `--cpu-twin` writes the twin. The tower arm taps every block (TAPS=full: patch_embd, embeddings, pre_ln,
    # layer_out of the 23 blocks, projected). The sets: preproc and taps (with the twin) and the chat ids of requests-inkling2.jsonl (`--ids`).
    FAMILY=qvis TAPS=full PREPROC=1 ARMS="" SEAT=inkling2v SETPFX=ref_inkling2_vis ORACLE=$INK2V_LCPP BIN=$BINDIR/dump_mtmd_ink2v
    IMAGE_PAD_ID=200054 STAGE_NAME=inkling2 REF=${INK2VIS_REF:-$DATA/qvis/inkling2}
    MMPROJ=/data/models/Inkling-2-Mini-GGUF/mmproj-BF16.gguf
    MMPROJ_SHA256=2c165c78790e78a3f45a2d1e9e931083e52ee69d45ff2a0dc9c281fdf1a666e7
    TEXT=$MODEL
    IMAGES_LIST=${INK2VIS_IMAGES:-tools/ref/clefvis/images-inkling2.tsv}
    REQUESTS=tools/ref/clefvis/requests-inkling2.jsonl
    THREADS=${INK2VIS_THREADS:-16}
    ;;
  *)
    echo "profile.sh: no image-input seat for BLOOMERY_MODEL='${BLOOMERY_MODEL:-}' (qwen35, qwen35moe, qwen4exp, glm5next, minicpmv47, nemotron_h_moe, mistral-large4, hy_v4_flash, inkling2 or gemma-embedding2)" >&2
    exit 2
    ;;
esac
