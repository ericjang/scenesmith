# GB300 / aarch64 port — status and caveats

This branch (`avi/aarch64-mod`) makes SceneSmith run end-to-end inside Docker
on an aarch64 GB300 (Blackwell, compute capability 10.3) node. A full scene
generation run (floor plan → furniture → wall → ceiling → manipulands, with
SAM3D-generated assets and Blender rendering) completed successfully on
2026-06-09 in ~1h08m on a single GPU
(`outputs/2026-06-09/03-39-07/scene_000` on the Weka mount).

Everything below is a known caveat, hack, or risk factor that a future
developer or agent should keep in mind before extending this work. Most of
these are **container-only workarounds** and should not be upstreamed
casually.

## How to run

- Image: `scenesmith:gb300-sam3d`, built from `Dockerfile.gb300`
  (`--build-arg INSTALL_SAM3D=true` to include the SAM3D source build).
- Persistent data/checkpoints/outputs/caches live under
  `/mnt/weka/eric/video_transformer_data/scenesmith` on the GB300 host and
  are bind-mounted into the container (see `docker-compose.yaml` env-var
  overrides: `SCENESMITH_DATA_DIR`, `SCENESMITH_CHECKPOINTS_DIR`,
  `SCENESMITH_PROMPTS_DATA_DIR`, `SCENESMITH_OUTPUTS_DIR`).
- Required docker flags: `--cap-add=SYS_ADMIN --cap-add=SYS_CHROOT
  --security-opt apparmor=unconfined --security-opt seccomp=unconfined
  --shm-size=16g` (bubblewrap/Blender sandboxing fails without them).
- Required env: `ATTN_BACKEND=sdpa SPARSE_ATTN_BACKEND=sdpa
  TORCH_CUDA_ARCH_LIST=10.0+PTX`.
- Entry: `source /app/env.aarch64.sh && python main.py +name=... \
  experiment.csv_path=...`.

## Caveat 1 — Open3D shim (`docker/open3d_compat/`)

Open3D has no usable wheel for aarch64 + CPython 3.12, but
`sam-3d-objects` imports it at module-import time. The shim is a 133-line
pure-numpy fake `open3d` package, placed first on `PYTHONPATH` so
`import open3d` resolves to it.

**These are NOT faithful implementations:**

| API | What the shim actually does |
|---|---|
| `simplify_quadric_decimation` | Truncates the face list to the first N faces — not decimation |
| `registration_icp` | Centroid-translation alignment only — no iteration, no rotation |
| `segment_plane` | Least-squares SVD fit, not RANSAC — not outlier-robust |
| `VoxelGrid.create_from_triangle_mesh_within_bounds` | Voxelizes vertices only, not triangle surfaces |
| `remove_duplicated_vertices` / `remove_degenerate_triangles` / `remove_non_manifold_edges` | No-ops |

**Why this is currently acceptable:** the only call sites are SAM3D's
layout-post-optimization path, which operates on a `deepcopy` of the mesh
and produces only a pose estimate. SceneSmith consumes only `output["glb"]`
(`sam3d_pipeline_manager.py`, `_generate_3d_from_image_and_mask`) and
discards the pose, and the whole block is wrapped in `try/except` upstream.
The exported asset geometry is unaffected.

**Risk:** if anyone starts consuming SAM3D pose outputs, enables the
pointmap/layout mode for real, or upstream SAM3D adds Open3D calls
elsewhere, they will silently get fake-algorithm results. Cheap hardening:
pass `with_layout_postprocess=False` from `sam3d_pipeline_manager.py`
(result is discarded anyway) and shrink the shim to import-time stubs.

## Caveat 2 — global `trunc_normal_` monkey-patch

`sam3d_pipeline_manager._patch_cuda_trunc_normal_for_blackwell()` replaces
`torch.nn.init.trunc_normal_` **process-wide and permanently** with a
version that no-ops on CUDA tensors. This avoids a Torch jiterator `erfinv`
NVRTC path that requests `sm_103` exactly (which NVRTC rejects).

Safe today only because SAM3D loads checkpoints immediately after module
construction, overwriting the skipped initialization. **Any future code in
the geometry-generation server process that constructs a CUDA module and
relies on `trunc_normal_` without a subsequent checkpoint load will get
uninitialized weights, silently.**

## Caveat 3 — vendored SAM3 encoder/decoder patches

`_patch_sam3_encoder_cuda_reductions()` replaces
`TransformerEncoder._prepare_multilevel_features` with a ~70-line copy that
computes `level_start_index` on CPU (avoiding another NVRTC `sm_103` JIT
path), and `_patch_sam3_decoder_ffn_dtype()` rewrites
`TransformerDecoderLayer.forward_ffn` to cast inputs to the layer weight
dtype with autocast disabled.

These pin behavior to the current `sam3` package version. **If the SAM3
repo is bumped, these patches may silently diverge from upstream logic.**
Re-diff them against upstream on any SAM3 update.

## Caveat 4 — mixed dtype strategy for SAM3 / SAM3D

- The SAM3 segmentation model is cast wholesale to bfloat16 and inference
  runs under a bf16 autocast (`generate_mask`).
- The SAM3D pipeline is forced to float32 (`config.dtype` /
  `config.shape_model_dtype`).

This was needed to stop bf16-activation × fp32-weight matmul failures on
GB300. In the successful run, **14 of the SAM3 segmentation calls failed
with "No instances detected with prompt 'background'"** and fell back. It
is unverified whether the bf16 cast worsens segmentation quality vs. fp32 —
worth an A/B if generated-asset quality matters.

## Caveat 5 — session-memory summarization is broken via ChatGPT OAuth

There is no `OPENAI_API_KEY`; OpenAI calls route through a ChatGPT OAuth
token via `oauth_bootstrap.py`. That proxy rejects scalar (non-list) input,
and the turn-trimming summarizer sends scalar input, so every summarization
call fails with `400 {'detail': 'Input must be a list'}` and falls back to
image-stripping. Non-fatal, but **summarization is silently not happening**.
Fix is in the summarizer call shape or the proxy, not in configs.

Related: `gpt-5.5` was chosen because gpt-5/5.1/5.2 were rejected by this
particular ChatGPT/Codex account. The default-model switch across
`configurations/*/base_*_agent.yaml` is account-driven, not a considered
upstream default.

## Caveat 6 — image generation forced to Gemini

No OpenAI image API access (no API key), so runs must override all
`image_generation.backend` and `thin_covering` generator backends to
`gemini`, with `GOOGLE_API_KEY` provided (e.g. from `/workspace/.secrets`
via a temporary env file). See the hydra overrides in
`/data/codex_handoff.txt`.

## Caveat 7 — `install_sam3d_docker.sh` uses a hardcoded dep list

The script no longer filters upstream `requirements.txt`; it installs a
hand-pinned inference-only subset (training/notebook/x86-only/cu121-pinned
packages dropped, e.g. `decord`, `utils3d`). It also source-builds
`cumm` v0.8.2 and `spconv` v2.3.8 for CUDA 12.8 with a manual
`core_cc*.so` fallback, and installs kaolin with
`IGNORE_TORCH_VER=1 --no-deps`. **This list will drift from upstream
requirements.txt** — revisit it on any sam-3d-objects bump.

## Caveat 8 — worker pool must stay fork-based

A previous attempt switched `worker_pool.py` to the `spawn` multiprocessing
context to dodge CUDA re-init after worker restarts. Spawned workers
re-import `main.py`, which imports `bpy`, and die with
`ModuleNotFoundError: No module named '_bpy'`. The change was reverted.
**Do not switch to spawn** unless worker entrypoints are decoupled from the
bpy-importing main module.

## Caveat 9 — compute-capability normalization

`cuda_env_setup._normalize_torch_cuda_arch` maps any detected `10.x`
compute capability to `TORCH_CUDA_ARCH_LIST=10.0+PTX` because NVRTC in
CUDA 12.8 rejects `sm_103`. When the toolchain gains native `sm_103`
support, this (and Caveats 2–3, which exist for the same reason) can be
removed. `cuda_env_setup` also disables the cuDNN SDPA backend.

## Known-good run reference

The handoff document `/data/codex_handoff.txt` (workspace host, not in this
repo) contains the full docker-run skeleton, mount table, and hydra
override list used for the successful run.
