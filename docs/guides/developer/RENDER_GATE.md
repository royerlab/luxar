# Render gate: exactness and performance, build against build

The render gate measures a **candidate** viewer build against a **baseline** build
on the machine it runs on, and fails when the candidate renders differently than
its commit says it should, or renders slower. It is an opt-in tool for changes to
the render path (shaders, materials, the frame loop, view-dependent CPU logic),
not a CI gate: CI has no GPU, and the answer it gives is only meaningful on real
hardware.

```bash
make render-gate BASE=origin/main CAND=HEAD                   # exactness, IDENTICAL class
make render-gate BASE=HEAD~1 CAND=HEAD CLASS=ULP              # a math-moving commit
make render-gate BASE=HEAD~1 CAND=HEAD INTENDED=env_splats    # declared intended change
make render-gate BASE=origin/main CAND=HEAD SUITE=perf        # performance only
make render-gate BASE=HEAD CAND=WORKTREE ONLY=mixed           # uncommitted work, one case
make render-gate BASE=HEAD~1 CAND=HEAD SUITE=counters GATE_ARGS="--expect exp.json"
make render-gate BASE=origin/main CAND=HEAD SUITE=all GATE_ARGS="--heavy"
```

`SUITE` is `exact`, `perf`, any suite declared in the manifest's `suites` block
(`counters`, `playback`, `hosted`, `trees`, `cache`; see
[Workload suites](#workload-suites)), or `all` for every one of them.

The script behind it is `packages/luxar-viewer/scripts/render-gate/run-gate.mjs`
(pass extra flags with `GATE_ARGS=`, e.g. `GATE_ARGS="--backends webgl --dsf 1"`).
Reports land in `delme/gate/<label>/`: `report.md`, `report.json` and, for every
view that differed, a heatmap PNG (black: identical; blue: drift; red: flip).
An excluded control view also records the A/A HDR and LDR scores (each with the
`bbox` and count of its differing pixels, so lens-confined vs scene-wide reads off
`report.json`), heatmaps, pick mismatches (or `lengthMismatch` when the two pick
buffers differ in size), element counts, camera matrices, and within-page
stability in `report.json`; the report links the control heatmaps and summarizes
those fields.

## Measuring stock Chrome on Wayland

Use `--stock --headed` to measure the browser path users run. `--stock` omits
the gate's GPU blocklist, unsafe WebGPU, developer feature, ANGLE/Vulkan, and
Linux `--no-sandbox` and `--disable-dev-shm-usage` launch-stability flags.
On hosts that need those flags to launch Chrome, restore them with
`--chrome-args --no-sandbox,--disable-dev-shm-usage`. Headed mode is needed
for stock Linux Chrome:
headless Chrome otherwise uses SwiftShader, which the gate refuses to measure.
On Linux with NVIDIA, stock WebGPU requires Chrome 147 or newer, Wayland, and
the proprietary driver; stock WebGL uses ANGLE on OpenGL. Chrome chooses the
GPU driving the display, so check the GPU in the report header before comparing
results from machines with multiple GPUs.

From an SSH shell **as the user logged into the Wayland desktop**, point Chrome
at that session's socket and bus. Set `WAYLAND_DISPLAY` to the actual socket name
in `XDG_RUNTIME_DIR` (often `wayland-0`), and remove `DISPLAY` so Chrome does
not select X11:

```bash
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export WAYLAND_DISPLAY=wayland-0
export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus"
unset DISPLAY
cd packages/luxar-viewer
node scripts/render-gate/run-gate.mjs --base HEAD --cand HEAD \
  --suite perf --backends webgl,webgpu --stock --headed \
  --executable /path/to/chrome --chrome-args --disable-domain-blocking-for-3d-apis
```

`--executable` selects a Chrome binary instead of the `--channel chrome`
default; for example, use a Chrome for Testing binary installed with
`npx @puppeteer/browsers install chrome@stable`. `--chrome-args` accepts a
comma-separated list of Chrome flags either after a space or with `=`. The
`--disable-domain-blocking-for-3d-apis` flag keeps a lost WebGL context from
blocking 3D APIs for the origin and invalidating later rows. It does not
prevent the context loss itself. Omit it when reproducing an entirely
unmodified stock launch.

Performance runs still disable GPU vsync and the frame-rate limit by default,
including under `--stock`. Add `--vsync` to preserve Chrome's normal pacing.

## How a run works

1. **Builds.** Each ref is extracted with `git archive` into
   `delme/gate-builds/<sha>/`, installed from the lockfile and built with
   `vite build`, then cached by commit SHA. When a ref's Rust sources match the
   current checkout, its WASM module is copied rather than recompiled. `WORKTREE`
   builds the working tree as it is.
2. **Serving.** Each build's `dist/` is served by its own small static server
   with the checkout's `datasets/` mounted at `/datasets/`: same origin, no CORS.
3. **Driving.** System Chrome (`--channel chrome`), headless by default. On Linux the
   harness adds `--use-angle=vulkan --enable-features=WebGPU`, without
   which headless Chrome renders on SwiftShader. A page reporting a software
   renderer is refused rather than measured. The page is driven only through
   debug surfaces present on main (`scripts/render-gate/page-ops.mjs`), so the
   baseline may predate the gate.
4. **Scenes** (`scripts/render-gate/gate-scenes.json`). Seeded synthetic points,
   lines (quad and capsule) and splats in every blending mode, plus stores written
   by `scripts/render-gate/generate_gate_scenes.py` into `datasets/gate/`:
   `mixed` (all four geometry types, pickable), `env_splats` (splats reflected in a
   scene-captured environment), `partition_normal`, `glass` (`refract_data`),
   `lod_ladder` (one copy under a rotated parent) and `tiny_units_ortho`.
   `make render-gate` runs the generator with `--missing`, which writes only the
   stores not on disk yet, so a scene added after `datasets/gate` was first
   generated appears on the next run (`REGEN=1` rewrites them all). A suite case
   whose store is still missing errors with the command that writes it. Every
   exact case runs per renderer path (WebGLRenderer, native WebGPURenderer,
   WebGPURenderer forced onto WebGL2), per device scale factor (1 and 2;
   an odd 1277×719 viewport at 1.5 for two cases), per projection and per pose.
   The device scale factor comes from Playwright, not `?dpr=`, which is clamped to
   the native ratio. Exact cases load with `lodFinest` (deterministic finest
   content) unless the case sets `"liveLod": true`, as `lod_ladder` does, so LOD
   selection itself is compared; a case's own `urlParams` are appended to the
   defaults, not substituted for them.

The forced WebGL2 arm is named `webgpu-gl` in reports and `--backends`. It opens
`?renderer=webgpu&webgpuForceWebgl`; the gate checks the renderer class and
active backend before measuring so a silent fallback to a different path fails.
The arm runs with the default MSAA-off setting; enabling MSAA for a case instead
exercises the single-pass glass fallback, not the production refraction split.
It adds one capture path per case, device scale factor, projection and pose;
expect roughly 1.5× exact-suite runtime when captures dominate (three arms
instead of two).
Performance cases retain their separate WebGL and native WebGPU defaults.

## Exactness

For every view the harness captures the raw scene HDR target
(`captureHDRPixels('raw-scene-hdr')`), the visible LDR image before sRGB
encoding (`'visible-ldr'`) and, for pickable stores, the pick-ID buffer. Post
effects that vary with time or add nothing (detector noise, vignette, lens
distortion, bloom) are switched off first.

**Units.** The HDR and LDR targets are HalfFloat, so differences are measured in
half-float steps of each pixel's own value (**ULP16**). A differing pixel is
either **drift** (at most 2 ULP16: the arithmetic producing it moved) or a
**flip** (more: a discrete decision such as a discard at a Gaussian cutoff or a
coverage edge went the other way). Pick IDs admit no drift: any change is a
mismatch.

**Verdict classes.** Each commit declares one:

| class | allowed |
|---|---|
| `IDENTICAL` | nothing: 0 ULP16 in every buffer, 0 pick mismatches, equal drawn element counts |
| `ULP` | frame energy change within ±1e-5; p99.9 of the 4×4 box-filtered tile change ≤ 1.3e-4 of the brightest tile; pick NODE mismatches ≤ 3e-3; equal drawn element counts |
| `INTENDED` (per case, `INTENDED=a,b`) | any change in the named cases; reported, never failed. Each must be backed by its own targeted test. Every other case keeps the commit's class. |

**Why `ULP` is judged on light, not on pixels.** A per-pixel count cannot tell a
real error from rounding jitter. Take a line shader that reads
`projectionMatrix[1][1]` where it used to read a CPU uniform of the same value.
On ANGLE/Metal that changes how the surrounding matrix products compile, and a
dense, far-away line scene moves about one float32 ulp per vertex. That flips
2.7e-3 of the frame's pixels, yet the frame's energy moves 1e-7, exactly like a
1-ulp nudge of the uniform. A width that is really 1e-4 too large moves the
energy by 1e-4. So `ULP` compares what a viewer could see:

- the signed relative change of the frame's total energy;
- the change of each 4×4 box-filtered tile relative to the brightest tile. The
  filter cancels light moved between neighbouring pixels and keeps light added
  or removed.

Per-pixel drift, flips and p99.99 stay in the report for reading.

Pick buffers are judged on NODE identity. Where one node's elements overlap, the
winning element is a near-tie that any rounding flips. A 1-ulp nudge of the line
width changed the element at up to 35% of a dense line scene's pick pixels, and
changed the node at none.

**Pick within draw.** Every pickable case is also judged on the candidate
alone: its pick must stay inside its own draw (`pickWithinDraw` in
`exactness.mjs`). Draw and pick decide visibility in two shaders, and a
pick-only divergence changes no drawn pixel, so none of the A/B scores above can
see it. The capsule line pick that ignored the density guard's drop was one.
Each pick pixel is compared with the HDR block it samples. A pick id where the
frame draws nothing, beyond one pick pixel of edge slack, fails the view. So
does a pick that covers less than 5% of the drawn pixels, which catches a pick
shader that went blank. "Draws nothing" means the pixel equals the frame's
background. The background is the commonest value among the pixels the pick
leaves empty, not among all pixels: a close-up the draw fills with saturated
white would otherwise elect white as the background. A pick that leaves no
cell empty falls back to the whole frame, which can over-count but never
hides a stray pick. The pick readback keeps the renderer's native row order
(bottom-up through WebGL, top-down from native WebGPU), and the HDR capture is
normalised bottom-up, so the judgement aligns the two by overlap and reports
the order it used. The report's pick column shows the outside count and the
coverage. The coverage floor is a first, conservative setting; tighten it per
case once real GPUs have measured it. The source-level half of the same
contract is `tests/_conformance/pick-visibility-rules.ts`, held by
`draw-pick-parity.test.ts`.

**How the `ULP` limits were set.** They are calibrated, not guessed. Calibration
arms scale one derived quantity by (1 + ε): the point size factor, the line
width scale or the splat focal length. The real commits of the
projection-in-shader work were measured next to them. Every case covered
points, lines and splats in every blending mode, on both backends (Apple M4 Max,
2026-09-25). Worst value per view:

| arm | abs(energy change) | tile p99.9 |
|---|---|---|
| rounding level: 1 or 8 float32 ulps, the real commits | ≤ 2.2e-6 | ≤ 9.4e-5 |
| real error: ε = 1e-4 | ≥ 4.4e-6 (see below) | ≥ 1.7e-4 |

Max- and normal-blended splats at a close pose barely change energy under a
1e-4 focal error, because those modes do not add light. There the tile metric
catches the error, at ≥ 2.2e-3. The tile maximum overlaps between the two rows
of the table and is only reported. The margins are about 1.4× on the tile metric
and about 5× on energy wherever energy separates. Re-run the calibration arms
(`--cand-dist` accepts a hand-patched build) after changing the scenes or the
scorer.

A drawn-element-count difference between the builds fails a case outright (it
means LOD selection or residency diverged, which would otherwise surface as a
baffling pixel difference). The report lists the largest flip relative to the
frame's peak for review; there is no generic cutoff for it, so look at the
heatmap.

**Control arm.** The baseline is captured twice, from two page loads, and each
capture is taken twice within its page. A view whose baseline does not agree with
itself (HDR, LDR, or pick ids or pick buffer size) is **excluded**, and any exclusion makes the run **INCOMPLETE** (exit 3),
never a pass: a gate that could not see a view has not certified it.

**First-load effect (ANGLE/Metal).** On WebGL the first page load of a scene in a
fresh browser renders a few ULP16 differently from every later load (measured:
loads 2..N agree bit-for-bit, load 1 does not). Warming up with an unrelated
scene, or `--disable-gpu-program-cache`, does not remove it; WebGPU does not show
it. The harness therefore runs one discarded warm-up pass per build through the
same views before the measured arms.

## Performance

Per case and backend the harness runs R rounds (7 by default); each round loads
the baseline, the candidate and the baseline again, in an order that rotates
between rounds. Each arm records:

- **`gpuMs`**, GPU cost at a settled pose. Five repetitions of 20 back-to-back
  full-pipeline renders, each followed by a GPU sync (a 1-pixel `readPixels` on
  WebGL, `queue.onSubmittedWorkDone()` on WebGPU). The fastest repetition is the
  least-interfered estimate and is the value kept. It depends on neither vsync
  nor timer queries, which ANGLE/Metal reports unreliably.
- **`frameMs`, `frameP95Ms`, `cpuMs`, `rendersPerFrame`**: a deterministic orbit
  of 180 frames, one step per animation frame, with
  `--disable-gpu-vsync --disable-frame-rate-limit`. Motion matters: LOD
  selection, depth-sort scheduling, the density guard and dynamic clipping only
  work while the view changes, so a static camera measures almost none of the
  frame loop. Every orbit frame ends with the same GPU sync as `gpuMs`, and the
  frame is timed after it. The four figures are:
  - `frameMs`: wall time per frame, CPU work plus GPU work. The sync
    serializes the two (no CPU/GPU overlap), so this is an honest upper bound
    on a frame's cost rather than a throughput figure;
  - `frameP95Ms`: p95 of the same per-frame times;
  - `cpuMs`: script time per frame, from CDP `Performance.getMetrics`
    `ScriptDuration`. CPU cost only: `ScriptDuration` does not count the time
    spent blocked in the sync (measured on ANGLE/Vulkan with
    `perf-splats-5m-volumetric`: 2.3 ms of script in a 55 ms synced frame),
    and the WebGPU wait is asynchronous;
  - `rendersPerFrame`: `postProcessing.render` calls per frame. A frame that
    renders twice costs twice.
- **`throughputMs`**: the same animation-frame orbit with one GPU sync at the
  end. Headless WebGL on Linux ANGLE/Vulkan can still pace these frames near
  60 Hz even with the Chrome flags above. The report marks a WebGL base or
  candidate median from 16.42 to 18.17 ms as `pacing-bound`; that metric is
  excluded from the row verdict because it is not a comparable WebGL
  throughput measurement. Live ANGLE/Vulkan A/A runs reached 17.32–17.46 ms.
- **`unpacedThroughputMs`**: 180 camera steps and full-pipeline renders back
  to back, followed by one GPU sync. Each step calls `prepareFrame()` so the
  per-frame view callbacks still update LOD selection, clipping and sorting.
  This avoids the animation-frame cap on both backends. The synchronous batch
  cannot let asynchronous streaming or sort results complete between steps;
  use the animation-frame metrics to study those effects. Compare this metric
  for GPU/CPU throughput under camera motion. A baseline without `prepareFrame()`
  reports `n/a` for this metric; its other measurements remain available.
- **`wakeRenders`, `wakeBlockMs`**: waking a stopped loop the way an input
  handler does (`startAnimation()` after two idle frames), repeated nine times.
  `wakeRenders` counts renders from the wake up to and including the first
  animation frame after it (one is the minimum; a wake that also renders inside
  the handler costs two). `wakeBlockMs` is how long the call blocked its caller:
  input latency added to the handler. Chrome coarsens `performance.now()` to
  100 µs here, so `wakeBlockMs` differences within 0.2 ms are never judged (a
  0/0 or x/0 ratio would otherwise decide the verdict).

A metric fails when its point ratio `median(candidate) / median(baseline)`
exceeds `1 + floor`, and is reported as a win below the matching lower bound.
The raw `aaFloor` is the band a single no-change comparison spans: the
bootstrap 95% CI of the two baseline arms' ratio, never below 1%. The judged
`floor` widens that band for all selected perf and gating workload timing
judgements in the run (cases × eligible backends × metrics), including a
`--suite all` run. Report-only metrics do not add to that count; counters keep
their own comparison. The family is sized for the planned run, so cases that
later error still count. `report.json` records this count as `meta.timingTests`,
along with both floors and the raw per-arm samples. The candidate's own CI is
reported but does not decide,
because testing one CI edge against another CI's half-width counts the sampling
noise twice and fails unchanged builds at small round counts.
The unpaced orbit adds 30 warm-up animation frames and one 180-step render batch
per arm. A metric missing from either build reads `n/a` and does not decide the row.

Run the perf suite on the machine whose numbers you care about, with nothing else
heavy on its GPU. Every measured arm records the host's 1-minute load
average (`load1` in its sample); the report header gives each arm's median and
maximum and warns when the median exceeds half the logical CPUs
(`HIGH_LOAD_PER_CPU`), so a run that shared the machine says so. In headless Chrome with vsync off, rAF does not wait for the
GPU: without the per-frame sync an orbit frame times only the CPU submitting it
(0.1-0.3 ms against a 20-110 ms `gpuMs`), a GPU-bound change is invisible, and a
CPU stall on a resource the GPU still holds (a blocking `bufferSubData`) moves the
number by two orders of magnitude at unchanged GPU cost. So read the figures as:
`frameMs`/`frameP95Ms` and both throughput metrics include GPU completion (the
report says so under its Performance heading); `gpuMs` is GPU cost alone at a
settled pose; `cpuMs` is CPU cost alone. The sync is part of the harness, so both
arms carry it and the comparison stays like for like; a report measured before
it existed is not comparable with one measured after.

### Measured basis for these choices

These are the measurements behind the choices above, from October 2026 runs on
obsidian (RTX 3070, Chrome on ANGLE/Vulkan). They were taken with the harness of
that time, so treat them as the reasons for the design, not as current figures.

- **WebGPU sync bias.** `queue.onSubmittedWorkDone()` is a round trip through
  the GPU process that cost up to ~4 ms with nothing queued, against about
  0.2 ms for WebGL's 1-pixel `readPixels`, and every synced frame pays it.
  Asynchronous results (a finished depth sort) also land during that wait and
  trigger a second render in the same frame. Measured on WebGPU:
  `perf-splats-1m-normal`
  `frameMs` 20.6 ms against `throughputMs` 10.2 ms, `perf-splats-10m-normal`
  110.8 against 68.7 ms; `rendersPerFrame` 1.18 and 1.35 synced
  (`perf-splats-10m-normal`, `perf-partition-normal`) against 1.01 unsynced.
  On WebGL the two render counts agreed. Build against build on one backend the
  bias cancels; to compare WebGL with WebGPU, read `unpacedThroughputMs`, which
  avoids WebGL's animation-frame pacing.
- **Family-wise floor.** On an A/A run (identical builds), 0.5-1.4% of timing
  comparisons fell outside their one-comparison band, so most full runs failed
  on noise alone. Re-partitioning that run into 100 pseudo-runs of 96
  judgements, the share with a false fail fell from 39% to 6% with the
  corrected floor. The price is sensitivity: with a 10% slowdown injected into
  the candidate, the share of case/backend pairs caught fell from 81% to 77% for
  `gpuMs` and from 81% to 57% for `frameMs`. For a small effect, narrow the run
  with `--only`/`--backends` and raise `--rounds`.
- **`gpuMs` keeps the minimum of five.** On an A/A run under load (1-minute
  load about 18 on 16 CPUs), the minimum spread less between arms than the
  median did in 8 of 12 case/backend pairs, and falsely failed 1.1% of
  comparisons against the median's 1.7%. Interference that slows a whole arm
  is removed by neither statistic; the rounds' median and the A/A floor absorb
  it.

## Workload suites

A perf programme gates each commit on two things: exactness (the exact suite)
and a MEASURED improvement of a metric the commit declares. The workload suites
provide the second. Each is a key of the manifest's `suites` block and is run by
`scripts/render-gate/suites.mjs`:

| suite | what its starter cases do |
|---|---|
| `counters` | a small drag, its damping tail, then a quiet idle window (renders, buffer/texture uploads, stale frame); WebGPU idle uploads |
| `playback` | play a hidden time axis (achieved fps, renders, last timepoint shown, duplicate decodes); a slider drag over it |
| `hosted` | cold loads over the simulated hosted link (first frame, settle, requests and bytes to first frame, concurrency, parts initialised under an authored close-up opening camera) |
| `trees` | single timeline steps on a time-partitioned tree (step latency, lookups, console calls); an orbit over a LOD ladder |
| `cache` | several playback loops (duplicate decodes, pinned bytes, server requests) |

### Declaring a case

This abridged excerpt shows the idle expectations; the manifest also declares
whole-case render and upload totals and report-only damping-tail metrics.

```json
"suites": {
  "counters": {
    "defaults": { "rounds": 5, "backends": ["webgl", "webgpu"],
                  "viewport": { "width": 960, "height": 540 }, "dsf": 1,
                  "urlParams": "noBlendWarmup", "serverProfile": "local" },
    "cases": [
      { "id": "idle_after_drag_mixed", "store": "gate/mixed.luxar.zarr",
        "pose": { "position": [14, 9, 16], "target": [0, 0, 0], "up": [0, 1, 0] },
        "workload": { "kind": "drag", "px": 4, "tailMs": 3000, "idleMs": 1000 },
        "staleFrameCheck": true,
        "expectations": { "idleRenders": "zero",
                          "idleUploadBytesBuffer": "zero",
                          "idleUploadBytesTexture": "zero" },
        "metrics": [
          { "name": "idleRenders", "better": "lower", "kind": "counter" },
          { "name": "idleUploadBytesBuffer", "better": "lower", "kind": "counter" },
          { "name": "idleUploadBytesTexture", "better": "lower", "kind": "counter" } ] } ] } }
```

A case takes `store` (relative to `datasets/`) or `synthetic` (as in the exact
suite), optional `urlParams` (appended to the defaults), `backends`, `pose`,
`projection`, `heavy` and `staleFrameCheck`. A missing store makes the case an
`error` row, not a crash. `heavy: true` cases run only with `--heavy`.

Per arm the runner opens the case in a fresh context, applies the pose, settles
(skipped for a cold load), zeroes the counters, runs the workload and reads the
metric object. A metric `name` may be:

- a field the workload returns (below);
- any viewer perf counter by name (`render.count`, `gpu.uploadBytes`,
  `decode.duplicates`, ...: every counter in `__luxarDebug.getPerf().counters`
  is in the object, so a newly added counter can be declared without touching
  the harness);
- an ext counter, prefixed `ext.` (below);
- a server-side figure: `serverRequests`, `serverBytes` (dataset requests of
  the arm), `maxInflight` (the server's peak concurrent requests), and after a
  cold load `requestsToFirstFrame`, `bytesToFirstFrame`, `serialDepth`.

`expectations` on a case apply on every backend even when both builds agree;
the mixed drag case requires zero renders and uploads in its idle window.
`kind: "counter"` is judged by `judgeCounter`: when both baseline arms report
one single value, the medians are compared EXACTLY (`|delta| <= tol` passes; a
move in the `better` direction is a win, the other way a fail). A counter that
varies between baseline arms falls back to the A/A floor. `kind: "timing"` is
judged by `judgePerf` against the run-wide floor, in the declared `better`
direction. A metric an arm does not report (an older baseline has no viewer
counters) reads `n/a`: never a pass for an expected metric.

`better` defaults to `lower`, which is right for costs (renders, uploads,
decodes, requests, latencies) and wrong for throughput. `METRIC_DIRECTIONS` in
`suites.mjs` pins the direction of every metric whose meaning fixes it, and the
runner refuses (exit 2) a manifest, including a derived one passed with
`--scenes`, that declares one of them the other way. Higher is better for
`dragFrames` (the rAF callbacks that fired during a scrub drag: a freer main
thread fires more), `commitsDuringDrag`, `achievedFps`, `ticks`,
`lastTimepointShown`, `settled` and `maxInflight`. A ratio metric (`of`/`per`)
takes its numerator's direction. Declaring a new metric in the shipped manifest
means adding it to the table too (a harness test enforces it).

### Workloads

The in-page halves are self-contained functions in `page-ops.mjs`. They use only
surfaces older builds also have (`__luxarDebug.{app, camera, renderOnce,
getPerf, getSceneLoader, inputHandler, sceneDimsManager}`, `app.getCameraPose /
setCameraPose / getDimensions / setDimensionValue / awaitDimensionUpdate`,
`postProcessing.render` wrapped to count renders), and the counter APIs only
behind `?.`.

| kind | params | returns |
|---|---|---|
| `idle` | `ms` | `renders`, `frames` |
| `drag` | `px`, `tailMs`, `idleMs` | `renders` (drag + tail + idle), `tailRenders`, `tailFrames`, `tailSettled`, `tailUploadBytesBuffer`, `tailUploadBytesTexture`, `idleRenders`, `idleUploadBytesBuffer`, `idleUploadBytesTexture` |
| `playback` | `dim?`, `fps`, `durationMs` or `loops` | `ticks`, `achievedFps`, `renders`, `rendersPerTick`, `lastTimepointShown`, `wraps`, `tickLatencyP50Ms`/`P90Ms` (records only) |
| `scrub` | `dim?`, `mode: step\|drag`, `steps`, `intervalMs` | step: `stepMs` (p50), `stepP90Ms`; drag: `commitsDuringDrag`, `dragFrames` |
| `orbit` | `radius?`, `steps`, `revolutions` | `levelFlips`, `renders` |
| `zoom` | `from`, `to`, `steps` | `levelFlips`, `renders` |
| `coldLoad` | (case `pose`) | `firstFrameMs`, `ttfpMs`, `settledMs` |

Notes on method:

- `drag` uses real input (Playwright's mouse, dispatched through CDP): an
  in-page synthetic `PointerEvent` has no active pointer, and the controls'
  `setPointerCapture` throws on it. Tail counters start at mouse release;
  the tail includes intentional camera damping. The subsequent idle window
  starts after at least `tailMs` and 30 consecutive frames without a render.
  If the tail does not settle within five more seconds, the row is a harness
  error (`tailSettled=0`), rather than an idle expectation failure. The suite
  uses `noBlendWarmup`, which disables the WebGL warm-up keepers; this idle
  guard does not exercise them.
- `playback` drives the viewer's own playback
  (`inputHandler.getAnimationManager().play(dim, { targetFPS, loopMode: 'loop' })`)
  after moving the axis to its minimum; `dim` defaults to the first hidden
  dimension. Ticks come from the `playback.tick` records when the build has
  them, else from the axis value observed each animation frame.
  `lastTimepointShown` is 1 when the range maximum was ever applied. The LOD
  timelapse case first visits every discrete timepoint and waits for final LOD
  quality, then returns to the first timepoint and resets counters. Every fine
  level is resident before the clock starts: the measured window uses the
  viewer's playback clock and covers warm-cache GPU uploads and level selection.
  Cold lazy fetches during playback are not gated by this case. Gated fetch and
  decode counters catch a loss of residency during the measured window.
- `scrub` in drag mode counts the frames in which committed geometry changed,
  from a build-independent signature of every geometry node (effective
  visibility, geometry id, attribute and index `version`s, drawn count, draw
  range, and the `version` of every texture uniform: points keep positions in a
  data texture).
- `orbit`/`zoom` `levelFlips` polls each LOD group's `displayedChildIndex`
  (`getSceneLoader().getDefaultLoader().lodGroupRegistry.list()`), the same
  way on every build; the viewer's own `lod.levelSwaps` counter is separate.
- `coldLoad` runs right after navigation and forces nothing. `firstFrameMs` is
  the earliest `timeline.firstCommit`, in ms since navigation start (so it
  includes fetching the viewer); `settledMs` is when `isSettled` has held for 3
  frames. A case `pose` is applied at once and again at `sceneLoaded`, because
  loading the scene frames the camera and no URL parameter sets a pose.
  That pose still arrives after the initial load chose what to fetch, so a
  harness pose cannot gate the OPENING camera: `cold_sp64_closeup_authored`
  sets no case pose and instead authors the close-up in the store
  (`viewer_config.camera` of `sp64_closeup_authored`, the same 64 parts as
  `sp64`), which the viewer frames before any node loads.
- `staleFrameCheck: true` screenshots the page without forcing a render, then
  renders once and screenshots again. The PNGs must be byte-identical; a
  candidate arm that differs fails the row with reason `stale-frame` (a stale
  baseline is only reported).

### Ext counters

`ext-counters.mjs` is installed with `context.addInitScript`, before any page
script, and wraps browser APIs rather than viewer code, so its numbers exist on
ANY baseline build. It counts bytes and calls of WebGL `bufferData`,
`bufferSubData`, `texImage2D/3D`, `texSubImage2D/3D` and WebGPU
`GPUQueue.writeBuffer/writeTexture` (`ext.gpuUploadBytes`, `...Calls`, split
`...Buffer`/`...Texture`), main-thread `fetch` calls, resource-timing
`transferSize`/`encodedBodySize` sums and peak resources in flight,
`console.{log,info,warn,error,debug}` calls (`ext.consoleCalls`) and
`Worker.postMessage` calls. Fetches and resource timing are per realm: requests
a worker makes are not seen (the server-side figures do see them).
The upload-byte totals are not directly comparable between backends: WebGPU's
`writeBuffer` includes changed uniform groups, while WebGL `uniform*()` calls
are not counted. Compare each backend's idle window with zero, not its upload
total with the other backend's total.

### Expectations: `--expect`

A commit that claims an improvement declares it:

```json
{ "idle_after_drag_mixed": { "tailUploadBytesBuffer": "win" } }
```

After judging, an unmet expectation fails the row with reason `expectation`:
`win` needs a win verdict; `zero` a candidate median of exactly 0; `same` a pass
with equal medians (for counters); `pass` no regression (pass or win). `n/a`
never meets an expectation. A case or metric the manifest does not declare is a
harness error (exit 2). An expectation on a `heavy` case that was skipped fails
too; pass `--heavy`.
An `--expect` file adds to the case's shipped expectations. An entry that
conflicts with a shipped expectation is rejected as a harness error (exit 2).

### Server profiles

The workload suites serve both builds from servers configured by a profile in
the manifest's `serverProfiles` (the suite's `defaults.serverProfile`, or
`--server-profile` for the whole run):

- `local`: the plain server plus single-range `Range` support (206 with
  `Content-Range`, 416 when unsatisfiable, suffix `bytes=-n` included), which a
  `.zarr.zip` store needs;
- `hosted`: 100 ms latency before every response's headers, ONE shared token
  bucket at 25 Mbit/s, HTTP/2 over TLS (a self-signed certificate generated
  once into `delme/gate-certs/`; the browser gets
  `--ignore-certificate-errors`), gzip-6 transfer of static JS, MJS, CSS, WASM,
  HTML, JSON, and SVG when the browser accepts it, a strong `ETag` with
  `If-None-Match` → 304, and
  `Cache-Control: max-age=300`. Dataset byte ranges stay identity-encoded.
  Gzip level 6 is the `gzipSync` default and is slightly conservative compared
  with brotli or gzip-9 CDN responses. The roughly 665 kB raw to 185 kB gzip
  `three-webgpu` figure uses this level.

Hosted-profile results recorded before static asset compression are not
comparable with later results, including the hosted figures behind #3225's
platform policy. First-frame times change, and an earlier first frame can lower
`requestsToFirstFrame` and `serialDepth` because they count dataset requests
started before that cutoff. A/B arms within one run share the same profile.

The `cold_zip_mixed` hosted case also checks #3172's cold-start target. Run
`node scripts/render-gate/run-gate.mjs --suite hosted --only cold_zip_mixed --backends webgl,webgpu --rounds 5`
from `packages/luxar-viewer` on each acceptance machine. The WebGPU candidate's
median `firstFrameMs` must be no more than 150 ms above the WebGL candidate's
median; the report shows the baseline gap as well. This is an absolute target
in addition to each backend's A/B regression judgment. Run it on an idle host:
the identical-build A/A spread can be comparable to the target under load.
The WebGPU row fails with reason `backend-gap` if the candidate gap exceeds the
target or either first-frame median is unavailable. A baseline gap above the
target is marked as a noisy run in the report; it does not change the verdict.
The cross-backend check is skipped if either backend is not selected (for example,
`--backends webgpu`) or either backend row errored; that row already fails the run.

The exact and perf suites keep the unconfigured server, whose responses are
unchanged. Every server logs its requests (`GET /__gate/requests`, cleared by
`POST /__gate/reset`). `serialDepth` approximates the longest dependent request
chain before the first frame as the number of start WAVES: dataset requests
sorted by start, where a start at least `max(latencyMs, 20)` ms after the
previous one opens a new wave (a dependent request cannot start before its
parent's response, which takes at least the latency). It is an approximation;
give it a `tol`.

### Report

Each suite adds a table (case, backend, metric, base median, candidate median,
ratio, verdict, and any expectation) to `report.md`; `report.json` carries the
rows under `suites.<name>`. A `(report)` verdict marker identifies a diagnostic
metric excluded from the case's regression verdict.

## When a run is not a pass

- **FAIL** (exit 1): a case broke its class, element counts diverged, a page
  errored or did not settle, a perf metric regressed beyond its floor, a
  workload suite row regressed, showed a stale frame or missed an expectation,
  or a declared store is missing.
- **INCOMPLETE** (exit 3): no failure, but some views were excluded as
  nondeterministic. Fix the nondeterminism or remove the case; do not ignore it.
- exit 2: the harness itself crashed (build failure, server port in use), or
  the invocation was bad (unknown suite, profile, or expectation).

A browser that dies mid-run (a GPU-process crash, or the OOM killer on a busy
host) is relaunched, and the case it interrupted is retried once; the report
header then says how many relaunches happened. A case that kills the browser a
second time is reported as an error. On a laptop, run the gate under
`caffeinate -dims` (macOS): a machine that sleeps stalls the run without
failing it.

`report.json` is written before `report.md`. To rewrite the markdown from a
saved run without measuring again, pass
`--from-json <dir>/report.json`.
