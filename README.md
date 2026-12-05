# osvcut

**Lets an AI agent see, plan and cut raw DJI Osmo 360 `.OSV` footage.** A scriptable pipeline that reads the camera's undocumented file, stitches the two fisheye lenses on the GPU, levels the horizon from the IMU, and exposes the footage to agents over MCP. People can use the same pipeline from a browser studio.

> Status: research prototype, under active development. Tested on Windows + NVIDIA GPU (RTX 4070 Ti).

![The osvcut studio: a raw .OSV clip stitched live in the browser, with the motion timeline, suggested segments and a minimap of the full panorama](docs/img/studio.jpg)

## Why

I had eight hours of 360° trip footage and wanted Claude Code to edit it. It couldn't, for three reasons:

1. **The file.** `.OSV` is undocumented: two HEVC fisheye streams, audio, and a protobuf metadata track holding the lens calibration and per-frame camera attitude.
2. **The stitch.** The two lenses have to be joined into one sphere, and the seam between them is where 360 footage usually looks bad.
3. **The view.** A model can't watch a 360° video. It needs a representation it can reason over, with times and directions it can refer back to.

![Two frames of a clip_overview contact sheet: levelled 360° panoramas with yaw ticks along the top, the time in red, and the lens seam drawn as a thin red line](docs/img/contact_sheet.jpg)

*What the agent sees instead of video: part of a `clip_overview` contact sheet. Yaw ticks let it name a direction; the red line is the lens seam, so it can keep subjects off it.*

DJI Studio and plug-ins such as OpenOSV are GUI-first. osvcut is a plain-file pipeline instead (OSV in, a JSON spec, MP4 out), so an agent can drive every step.

![One 360° frame rendered through three virtual cameras: a 16:9 wide shot, a 9:16 vertical shot and a little planet](docs/img/reframe.jpg)

*One frame, three cameras. Each is a direction, a field of view and an aspect ratio in the JSON spec; bystanders are blurred.*

## Highlights

| | |
|---|---|
| **Seam quality** | Optical-flow seam: lens disagreement (CD) **0.025**, vs. 0.045 for the best min-difference cut and 0.064 for a feathered blend. Better than the cut on 89/100 frames (p = 3.6e-17) |
| **Biggest single fix** | The calibration-to-stream scale is `W/3840`, not `digital_focal_length/fx` as in public format docs. The latter is 1.3–1.6 % too large and misregisters the lenses by ~2.8°. Fixing it halved seam error for every method ([E29](docs/RESEARCH_LOG.md)) |
| **Honest caveat** | In a blind study the flow seam and the cut were indistinguishable on 32 of 33 still pairs; both clearly beat feathering ([E58](docs/RESEARCH_LOG.md)). A video round is collecting votes (E59) |
| **Speed** | 10 s preview 39.8 s → 10.9 s; 1080p reframed export 14.6 → 35.7 fps (vs. osvcut's own first working version, same GPU) |
| **Real data** | Developed and measured on 239 clips, 432 GB, 8.1 h of footage. 62 logged experiments, negative results included |

![The same frame at the lens seam rendered three ways: the feathered blend doubles the railing post and the palm trees behind it; the min-difference cut and the flow seam are both clean](docs/img/seam_compare.jpg)

*One frame, a 24°-wide strip across the lens seam, three methods. A near railing in front of a far background is the hard case: feathering ghosts it, while the cut and the flow seam hold up. On a still like this the last two look alike, which is what the blind study found.*

![Across-seam disparity before and after the stream-scale fix: the old scale offsets the two lenses by 2.3–3.6° all around the seam ring; with W/3840 the offset is near zero](docs/img/scale_fix.png)

## How it works

```
.OSV ──► format layer ──────────► GPU render pipeline (overlapping threads) ──► MP4
         ISO-BMFF demux            NVDEC decode → seam (flow + DP cut)            reframed / 360
         schema-free protobuf      → render (PyTorch) → NVENC encode
         lens (Kannala-Brandt)     driven by one JSON spec per edit
         + IMU attitude                         ▲
                                                │ agent writes the spec
   agent ◄── levelled contact sheets, ──────────┘
   (MCP)     views at any time × direction,
             transcripts, motion curve
```

![A raw .OSV frame, two fisheye images side by side, and the same frame stitched and levelled into one equirectangular panorama](docs/img/pipeline.jpg)

*Input and output of the stitch for one frame (bystanders blurred).*

- **Format.** OSV is ordinary ISO-BMFF; ffmpeg reads it directly. `djmd.py` is a schema-free protobuf decoder for the metadata track.
- **Stitch.** Calibrated dual-fisheye → equirect on the GPU. Both lenses are half-aligned with optical flow, then joined along a minimum-disagreement closed path (DP), with exposure matched per direction in linear light.
- **Level.** Horizon from the IMU alone. The IMU → body axis map was found empirically by rendering all 24 signed axis permutations.
- **Agent view.** Instead of video, the agent gets levelled panorama contact sheets with yaw ticks, rendered views at any time and direction, the speech transcript and the camera motion curve. Every edit it proposes is tied to an exact time and direction.

## Use it from an AI assistant (MCP)

`mcp_server.py` exposes the studio to MCP clients (Claude Code, Claude Desktop, …). It has no dependencies beyond the standard library:

```bash
claude mcp add osvcut -- python /path/to/osvcut/mcp_server.py
```

If the studio is not running, the first tool call starts it (detached, it outlives the MCP server). Environment:
`OSVCUT_URL` (default `http://127.0.0.1:8360`), `OSVCUT_ROOTS` (library folders, `;`-separated, default `E:\Videos`),
`OSVCUT_PYTHON` (interpreter for the studio, needs torch; default the MCP server's), `OSVCUT_AUTOSTART=0` to turn it off.

| Tool | What the assistant gets |
|---|---|
| `list_clips` | search the library (event, file, date, duration, mode), with a summary: total footage, clips and duration per day, clips without audio / transcript / under 2 s |
| `search_speech` | find clips and times by what is said (batch Whisper transcripts) |
| `transcribe` | transcribe the clips that have none yet (by ids or query); talk segments, captions and speech search need it |
| `clip_overview` | levelled 360 contact sheet (image) + transcript + camera motion + suggested segments |
| `look` | a rendered view at any time and direction (or a little-planet overview), so the assistant can look around |
| `holder_keys` / `track_subject` | keyframes on the selfie-stick holder / follow a person from (t0, yaw, pitch) |
| `plan_edit` | a reviewable edit plan in seconds, no rendering: cuts in capture order, coverage per day and part of day vs. footage share, warnings (missing transcripts, skipped clips) and a `cuts` JSON for `render_sequence` |
| `auto_edit` | plan + render in one background job (returns at once); `coverage="even"` spreads cuts over the whole footage timeline, `"highlights"` takes the best segments; optional `music_path`, `transcribe_missing` |
| `directed_edit` | render a shot list from whoever understood the footage (a person, or the agent itself): see *Features* below |
| `render_cut` / `render_sequence` | export one cut / several cuts joined (aspect, fps, speed; `render_sequence` takes `plan_edit` cuts with their captions) |
| `job_status` | progress, stage (transcribing / planning / running) and output; plan and auto-edit jobs list their cuts and warnings |

## Quick start

Requirements: Python 3.10+, ffmpeg/ffprobe (with `h264_nvenc`) on PATH, and an NVIDIA GPU.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126   # CUDA build of PyTorch
pip install numpy opencv-python scipy
pip install numba faster-whisper    # optional: ≈50× faster seam path search (identical results); speech transcripts
```

Optional face model for the one-click edit (talk shots fall back to the IMU guess without it):

```bash
curl -L -o models/face_detection_yunet_2023mar.onnx https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
```

```bash
# studio: library + 360 viewer + render queue
python server.py 8360 "E:\Videos"
# open http://localhost:8360/viewer/

# render from a JSON spec
python osvcut.py my_cut.json

# unit tests (no footage or GPU needed; also run in CI)
python tests/test_core.py
```

Example spec:

```json
{
  "src": "E:/Videos/clip/CAM_20251127120236_0033_D.OSV",
  "in": 36, "out": 49.2,
  "proj": "flat", "size": [1920, 1080], "fps": 50,
  "seam": "flow", "stabilize": "level",
  "keys": [
    {"t": 0,   "yaw": 165, "pitch": 8,   "fov": 70},
    {"t": 4,   "yaw": 10,  "pitch": -15, "fov": 105}
  ],
  "dst": "out.mp4"
}
```

`proj`: `flat` | `equirect` · `seam`: `flow` (default) | `smart` | `legacy` · `stabilize`: `level` | `lock` | `none`

Optional: `spherical` (with `proj: equirect`: tag the MP4 as 360 video for YouTube / VR players), `speed` (0.25–4; slow motion uses every source frame), `cq` (quality), `seam_async` (default true), `keys[].dist` (0 rectilinear … 1 little planet), `keys[].ease` (`linear`). `nadir_patch` (degrees: cover the hand / stick below the camera), `grade` (`exposure` EV, `contrast`, `saturation`, `temperature`; same maths as the studio preview). `freeze` (`{at, dur, turn}`: freeze orbit), `slow` (`{from, to, speed}`: local slow motion, audio time-stretched), `title` (`{text, subtitle, seconds}`: centred title card with fades), `captions` (`[{start, end, text}]` in source seconds, e.g. from the transcript) with `captions_mode` `burn` (libass) or `soft` (mov_text track + .srt).

## Results

### Seam quality (100 frames from 20 clips, fixed seed, paired sign tests)

| Method | Contribution disagreement ↓ | CD, parallax-heavy ↓ | Edge dev. ↓ | Exposure step ↓ | Flicker vs. no-seam ref. |
|---|---|---|---|---|---|
| Feathered crossfade | 0.064 | 0.094 | 0.229 | 0.017 | −0.211 (blur) |
| Min-difference DP cut | 0.045 | 0.068 | **0.029** | 0.011 | −0.033 |
| **osvcut flow seam** | **0.025** | **0.036** | 0.034 (n.s.) | **0.009** | −0.014 |

![Lens disagreement per seam bin against parallax: the cut rises from 0.014 to 0.077, the flow seam stays at or below 0.040](docs/img/cd_parallax.png)

The flow seam's advantage grows with parallax (CD ratio to the cut 0.76 → 0.42 from zero to ~0.9°). The cut keeps slightly crisper edges; in the blind study (E58) neither difference was visible in stills.

![Five more frames at the lens seam, each rendered with a feathered blend, a min-difference cut and the flow seam: arcade cabinets, floor tiles, pines against a wall, tree trunks, traffic cones at night](docs/img/seam_gallery.jpg)

*Five more seam crops from five clips (24° field of view each). Feathering doubles signs, tile lines and trunks. The cut removes the ghost but can leave a break (the “CHRONO” sign, the pine); the flow seam aligns the two lenses before joining them.*

### Speed (RTX 4070 Ti; "before" is osvcut's own first working version)

| | Before | Now | How |
|---|---|---|---|
| 10 s preview, 2880×1440 | 39.8 s | 10.9 s | decode/encode threads, seam analysis in a worker ≤ 1 frame behind, single-lens fast path (E17, E31, E49) |
| 1080p reframed export | 14.6 fps | 35.7 fps | Numba DP path, one flow pass instead of two (E31, E48) |
| Seam path search | 18 ms | 0.32 ms | Numba kernel with identical tie-breaking (E31) |
| Open a new clip in the studio | 66 s | 20 s | staged live proxies (E56) |

No same-machine comparison with DJI Studio exists yet; the tooling is ready and waiting for DJI Studio exports of the same clips (E61, [`docs/DJI_STUDIO_COMPARISON.md`](docs/DJI_STUDIO_COMPARISON.md)).

Full protocol, negative results and every number: [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md) (E1–E62), [`REPORT.md`](REPORT.md) (Chinese), [`paper/`](paper/) (arXiv draft).

## Features

| Area | Status |
|---|---|
| OSV parsing | ffmpeg reads OSV directly (2 × HEVC Main10 fisheye + AAC + `djmd` protobuf). `djmd.py` is a schema-free protobuf decoder: lens calibration (Kannala-Brandt 5), extrinsics, per-frame IMU attitude |
| Stitching | Calibrated dual-fisheye → equirect on the GPU (PyTorch). 4K (1920²/lens) and 8K (3840²/lens) modes. Stream scale `W/3840` (`stitch.lens_scale`, E29) |
| Seam engine (`seam.py`) | Lens-validity masks (image circle + body/handle occlusion arc + frame edges), per-azimuth exposure/colour compensation in linear light, **both lenses half-aligned with optical flow and a ±0.75° morph along a minimum-disagreement closed path** (default) or min-difference DP seam; single-lens fast path outside the seam band |
| Stabilisation | Horizon levelling from the IMU (empirically derived IMU→body axis map) + smoothed heading |
| Reframing | Virtual camera keyframes (yaw / pitch / fov, smoothstep easing) → 16:9 / 9:16 / 1:1 MP4 via NVENC |
| Studio (`server.py` + `viewer/`) | Library of every OSV under a folder with stitched, levelled panorama thumbnails; one-click preview generation (3 quality presets) with progress; WebGL2 360 viewer (perspective / wide / little-planet / crystal-ball), minimap with view footprint, horizon grid, seam-inspection overlay, A/B seam comparison |
| Live preview | Opening any clip auto-builds a dual-fisheye proxy (GPU decode/scale, ~4× real time) plus a rig JSON (lens model, usable radii, exposure balance, 15 Hz levelling quaternions); the WebGL shader stitches and levels it in real time, including the flow morph (5 Hz per-azimuth displacement track in the rig; `B` toggles morph / cut). Exports use the full flow seam |
| Timeline | IMU motion curve, shake markers, speech segments (faster-whisper transcript, clickable), seam-difficulty band (lens-to-lens parallax), keyframes, in/out points (`I` / `O`), undo / redo (`Ctrl+Z` / `Ctrl+Y`) |
| Stills | `P` in the studio: the current moment and view rendered server-side with the full flow seam at 3840 px on the long side (aspect, grade and nadir patch as set), ~2.3 s per 4K still; also `GET /api/clip/<id>/view` |
| Subject follow | Shift+drag a box around a person → the view is re-centred on the subject every frame by a slowly updated template (NCC) follower → dense linear keyframes, previewed live and exportable. Label-free forward-backward error 0.17° median (E62); the older OpenCV MIL tracker remains as a fallback |
| Export | Keyframed yaw / pitch / fov / distortion (little planet etc.) to 16:9 / 9:16 / 1:1 / 4:5 / 2.39:1 MP4, slow motion / fast forward (optical-flow frame interpolation below the source frame rate, `interp.py`, E60), multi-clip sequences with transitions (fade / fade-to-black / wipe / circle) and background music, burned-in or soft captions from the transcript, colour grade (identical in the live preview), freeze orbit ("bullet time"), local slow motion of a moment, nadir patch over the hand / stick, or a full levelled 360 MP4 with spherical metadata (YouTube / VR; 4K H.264 or 8K HEVC), also as a batch per library group |
| One-click edit | Picks talk segments (whole sentences, framed on whoever is speaking: OpenCV YuNet faces around the IMU guess of the selfie-stick holder, the speaker picked by mouth-vs-eye motion with hysteresis, captioned) and steady scenery aimed at the most detailed / lit direction with one eased move each (pan / push / pull / tilt-up, never twice in a row); hard cuts, whip pans where the day changes, little-planet opener and ending, fade to black; optional music with beat-snapped cuts (`autoedit.py`, `director.py`, rules in [`docs/剪辑规则.md`](docs/剪辑规则.md)) |
| Directed edit | `directed_edit` (MCP) takes a shot list (clip, in / out, talk or scenery, the subject's direction, an optional move and chapter). The tool does the craft: speaker tracking seeded on the named person, one move per shot, captions, whip pans between chapters, little-planet open / close, and seam avoidance: the lens seam is computed per frame from the IMU, drawn red in `clip_overview`, and every shot is turned up to 12–30° to keep it out of frame unless the subject is on it |
| Metrics | `tools_flicker.py`: seam flicker vs. a single-lens no-seam reference; `seamdiag.py`: per-azimuth misalignment and exposure ratio along the seam; `tools_scale_check.py`, `tools_ring_disparity.py`: stream-scale check and wide-search across-seam disparity; `blindtest.py`: blind pairwise study |

## Files

**Core**

| File | Purpose |
|---|---|
| `djmd.py` | Generic protobuf decoder for DJI `djmd` metadata tracks |
| `stitch.py` | Calibration loader, rotation helpers, stream scale |
| `seam.py` | Seam engine: masks, exposure compensation, DP seam, optical-flow morphing |
| `gpuflow.py` | GPU pyramidal Lucas-Kanade flow for seam strips (optional alternative to Farneback, E25) |
| `osvcut.py` | Renderer: spec → MP4 |
| `spherical.py` | 360 metadata for equirect exports |
| `interp.py` | Optical-flow frame interpolation for slow motion |
| `sequence.py` | Multi-clip sequence render + lossless concat |

**Studio and agent interface**

| File | Purpose |
|---|---|
| `library.py`, `server.py`, `serve.py` | Library index, thumbnails, job queue, HTTP API |
| `viewer/index.html`, `viewer/review.html` | Browser studio (single file, WebGL2) and review page |
| `proxy.py` | Dual-fisheye proxy + rig JSON for live browser stitching |
| `mcp_server.py`, `look.py`, `sheet.py` | MCP server for AI assistants; single views and AI-readable panorama contact sheets |
| `analysis.py`, `track.py` | Motion curve + transcripts (cached); subject follow → camera keyframes |
| `autoedit.py`, `director.py`, `beats.py` | One-click and directed edits, beat-snapped cuts |
| `review.py`, `textnorm.py` | Review sheets for the author to tick what matters; transcript search normalisation |

**Research and evaluation**

| File | Purpose |
|---|---|
| `eval_*.py`, `analyze_bench.py`, `compare_seam.py`, `blindtest.py` | Seam benchmarks and the blind study |
| `bezel.py`, `seamdiag.py`, `tools_*.py` | Diagnostics behind individual experiments in the research log |
| `dji_compare.py` | Same-footage comparison with DJI Studio exports |
| `tests/test_core.py` | Unit tests (no footage needed), run by GitHub Actions |
| `docs/RESEARCH_LOG.md` | Experiment log E1–E62: question, method, data, result, conclusion, how to reproduce |
| `paper/` | arXiv draft with its data and checks |
| `REPORT.md`, `docs/使用指南.md` | Research notes and studio user guide (Chinese) |

## Acknowledgements

Format knowledge cross-checked against the documentation of [OpenOSV](https://github.com/Kemerd/OpenOSV) (Apache-2.0). No OpenOSV code is included. Face detection uses the [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) model from opencv_zoo (MIT), downloaded separately.

## Licence

Apache-2.0
