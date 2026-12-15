# gribx Promo Film & Demo GIF Pipeline

Reproducible, zero-npm cinema pipeline generating `docs/assets/gribx-promo.mp4` (`1920×1080`, 60 fps H.264 + AAC) and `docs/assets/gribx-demo.gif` (`1024×576`, 20 fps direct 128-color palette) using headless Google Chrome CDP, Node.js `v26+`, Python 3 stdlib, and `ffmpeg`.

## Files

- `scene.html`: Deterministic `1920×1080` beat-locked Canvas2D motion-graphics engine (`128 BPM`, 14 bars = `26.25 s`, sub-frame motion blur, film grain, light/dark architectural plates, 3D wireframe Earth, 2D DWT subband pyramid, and rewind loop bookends). Open directly in any browser for interactive scrubbing (`Space`, `←`/`→`, `[`/`]`, `?t=12.5`).
- `gen_audio.py`: Pure Python 3 stdlib `48 kHz` stereo 128 BPM electronic soundtrack and SFX generator locked to the exact visual beat grid.
- `render.mjs`: Headless Chrome CDP controller piping lossless PNG frames to `ffmpeg` (`--stills`, `--gif-only`, `--mp4-only`, or full export).

## Scene Plates (128 BPM · 14 Bars = 26.25 s · Evergreen)

| Plate | Time | Theme | Focus |
| :--- | :--- | :--- | :--- |
| 1. Open | `0.00–3.75 s` | Obsidian | Crop-mark bookend, glowing wavefront ignition, `GribX` emblem & core spec cards (`<3 MiB` wheel & `.zip`/`.tar`/`.gz`/`.zst` archives, `GribWriter` + `GribCatalog` + CF-1.8 CRS, `38.3×` speedup & Linux `MADV_WILLNEED`) |
| 2. Legacy | `3.75–7.50 s` | Bone Paper | Legacy stack failure audit, red `C DEPS`/`.IDX LOCK`/`99.85 s` stamps & cyan diagonal cut |
| 3. Scan | `7.50–11.25 s` | Obsidian | Rotating 3D wireframe Earth (`O320`/`HEALPix`/`Radar 3.120`/`Icosahedral`/`LAM`) & live zero-copy `mmap` hex scanner (`MADV_WILLNEED` + wavefront `MADV_DONTNEED`) |
| 4. Codecs | `11.25–15.00 s` | Bone Paper | 2D 5/3 DWT wavelet pyramid & `GribWriter` streaming + multi-message templates across full GRIB1/GRIB2 codecs (`5.0–5.61`, `5.40` J2K, `5.53` Bi-Fourier, `5.50000` `spectral_ieee`, up to 64-bit) |
| 5. Jump | `15.00–18.75 s` | Obsidian | `GribJump` `23.96×` Section 7 ray slicing, `ByteRangeSource` + remote bitmap jump (`JumpInfo`/`JumpStats`), Arrow C Data Interface & `GribIndex.from_chunks` `−100%` heap spike kill |
| 6. Scale | `18.75–22.50 s` | Bone → Obsidian | `3.63 GiB` wall-clock benchmark (`99.85 s` vs `2.61 s`) + kinetic **`38.3×`** typographic climax & core spec slabs (`<3 MiB` wheel, `29.3 MiB` lazy RSS) |
| 7. Ecosystem | `22.50–24.375 s` | Obsidian ↔ Bone | 4-beat rapid cards: `GribWriter` streaming & transparent `.zip`/`.tar`/`.grib.gz`/`.grib.zst` archive I/O, opt-in SQLite `GribCatalog` & CF-1.8 `grid_mapping` + WKT2 CRS, dynamic OS/cgroup/HPC resource planner & `GribJump` + `ByteRangeSource`, and 15 pure-Rust CLI subcommands (`info`, `catalog`, `nearest`, `count`, `set`, `get-data`, `stats`, `to-netcdf`, `validate`, `filter`, `repack`, `compare`, `ls`, `dump`, `copy`) |
| 8. Bookend | `24.375–26.25 s` | Obsidian | High-speed reverse flash collapse back into Frame 0 crop-marks & `GribX` emblem (`pip install gribx` · `Apache-2.0`) |

## Reproduce

```sh
export PYTHONDONTWRITEBYTECODE=1
export GRIBX_PROMO_TMP=/tmp/gribx-promo

python3 -B tools/promo/gen_audio.py --out "$GRIBX_PROMO_TMP/bgm.wav"
node tools/promo/render.mjs --stills
node tools/promo/render.mjs
```
