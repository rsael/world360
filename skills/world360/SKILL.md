---
name: world360
description: Turn any prompt or 360° photo into a production-ready 8K (8192x4096) VR/3D world pack — seamless equirectangular panoramas, pixel-locked Time-of-Day relighting, calibrated 3D stereo depth maps (16-bit RG + 16-bit grayscale), 360° surface normal maps, far-only parallax fill maps, emissive glow maps, 6-face skybox cubemaps, and Radiance .hdr HDRIs.
---

# `world360` — 8K 360° VR, Skybox, Normal, Depth & HDRI Pipeline

Generate, clean, relight, and export complete **8K (`8192×4096`) seamless 360° equirectangular environment packs** for VR headsets (Quest 3, Vision Pro, PCVR), WebXR / Three.js, Blender, Unity, Unreal Engine, and Godot.

## How to Run This Skill (Agent Execution Guide)

1. **Resolve `<SKILL_DIR>`:** All scripts and assets live alongside this `SKILL.md` (`scripts/`, `assets/`, `references/`). Run commands referencing that directory.
2. **Check Python dependencies once:**
   ```bash
   python3 -c "import numpy, PIL" || pip install numpy pillow
   # Only needed if generating 3D depth & normal maps:
   python3 -c "import onnxruntime" || pip install onnxruntime
   ```
3. **Choose the user's image backend (NEVER lock to one provider):**
   - **Existing 360° image:** If the user supplies a 360° panorama (camera photo, Blender render, etc.), skip Step 1 and run Steps 2–5 directly.
   - **Agent's built-in or MCP image tool:** If your runtime already has an image generation/editing tool (or MCP server), you can use it directly — pass `assets/blank21.png` as reference for 2:1 aspect ratio, then pass its output to `scripts/seam_level.py` and the rest of the pipeline.
   - **API via `scripts/generate.mjs`:** Auto-detects whichever key is set in the environment — `OPENROUTER_API_KEY`, `GEMINI_API_KEY` / `GOOGLE_API_KEY`, or `OPENAI_API_KEY` — and accepts `--provider`, `--model`, and `--base-url` overrides for any model or OpenAI-compatible proxy. If no key and no built-in image tool are available, ask the user which provider/key or local image they want to use.

---

## Pipeline

### Step 1 — Generate the Native-8K Day Master

Pass `assets/blank21.png` (`512×256`) as `--ref` to lock an exact **2:1 equirectangular** aspect ratio. On native-8K models (e.g. Gemini Nano Banana 3 / Gemini 3 Pro Image at `--size 8K`), this outputs up to `11520×5760`, which super-samples down cleanly to tack-sharp `8192×4096`.

```bash
node <SKILL_DIR>/scripts/generate.mjs \
  --ref <SKILL_DIR>/assets/blank21.png \
  --size 8K \
  --out work/day-raw.png \
  --prompt "Ultra-sharp photorealistic 8K 360-degree equirectangular panorama photographed from eye height (1.6m) ... True seamless 360-degree equirectangular projection (exact 2:1 aspect ratio, left edge seamlessly wraps to right edge, perfectly level horizon at exact vertical center, true architectural verticals, shot on medium-format camera, tack sharp)."
```

Read `references/prompting-guide.md` before drafting prompts — in particular, **frame positively** (avoid "no bars / no furniture" negative nouns, which models often hallucinate).

### Step 2 — Seam-Level, Super-Sample & Visually Inspect

Always run `seam_level.py` with `--diag-dir` and **visually inspect all three diagnostic images** before proceeding:

```bash
python3 <SKILL_DIR>/scripts/seam_level.py \
  --in work/day-raw.png \
  --out-8k out/8k.webp \
  --out-2k out/2k.webp \
  --out-png work/day-8k.png \
  --diag-dir work/diag
```

Inspect `work/diag/`:
1. `diag-overview.jpg` — Level horizon at exact vertical center? Hero view at `u = 0.5`? Any unwanted bars, shadows, or reflections?
2. `diag-1to1.jpg` — Crisp 1:1 native detail with straight verticals?
3. `diag-seam.jpg` — Seamless 360° wrap (`seam diff < 0.5`)?

**If something needs cleanup** (e.g. window bars, floor shadows, unwanted clutter): do **not** blur it out with traditional CV inpainting. Run one targeted native-8K edit pass with `work/day-8k.png` as `--ref` (`generate.mjs` automatically converts >18 MB PNGs to crisp 8K JPEG so uploads never hit HTTP 413), then re-run `seam_level.py` and re-inspect.

### Step 3 — Pixel-Locked Relighting (Optional: Morning, Dusk, Evening, Weather)

Use the clean, seam-leveled `work/day-8k.png` as `--ref` so every building, wall, tree, and horizon pixel aligns **1:1** across lighting states:

```bash
for tod in morning dusk evening; do
  node <SKILL_DIR>/scripts/generate.mjs \
    --ref work/day-8k.png \
    --size 8K \
    --out work/${tod}-raw.png \
    --prompt "Relight this exact 360-degree equirectangular 8K photograph to <TIME_OR_MOOD>, keeping EVERY architectural element, prop, and landscape feature in the EXACT same pixel position. Replace ALL daytime sunlight and shadows with physically accurate <TIME_OR_MOOD> light sources and new shadow directions. Maintain ultra-sharp native 8K photographic clarity and seamless 360-degree wrap."

  python3 <SKILL_DIR>/scripts/seam_level.py \
    --in work/${tod}-raw.png \
    --out-8k out/${tod}-8k.webp \
    --out-2k out/${tod}-2k.webp
done
```

> **Tip (True Night / Shadow Reversal):** If the Day master has a high-contrast direct sunbeam across a wall or floor, image-edit models will sometimes echo that diagonal shadow line in a Night pass. Neutralize (delight) the bright sunbeam patches and pre-grade the new night light direction (e.g. warm stove/lamp falloff + cool dark night ambient) on a temporary 4K guide image first, then run **one direct native-8K pass** from that guide — never chain 2–3 generative passes, which softens micro-detail.

If a relit pass is softer than Day, transfer crisp 8K surface micro-detail safely (auto-protecting sky and newly glowing night lights):

```bash
python3 <SKILL_DIR>/scripts/sharpen_tod.py \
  --day out/8k.webp --tod out/dusk-8k.webp \
  --out out/dusk-8k.webp --out-2k out/dusk-2k.webp \
  --life out/life.png --strength 0.85
```

### Step 4 — 3D Stereo Depth, Surface Normals & Occlusion Fill

Choose **Option A (Native-8K Generative Maps — highest fidelity)** when using a native-8K image-edit model (e.g. Nano Banana 3 / Gemini 3 Pro Image), or **Option B (Free Local Offline ONNX)** when you want zero extra API calls:

#### Option A — Native-8K Pixel-Locked Depth, Normals & Generative Fill (Recommended)

Generates full **`8192×4096`** pixel-locked maps directly from `work/day-8k.png` — preserving sub-pixel foliage, architectural bevels, and true unobstructed 360° outdoor continuation behind window frames/walls (followed by `seam_level.py` on each output):

1. **Native-8K Metric Inverse-Depth (`depth-8k.webp`):**
   ```bash
   node <SKILL_DIR>/scripts/generate.mjs --ref work/day-8k.png --size 8K --out work/depth-raw.png \
     --prompt "Generate an exact, pixel-aligned, ultra-sharp native 8K 360-degree equirectangular metric inverse-depth map (pure grayscale, zero color, zero lighting/shading texture) of this exact photograph. Strict physical inverse-distance convention (1/distance): PURE WHITE (#FFFFFF) = closest foreground; LIGHT-TO-MEDIUM GRAY = mid-room architecture; DARK GRAY = layered distant outdoor landscape; PURE BLACK (#000000) = infinite sky. Razor-sharp 8K silhouettes aligned 1:1 with every edge in the input, exact 2:1 seamless 360-degree equirectangular wrap."
   python3 <SKILL_DIR>/scripts/seam_level.py --in work/depth-raw.png --out-8k out/depth-8k.webp --out-2k out/depth-2k.webp
   ```
2. **Native-8K Tangent-Space Surface Normals (`normal-8k.webp`):**
   ```bash
   node <SKILL_DIR>/scripts/generate.mjs --ref work/day-8k.png --size 8K --out work/normal-raw.png \
     --prompt "Generate an exact, pixel-aligned, ultra-sharp native 8K 360-degree equirectangular tangent-space surface normal map (OpenGL RGB encoding: R=X right red/pink vs left cyan, G=Y up green vs down magenta, B=Z camera-facing lavender #8080FF) of this exact photograph. Accurate 3D orientations across both interior architecture/props and outdoor terrain/foliage, with flat #8080FF strictly on open sky. Zero lighting or color albedo, exact 2:1 seamless 360-degree wrap."
   python3 <SKILL_DIR>/scripts/seam_level.py --in work/normal-raw.png --out-8k out/normal-8k.webp --out-2k out/normal-2k.webp
   ```
3. **Native-8K Generative Occlusion Fill Plate (`fill-8k.webp`):**
   For windowed interiors or foreground-occluded scenes, erase the foreground shell completely so leaning sideways in 6DoF reveals real 8K outdoor continuation instead of smeared pixels:
   ```bash
   node <SKILL_DIR>/scripts/generate.mjs --ref work/day-8k.png --size 8K --out work/fill-raw.png \
     --prompt "Create an exact pixel-aligned 8K 360-degree equirectangular outdoor background continuation (occlusion fill plate) by completely erasing the entire foreground room/cabin interior and seamlessly extending the outdoor landscape outward in every direction. Keep every outdoor element currently visible through the window in the EXACT same pixel positions and lighting, naturally continuing sky, terrain, and foliage behind where the walls stood. Ultra-sharp native 8K photography, seamless 360-degree wrap."
   python3 <SKILL_DIR>/scripts/seam_level.py --in work/fill-raw.png --out-8k out/fill-8k.webp --out-2k out/fill-2k.webp
   ```
4. **Sharp 3D Regularization (`planarize_depth.py`) & Seamless VR Compositing:**
   Raw depth maps carry `±2–6 cm` wood-grain/shading ripples on flat walls that bend straight vertical planks and window sills into waves during 6DoF head translation in browser or VR, while an unconstrained global planar blur smears foreground silhouettes and flattens stereo 3D. Run the **Depth-Stratified Normal-Guided 3D Plane Filter** (`--mode hybrid`, default) to fit wide-window 3D flat planes (`1/r = a · d`) to every wall, floor, ceiling, and window frame (`< 0.5 mm` wobble) while stopping across depth strata so foreground furniture, lanterns, and doorways keep razor-sharp 3D stereo silhouettes:
   ```bash
   python3 <SKILL_DIR>/scripts/planarize_depth.py \
     --in out/depth.png --normal out/normal-8k.webp --out out/depth.png
   ```
   **VR Shader & Quality Rules (critical for consistent 8K WebXR headsets):**
   - **Never enable mipmaps (`generateMipmaps = false; minFilter = THREE.LinearFilter`)** on equirectangular textures sampled via `fract(atan(...) / 2π)` in the fragment shader — otherwise `dFdx(u) = ±1` along the `u = 0/1` meridian selects the 1×1 mip level and creates a sharp vertical seam in VR.
   - **Always ship and load `fill-8k.webp` (`8192×4096`) progressively after `fill.webp` (`2048×1024`)** on the back layer of any 2-layer 6DoF cutout (windowed loft, cabin, terrace) — serving only a 2K fill behind an 8K foreground drops the entire outdoor view to 1/16th pixel density. For multi-time-of-day windowed scenes, composite the exact native-8K TOD exterior inside the visible glass into `fill-8k.webp` so every time of day stays 100% native 8K.
   - **Keep window cutout masks razor-sharp at 90° corners:** never apply morphological erosion or Gaussian blur to rectangular window/mullion SDF masks (it rounds corners into circles). Use analytic SDFs or unblurred high-res Euclidean SDFs (`fwidth()`-antialiased), **inpaint the window hole smoothly from the 3D window-wall plane** in `depth.png`, and keep **`depthWrite: true` on standalone front shells**.
   - **Fade ONLY radial cliff triangles on open outdoor depth meshes:** compute `float rad = abs(dot(normalize(cross(dFdx(vDir), dFdy(vDir))), d));` gated by vertex stretch (`smoothstep(0.10, 0.35, vStretch) * (1.0 - smoothstep(0.04, 0.16, rad))`) so intact foreground walls/balustrades and intact backgrounds (sea, beach, foliage) stay 100% solid 8K while only stretched rubber-sheet cliff faces reveal `fill-8k.webp`.

#### Option B — Free Local Offline Pipeline (ONNX Depth Anything V2 + Pull-Push Fill)

1. **(Recommended for windowed interiors or sky masks)** Generate a fast 2K flat semantic mask:
   ```bash
   node <SKILL_DIR>/scripts/generate.mjs \
     --ref work/day-8k.png --size 2K --out work/seg-raw.png \
     --prompt "Create an exact pixel-aligned flat semantic segmentation mask of this 360-degree equirectangular panorama using ONLY three pure solid flat RGB colors with sharp crisp boundaries and zero shading: PURE RED (#FF0000) for all outdoor sky; PURE BLUE (#0000FF) for all distant outdoor views through windows (skyline, mountains, water); PURE BLACK (#000000) for everything inside the room/foreground."
   ```
2. **Generate calibrated 3D metric depth + 16-bit grayscale depth + 360° surface normals + sky mask:**
   ```bash
   # Add --lock-exterior for high-rise windows; omit or keep landscape depth for nearby trees/cliffs
   python3 <SKILL_DIR>/scripts/depth_360.py \
     --in work/day-8k.png \
     --out out/depth.png \
     --gray-out out/depth-gray.png \
     --normal-out out/normal.png --normal-space tangent \
     --seg work/seg-raw.png \
     --life-out out/life.png --eye 1.6 \
     --cache work/depth-raw.npy --diag work/diag-depth.png
   ```
   **Inspect `work/diag-depth.png` and `out/normal.png`!** See `references/depth-pitfalls.md` for fixing doorway depth cliffs (`--smooth-box x0,y0,x1,y1`) or angled building facades (`--plane-box x0,y0,x1,y1`).
3. **Generate far-only parallax fill maps** (prevents foreground smear when leaning sideways in VR):
   ```bash
   python3 <SKILL_DIR>/scripts/fill_360.py --in out/2k.webp --depth out/depth.png --out out/fill.webp
   ```

### Step 5 — Export Skybox Cubemap, Radiance `.hdr` HDRI, Emissive Glow & Split-Map Viewer

```bash
# Emissive glow mask for Dusk/Evening (isolates lit windows/lamps, masked off sky)
python3 <SKILL_DIR>/scripts/export_formats.py \
  --in out/evening-8k.webp --day out/8k.webp --life out/life.png \
  --glow-out out/evening-glow.png

# Skybox cubemap (6 faces) + Radiance .hdr HDRI + interactive 360° split-map browser viewer
python3 <SKILL_DIR>/scripts/export_formats.py \
  --in out/8k.webp \
  --skybox-dir out/skybox --face-size 2048 --face-fmt webp \
  --hdr out/env.hdr --hdr-width 4096 --peak 16.0 \
  --viewer out/viewer.html \
  --viewer-maps "Day=out/8k.webp,Evening=out/evening-8k.webp,Depth=out/depth-gray.png,Normals=out/normal.png,Glow=out/evening-glow.png"
```

The generated `viewer.html` supports **Single Map**, a draggable **2-Way Split Curtain** (`Day | Evening`, `Day | Normals`, etc.), and an **All Maps** multi-band split view across the live 360° orbit viewport.

## Output Pack Summary

| File | Resolution / Format | Use |
|---|---|---|
| `8k.webp` / `2k.webp` | `8192×4096` / `2048×1024` sRGB | Seamless 360° equirectangular hero & instant-boot preview |
| `{morning,dusk,evening}-8k.webp` | `8192×4096` sRGB | Pixel-locked Time-of-Day / mood relights |
| `depth.png` | `1024×512` 16-bit RG inverse-depth | WebXR / VR stereo relief (`r = 1 / ((R*256+G)/45874.5)`) |
| `depth-gray.png` | `1024×512` 16-bit grayscale | Blender Displace, Unity, Unreal, ComfyUI |
| `normal.png` | `1024×512` RGB normal map | Tangent-space or world-space 360° surface normals |
| `fill.webp` | `2048×1024` far-only pull-push | Watertight VR head-lean occlusion fill (zero smear) |
| `life.png` | `1024×512` RGB mask | Animated sky/cloud mask (`R` channel strictly above horizon) |
| `evening-glow.png` | `2048×1024` RGB emissive | Night windows/lamps emission & bloom map |
| `skybox/{px,nx,py,ny,pz,nz}.webp` | `2048×2048` × 6 | Three.js `CubeTextureLoader`, Unity, Unreal, Godot |
| `env.hdr` | `4096×2048` 32-bit RGBE `.hdr` | Blender, Three.js `RGBELoader`, Unity/Unreal IBL lighting |
| `viewer.html` | Single-file HTML | Instant drag-to-orbit browser preview |
