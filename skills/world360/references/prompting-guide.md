# 8K 360° Prompting & Cleanup Guide

Practical rules for generating crisp, distortion-free 8K (`11520×5760` → `8192×4096`) 360° equirectangular worlds.

## 1. Lock the 2:1 Equirectangular Aspect Ratio
- Pass `assets/blank21.png` (`512×256`) as `--ref` on the initial generation. Without a 2:1 reference, image models drift toward 16:9 or 3:2, which breaks spherical projection and creates polar pinching.
- Explicitly state in the prompt:
  - *"360-degree equirectangular panorama photographed from eye height (1.6m)"*
  - *"hero subject centered at u=0.5"*
  - *"exact 2:1 aspect ratio, left edge seamlessly wraps to right edge, perfectly level horizon at exact vertical center, true architectural verticals"*

## 2. Avoid "Pink Elephant" Negative Prompts
- Writing *"NO vertical mullions, NO black bars, NO dining table"* often causes image models to **hallucinate** those exact objects because the tokens appear in the prompt.
- Instead, describe **positively** what occupies that space:
  - *"one continuous uninterrupted curved sheet of invisible crystal-clear glass between two minimalist columns"*
  - *"open wood floor bathed in one unbroken golden wash of daylight"*
  - *"minimalist gallery wall with a low credenza"*

## 3. Fix Flaws with a Surgical Native-8K Edit (Never CV Inpainting)
- If a great 8K master has one flaw (vertical glass seams, stray furniture, bar shadows on the floor), **do not** erase it with classical CV inpainting — it leaves vertical blur smears, top/bottom stubs, and baked shadows.
- Instead, keep the great master as `--ref` and run one targeted 8K edit pass asking to keep every pixel intact while removing only those specific bars + their floor shadows.
- `generate.mjs` automatically converts >18 MB PNGs to crisp 8K `q=96` JPEG before upload so APIs never reject with HTTP 413.

## 4. Pixel-Locked Time-of-Day Relighting
- **Seam-level the Day master first**, then generate Morning / Dusk / Evening from that exact seam-leveled master so every lighting state inherits identical geometry and wrap alignment.
- For **Evening / Night**, explicitly request *"tripod medium-format blue-hour night photography, tack-sharp zero-noise, crisp illuminated building windows, warm architectural cove lighting, zero interior glare or reflections on glass"*. Deep midnight-indigo blue hour preserves crisp architectural silhouettes far better than flat black skies.
- Only run `sharpen_tod.py` if a relit variation is measurably softer than Day (`lap_std` significantly lower). Native `11520×5760` relights often only need gentle `seam_level.py --polish 0.22`.

## 5. Quality Checklist Before Shipping
1. **Horizon:** dead-level at `y = H / 2` (check `diag-overview.jpg`).
2. **Sharpness:** inspect `diag-1to1.jpg` at 100% pixel zoom — facades, stone, gravel, and foliage should read as tack-sharp photography.
3. **Wrap seam:** inspect `diag-seam.jpg` — `seam diff` should be `< 0.5` with no vertical brightness jump.
4. **HDRI peak choice:** when exporting `.hdr` with `export_formats.py`, use `--peak 16`–`24` for sunlit exteriors, `8`–`12` for sunlit interiors, and `4`–`6` for dusk/night so reflections pop naturally without blowing out diffuse light.
