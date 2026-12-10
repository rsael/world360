# 360° VR Stereo Depth & Normal Pitfalls

Even a tack-sharp 8K panorama warps in VR stereo if its depth map has sudden cliffs or misread dark regions. Always inspect `work/diag-depth.png` and `out/normal.png` before shipping.

## 1. Dark Lower Skyline or Reflections Pulled Forward at a Window Sill
- **Symptom:** Right above a window sill, distant skyscrapers or landscapes bend forward and the straight sill waves up and down.
- **Cause:** Monocular depth models (Depth Anything V2) frequently misread dark lower buildings right above a bright sill as `~6–10 m` close instead of `45 m` infinity.
- **Fix:** Generate a 2K flat semantic mask (`seg-raw.png`: Red = sky, Blue = outdoor view through windows, Black = interior) and pass `--seg seg-raw.png --lock-exterior` to `depth_360.py`. This locks 100% of exterior window pixels cleanly to `45 m` infinity while keeping calibrated metric 3D depth inside the room.

## 2. Antialiased Purple Fringe Along the Skyline Ridge
- **Symptom:** A dotted line of near-depth spikes appears along the horizon or building spires inside a window mask.
- **Cause:** Where Red `#FF0000` (sky) meets Blue `#0000FF` (distant view), 1–2 px antialiased pixels become Purple (`R≈128, B≈128`), failing naive separate Red/Blue checks.
- **Fix:** `depth_360.py` uses `(R + B) > 110 & G < 100`, automatically capturing Red, Blue, and every Purple transition pixel cleanly.

## 3. Deep Doorway Pockets & Protruding Eaves Creating Horizontal Dents
- **Symptom:** Horizontal denting or bending across open sliding doors, alcoves, or under roof eaves on a building facade at ~8–15 m distance.
- **Cause:** Depth Anything V2 pulls roof eaves slightly forward and punches a `+4–6 m` deep pocket inside dark/glowing open doorways, creating a concave horizontal trough across the facade in VR stereo.
- **Fix:**
  - For isolated doorway pockets, pass `--smooth-box x0,y0,x1,y1` (in `1024×512` coordinates).
  - For an entire angled building facade with eaves + multiple doors, pass `--plane-box x0,y0,x1,y1` — it fits a single crease-free 2D architectural depth plane across the facade while preserving foreground trees/rocks and distant hills.

## 4. Water Mistaken for Moving Sky
- **Symptom:** Sky cloud drift animates across rivers or oceans below the horizon.
- **Fix:** `depth_360.py` automatically clamps the `life.png` sky channel strictly to `y <= H/2 + 3` (at or above the horizon).

## 5. Smearing or Staircased Holes When Leaning Sideways in VR
- **Symptom:** Leaning 15–30 cm sideways stretches foreground edge colors (columns, rocks, trees) across the background, or discarding stretched triangles creates jagged staircased holes.
- **Fix:** Keep the relief mesh watertight (never discard stretched triangles), damp head-lean translation (`~0.5×`), and blend the isotropic far-only pull-push map from `fill_360.py` on stretched silhouette triangles. Because `fill_360.py` seeds strictly from far-side pixels with zero foreground bleed, distant sky/city/sea extends smoothly behind every edge.

## 6. Choosing Tangent-Space vs World-Space Surface Normals
- **`--normal-space tangent` (default):** R = right, G = up, B = toward viewer — drops straight into Blender, Unity, Unreal, and Three.js `normalMap`.
- **`--normal-space world`:** XYZ world-space unit normals on the sphere — ideal for custom 360° real-time relighting, bounce lighting, and directional shading shaders.
