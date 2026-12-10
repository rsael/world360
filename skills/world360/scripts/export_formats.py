#!/usr/bin/env python3
"""
Export an 8K 360-degree equirectangular panorama to game/3D/VR production formats:
  1. Skybox Cubemap (`--skybox-dir`): 6 crisp faces (px, nx, py, ny, pz, nz) for Three.js,
     Unity, Unreal, and Godot.
  2. Radiance `.hdr` (RGBE) HDRI (`--hdr`): inverse-tone-mapped linear floating-point HDRI
     expanding sun, sky, and bright emissive highlights into realistic IBL dynamic range for
     Blender, Three.js RGBELoader, Unity, and Unreal.
  3. Emissive Glow Mask (`--glow-out` with `--day`): isolates lit windows, lamps, lanterns,
     and warm night lights (masked off sky) for real-time bloom & Emission shaders.
  4. Interactive 360° Split-Map Viewer (`--viewer` + optional `--viewer-maps`): zero-build
     single-file HTML viewer supporting Single Map, draggable 2-Way Split Curtain, and
     All-Maps Vertical Split Bands across Day, Evening, Depth, Normals, Glow, and Fill.

Pure NumPy + Pillow.
"""
import argparse, json, os, numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def sample_equirect(arr, dx, dy, dz):
    H, W = arr.shape[:2]
    norm = np.sqrt(dx * dx + dy * dy + dz * dz)
    dx, dy, dz = dx / norm, dy / norm, dz / norm
    u = (np.arctan2(dx, -dz) / (2.0 * np.pi) + 0.5) % 1.0
    v = 0.5 - np.arcsin(np.clip(dy, -1.0, 1.0)) / np.pi
    x = u * W - 0.5
    y = np.clip(v * H - 0.5, 0.0, H - 1.001)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]
    x1 = (x0 + 1) % W; x0 = x0 % W
    y1 = np.clip(y0 + 1, 0, H - 1)
    return (
        (arr[y0, x0] * (1.0 - fx) + arr[y0, x1] * fx) * (1.0 - fy)
        + (arr[y1, x0] * (1.0 - fx) + arr[y1, x1] * fx) * fy
    )


def export_skybox(src_path, out_dir, face_size=2048, fmt='webp', quality=92):
    os.makedirs(out_dir, exist_ok=True)
    arr = np.asarray(Image.open(src_path).convert('RGB'), dtype=np.float32)
    g = (np.arange(face_size, dtype=np.float32) + 0.5) / face_size * 2.0 - 1.0
    u, v = np.meshgrid(g, -g)
    faces = {
        'px': (np.ones_like(u), v, -u),
        'nx': (-np.ones_like(u), v, u),
        'py': (u, np.ones_like(u), -v),
        'ny': (u, -np.ones_like(u), v),
        'pz': (u, v, np.ones_like(u)),
        'nz': (-u, v, -np.ones_like(u)),
    }
    for name, (dx, dy, dz) in faces.items():
        rgb = np.clip(sample_equirect(arr, dx, dy, dz), 0, 255).astype(np.uint8)
        out = os.path.join(out_dir, f'{name}.{fmt}')
        im = Image.fromarray(rgb)
        if fmt == 'webp':
            im.save(out, 'WEBP', quality=quality, method=4)
        elif fmt in ('jpg', 'jpeg'):
            im.save(out, 'JPEG', quality=quality, subsampling=0)
        else:
            im.save(out)
    print(f'wrote 6 cubemap faces ({face_size}x{face_size} .{fmt}) -> {out_dir}/')


def write_rgbe_hdr(path, rgb_lin):
    H, W, _ = rgb_lin.shape
    v = np.max(rgb_lin, axis=2)
    rgbe = np.zeros((H, W, 4), dtype=np.uint8)
    mask = v > 1e-32
    mant, exp = np.frexp(v[mask])
    scale = (mant * 256.0) / v[mask]
    rgbe[mask, 0] = np.clip(rgb_lin[mask, 0] * scale, 0, 255).astype(np.uint8)
    rgbe[mask, 1] = np.clip(rgb_lin[mask, 1] * scale, 0, 255).astype(np.uint8)
    rgbe[mask, 2] = np.clip(rgb_lin[mask, 2] * scale, 0, 255).astype(np.uint8)
    rgbe[mask, 3] = np.clip(exp + 128, 0, 255).astype(np.uint8)

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'wb') as f:
        header = f'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\nEXPOSURE=1.0\n\n-Y {H} +X {W}\n'
        f.write(header.encode('ascii'))
        f.write(rgbe.tobytes())


def export_hdr(src_path, out_path, width=4096, peak=16.0):
    im = Image.open(src_path).convert('RGB')
    if width and im.size[0] != width:
        im = im.resize((width, width // 2), Image.Resampling.LANCZOS)
    srgb = np.asarray(im, dtype=np.float32) / 255.0
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    lum = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]

    knee = 0.72
    over = np.clip((lum - knee) / (1.0 - knee), 0.0, 1.0)
    boost = 1.0 + (peak - 1.0) * (over ** 2.6)
    hdr = lin * boost[:, :, None]

    write_rgbe_hdr(out_path, hdr)
    sz = os.path.getsize(out_path) / 1024 / 1024
    print(f'wrote {out_path} ({im.size[0]}x{im.size[1]}, {sz:.2f} MB, peak={float(hdr.max()):.1f})')


def export_glow(night_path, day_path, out_path, life_path=None, width=2048):
    H = width // 2
    n = np.asarray(Image.open(night_path).convert('RGB').resize((width, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    ln = 0.299 * n[:, :, 0] + 0.587 * n[:, :, 1] + 0.114 * n[:, :, 2]

    if day_path and os.path.exists(day_path):
        d = np.asarray(Image.open(day_path).convert('RGB').resize((width, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        ld = 0.299 * d[:, :, 0] + 0.587 * d[:, :, 1] + 0.114 * d[:, :, 2]
        rel = np.clip((ln - ld * 0.65 - 0.10) / 0.28, 0.0, 1.0)
        peak = np.clip((ln - 0.68) / 0.28, 0.0, 1.0)
        m = np.maximum(rel, peak * 0.9)
    else:
        m = np.clip((ln - 0.62) / 0.30, 0.0, 1.0)

    if life_path and os.path.exists(life_path):
        lf = np.asarray(Image.open(life_path).convert('RGB').resize((width, H), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        m *= (1.0 - np.clip(lf[:, :, 0] * 1.4, 0.0, 1.0))

    glow = np.clip(n * (m[:, :, None] ** 1.35) * 255.0, 0, 255).astype(np.uint8)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    im = Image.fromarray(glow)
    if out_path.lower().endswith('.webp'):
        im.save(out_path, 'WEBP', quality=88, method=4)
    else:
        im.save(out_path, optimize=True)
    print(f'wrote {out_path} (emissive coverage: {(m > 0.2).mean()*100:.2f}%)')


def export_viewer(layers, out_html, title='world360 — 360° Map Inspector'):
    """
    Generate a zero-build single-file interactive 360° viewer supporting:
      - Single Map mode (click any map pill)
      - 2-Way Split Curtain (draggable vertical divider with Left/Right map pickers)
      - Multi-Band Split (all loaded maps sliced side-by-side live across the 360° viewport)
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_html)), exist_ok=True)
    layers_json = json.dumps(layers)
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
  *{{box-sizing:border-box;user-select:none;-webkit-user-select:none}}
  html,body{{margin:0;height:100%;overflow:hidden;background:#090b10;font-family:system-ui,-apple-system,Segoe UI,sans-serif;color:#eef3fb}}
  canvas{{display:block;width:100%;height:100%;cursor:grab;touch-action:none}}
  canvas:active{{cursor:grabbing}}
  .top{{position:fixed;top:16px;left:16px;pointer-events:none;z-index:5;text-shadow:0 2px 12px rgba(0,0,0,.65)}}
  .top h1{{margin:0;font-size:15px;font-weight:600;letter-spacing:.01em}}
  .top p{{margin:3px 0 0;font-size:12px;opacity:.75}}
  .bar{{position:fixed;left:50%;bottom:18px;transform:translateX(-50%);z-index:10;display:flex;flex-wrap:wrap;align-items:center;justify-content:center;gap:6px;padding:7px 10px;border-radius:16px;background:rgba(14,18,27,.76);backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);box-shadow:0 10px 30px rgba(0,0,0,.45);max-width:calc(100vw - 24px)}}
  .grp{{display:flex;align-items:center;gap:4px}}
  .sep{{width:1px;height:18px;background:rgba(255,255,255,.14);margin:0 4px}}
  button,select{{appearance:none;border:none;border-radius:10px;padding:6px 11px;font:500 12px/1 system-ui,sans-serif;color:#dbe4f4;background:rgba(255,255,255,.07);cursor:pointer;transition:background .15s,color .15s}}
  button:hover,select:hover{{background:rgba(255,255,255,.15)}}
  button.on{{background:rgba(116,185,255,.26);color:#fff}}
  select{{padding-right:18px}}
  select option{{background:#121722;color:#eef3fb}}
  .divider{{position:fixed;top:0;bottom:0;width:2px;background:rgba(255,255,255,.82);box-shadow:0 0 12px rgba(0,0,0,.6);z-index:6;cursor:ew-resize;display:none}}
  .divider::before{{content:'';position:absolute;top:0;bottom:0;left:-18px;right:-18px}}
  .knob{{position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);width:34px;height:34px;border-radius:50%;background:rgba(14,18,27,.86);backdrop-filter:blur(10px);box-shadow:0 4px 16px rgba(0,0,0,.5);display:grid;place-items:center;font-size:13px;color:#fff}}
  .bands{{position:fixed;inset:0;pointer-events:none;z-index:4;display:none}}
  .band-line{{position:absolute;top:0;bottom:0;width:1px;background:rgba(255,255,255,.45)}}
  .band-tag{{position:absolute;top:16px;transform:translateX(-50%);padding:4px 9px;border-radius:99px;background:rgba(14,18,27,.72);backdrop-filter:blur(10px);font-size:11px;font-weight:600;letter-spacing:.03em;color:#eef3fb}}
</style>
</head>
<body>
<div class="top"><h1>{title}</h1><p>Drag to orbit 360° · Scroll to zoom</p></div>
<div class="bands" id="bands"></div>
<div class="divider" id="divider"><div class="knob">‹ ›</div></div>
<div class="bar" id="bar">
  <div class="grp" id="modes">
    <button data-mode="single">Single</button>
    <button data-mode="split" class="on">Split</button>
    <button data-mode="bands">All Maps</button>
  </div>
  <div class="sep"></div>
  <div class="grp" id="singlePills"></div>
  <div class="grp" id="splitPickers" style="display:none">
    <select id="selL" title="Left map"></select>
    <span style="opacity:.5;font-size:12px">|</span>
    <select id="selR" title="Right map"></select>
  </div>
</div>
<script type="module">
import * as THREE from 'https://unpkg.com/three@0.170.0/build/three.module.js';

const LAYERS = {layers_json};
const renderer = new THREE.WebGLRenderer({{ antialias: true }});
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.setScissorTest(true);
document.body.appendChild(renderer.domElement);

const camera = new THREE.PerspectiveCamera(72, innerWidth / innerHeight, 0.1, 100);
const loader = new THREE.TextureLoader();
const maxAniso = renderer.capabilities.getMaxAnisotropy();
const sphereGeo = new THREE.SphereGeometry(50, 96, 48);
sphereGeo.scale(-1, 1, 1);

const scenes = LAYERS.map((L) => {{
  const sc = new THREE.Scene();
  const tex = loader.load(L.url);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = maxAniso;
  tex.wrapS = THREE.RepeatWrapping;
  sc.add(new THREE.Mesh(sphereGeo, new THREE.MeshBasicMaterial({{ map: tex }})));
  return sc;
}});

let mode = LAYERS.length >= 2 ? 'split' : 'single';
let activeIdx = 0, leftIdx = 0, rightIdx = Math.min(1, LAYERS.length - 1);
let splitX = 0.5;
let yaw = Math.PI * 0.5, pitch = 0, drag = false, dragDiv = false, px = 0, py = 0;

const $ = (s) => document.querySelector(s);
const singlePills = $('#singlePills'), splitPickers = $('#splitPickers');
const selL = $('#selL'), selR = $('#selR'), divider = $('#divider'), bands = $('#bands');

LAYERS.forEach((L, i) => {{
  const b = document.createElement('button');
  b.textContent = L.label;
  b.onclick = () => {{ activeIdx = i; syncUI(); }};
  singlePills.appendChild(b);
  for (const sel of [selL, selR]) {{
    const o = document.createElement('option');
    o.value = i; o.textContent = L.label; sel.appendChild(o);
  }}
}});
selL.value = leftIdx; selR.value = rightIdx;
selL.onchange = () => {{ leftIdx = +selL.value; }};
selR.onchange = () => {{ rightIdx = +selR.value; }};

document.querySelectorAll('#modes button').forEach((b) => {{
  if (LAYERS.length < 2 && b.dataset.mode !== 'single') b.style.display = 'none';
  b.onclick = () => {{ mode = b.dataset.mode; syncUI(); }};
}});

function syncUI() {{
  document.querySelectorAll('#modes button').forEach((b) => b.classList.toggle('on', b.dataset.mode === mode));
  singlePills.style.display = mode === 'single' ? 'flex' : 'none';
  splitPickers.style.display = mode === 'split' ? 'flex' : 'none';
  divider.style.display = mode === 'split' ? 'block' : 'none';
  bands.style.display = mode === 'bands' ? 'block' : 'none';
  singlePills.querySelectorAll('button').forEach((b, i) => b.classList.toggle('on', i === activeIdx));
  divider.style.left = (splitX * 100) + '%';
  bands.innerHTML = '';
  if (mode === 'bands') {{
    const n = LAYERS.length;
    for (let i = 0; i < n; i++) {{
      if (i > 0) {{
        const ln = document.createElement('div');
        ln.className = 'band-line'; ln.style.left = (i / n * 100) + '%';
        bands.appendChild(ln);
      }}
      const tg = document.createElement('div');
      tg.className = 'band-tag'; tg.style.left = ((i + 0.5) / n * 100) + '%';
      tg.textContent = LAYERS[i].label;
      bands.appendChild(tg);
    }}
  }}
}}
syncUI();

divider.addEventListener('pointerdown', (e) => {{ dragDiv = true; e.stopPropagation(); }});
renderer.domElement.addEventListener('pointerdown', (e) => {{ drag = true; px = e.clientX; py = e.clientY; }});
addEventListener('pointerup', () => {{ drag = false; dragDiv = false; }});
addEventListener('pointermove', (e) => {{
  if (dragDiv) {{
    splitX = Math.max(0.05, Math.min(0.95, e.clientX / innerWidth));
    divider.style.left = (splitX * 100) + '%';
    return;
  }}
  if (!drag) return;
  yaw -= (e.clientX - px) * 0.0032;
  pitch = Math.max(-1.45, Math.min(1.45, pitch - (e.clientY - py) * 0.0032));
  px = e.clientX; py = e.clientY;
}});
addEventListener('wheel', (e) => {{
  camera.fov = Math.max(30, Math.min(105, camera.fov + e.deltaY * 0.03));
  camera.updateProjectionMatrix();
}}, {{ passive: true }});
addEventListener('resize', () => {{
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
}});

(function loop() {{
  requestAnimationFrame(loop);
  camera.rotation.order = 'YXZ';
  camera.rotation.y = yaw;
  camera.rotation.x = pitch;
  const W = innerWidth, H = innerHeight;
  if (mode === 'single') {{
    renderer.setViewport(0, 0, W, H);
    renderer.setScissor(0, 0, W, H);
    renderer.render(scenes[activeIdx], camera);
  }} else if (mode === 'split') {{
    const sx = Math.round(W * splitX);
    renderer.setViewport(0, 0, W, H);
    renderer.setScissor(0, 0, sx, H);
    renderer.render(scenes[leftIdx], camera);
    renderer.setScissor(sx, 0, W - sx, H);
    renderer.render(scenes[rightIdx], camera);
  }} else {{
    const n = scenes.length;
    renderer.setViewport(0, 0, W, H);
    for (let i = 0; i < n; i++) {{
      const x0 = Math.round(i * W / n), x1 = Math.round((i + 1) * W / n);
      renderer.setScissor(x0, 0, x1 - x0, H);
      renderer.render(scenes[i], camera);
    }}
  }}
}})();
</script>
</body>
</html>
"""
    with open(out_html, 'w') as f:
        f.write(html)
    print(f'wrote {out_html} ({len(layers)} map layer(s): {", ".join(l["label"] for l in layers)})')


def main():
    ap = argparse.ArgumentParser(description='Export 8K 360° panorama to Skybox cubemap, Radiance .hdr HDRI, emissive glow, and split-map viewer.')
    ap.add_argument('--in', dest='src', required=True, help='Input 360° equirectangular panorama')
    ap.add_argument('--skybox-dir', help='Output directory for 6 cubemap faces (px, nx, py, ny, pz, nz)')
    ap.add_argument('--face-size', type=int, default=2048, help='Cubemap face resolution (default 2048)')
    ap.add_argument('--face-fmt', default='webp', choices=['webp', 'png', 'jpg'], help='Cubemap image format (default webp)')
    ap.add_argument('--hdr', help='Output Radiance .hdr (RGBE) HDRI path for IBL lighting')
    ap.add_argument('--hdr-width', type=int, default=4096, help='HDRI width (default 4096)')
    ap.add_argument('--peak', type=float, default=16.0, help='HDR highlight expansion peak multiplier (default 16.0)')
    ap.add_argument('--glow-out', help='Optional emissive glow map PNG/WebP (best paired with --day for Dusk/Evening)')
    ap.add_argument('--day', help='Day master panorama used to isolate newly glowing night/dusk emissives')
    ap.add_argument('--life', help='Optional life.png (R=sky) to keep sky out of the emissive glow map')
    ap.add_argument('--viewer', help='Output standalone interactive HTML 360° split-map viewer path')
    ap.add_argument('--viewer-maps', help='Comma-separated Label=path pairs for split comparison (e.g. "Day=day.webp,Evening=eve.webp,Depth=depth.png,Normals=normal.png")')
    ap.add_argument('--viewer-title', default='world360 — 360° Map Inspector', help='Viewer page title')
    args = ap.parse_args()

    if args.skybox_dir:
        export_skybox(args.src, args.skybox_dir, face_size=args.face_size, fmt=args.face_fmt)
    if args.hdr:
        export_hdr(args.src, args.hdr, width=args.hdr_width, peak=args.peak)
    if args.glow_out:
        export_glow(args.src, args.day, args.glow_out, life_path=args.life)
    if args.viewer:
        vdir = os.path.dirname(os.path.abspath(args.viewer))
        layers = []
        if args.viewer_maps:
            for item in args.viewer_maps.split(','):
                if '=' not in item:
                    continue
                lbl, pth = item.split('=', 1)
                layers.append({'label': lbl.strip(), 'url': os.path.relpath(os.path.abspath(pth.strip()), vdir)})
        else:
            layers.append({'label': '360°', 'url': os.path.relpath(os.path.abspath(args.src), vdir)})
        export_viewer(layers, args.viewer, title=args.viewer_title)


if __name__ == '__main__':
    main()
