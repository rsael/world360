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
  4. Standalone Web Viewer (`--viewer`): zero-build HTML page to orbit & inspect your 8K 360°
     panorama immediately in any browser.

Pure NumPy + Pillow.
"""
import argparse, os, numpy as np
from PIL import Image, ImageFilter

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
    """
    Extract an RGB emissive glow map isolating newly lit lamps, skyscraper windows, lanterns,
    and warm night lights (masked off sky) for real-time bloom & Emission shaders.
    """
    H = width // 2
    n = np.asarray(Image.open(night_path).convert('RGB').resize((width, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    ln = 0.299 * n[:, :, 0] + 0.587 * n[:, :, 1] + 0.114 * n[:, :, 2]

    if day_path and os.path.exists(day_path):
        d = np.asarray(Image.open(day_path).convert('RGB').resize((width, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        ld = 0.299 * d[:, :, 0] + 0.587 * d[:, :, 1] + 0.114 * d[:, :, 2]
        # Pixels that are either brighter than Day OR intense warm/bright emissive peaks in night!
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


def export_viewer(src_rel, out_html):
    os.makedirs(os.path.dirname(os.path.abspath(out_html)), exist_ok=True)
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>world360 — 8K 360° Viewer</title>
<style>
  html,body{{margin:0;height:100%;overflow:hidden;background:#0a0c10;font-family:system-ui,sans-serif;color:#eef3fb}}
  canvas{{display:block;width:100%;height:100%;cursor:grab}} canvas:active{{cursor:grabbing}}
  .hud{{position:fixed;left:16px;bottom:16px;padding:8px 12px;border-radius:10px;background:rgba(12,16,24,.72);backdrop-filter:blur(12px);font-size:13px}}
</style>
</head>
<body>
<div class="hud">Drag to look around · Scroll to zoom · <strong>{os.path.basename(src_rel)}</strong></div>
<script type="module">
import * as THREE from 'https://unpkg.com/three@0.170.0/build/three.module.js';
const renderer = new THREE.WebGLRenderer({{ antialias: true }});
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
document.body.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(72, innerWidth / innerHeight, 0.1, 100);
const geo = new THREE.SphereGeometry(50, 96, 48);
geo.scale(-1, 1, 1);
const tex = new THREE.TextureLoader().load({src_rel!r});
tex.colorSpace = THREE.SRGBColorSpace;
tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
scene.add(new THREE.Mesh(geo, new THREE.MeshBasicMaterial({{ map: tex }})));
let yaw = 0, pitch = 0, drag = false, px = 0, py = 0;
addEventListener('pointerdown', (e) => {{ drag = true; px = e.clientX; py = e.clientY; }});
addEventListener('pointerup', () => drag = false);
addEventListener('pointermove', (e) => {{
  if (!drag) return;
  yaw -= (e.clientX - px) * 0.003; pitch = Math.max(-1.45, Math.min(1.45, pitch - (e.clientY - py) * 0.003));
  px = e.clientX; py = e.clientY;
}});
addEventListener('wheel', (e) => {{ camera.fov = Math.max(30, Math.min(100, camera.fov + e.deltaY * 0.03)); camera.updateProjectionMatrix(); }});
addEventListener('resize', () => {{ camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight); }});
(function loop() {{
  requestAnimationFrame(loop);
  camera.rotation.order = 'YXZ'; camera.rotation.y = yaw; camera.rotation.x = pitch;
  renderer.render(scene, camera);
}})();
</script>
</body>
</html>
"""
    with open(out_html, 'w') as f:
        f.write(html)
    print(f'wrote {out_html}')


def main():
    ap = argparse.ArgumentParser(description='Export 8K 360° panorama to Skybox cubemap, Radiance .hdr HDRI, emissive glow, and HTML viewer.')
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
    ap.add_argument('--viewer', help='Output standalone HTML 360° viewer path')
    args = ap.parse_args()

    if args.skybox_dir:
        export_skybox(args.src, args.skybox_dir, face_size=args.face_size, fmt=args.face_fmt)
    if args.hdr:
        export_hdr(args.src, args.hdr, width=args.hdr_width, peak=args.peak)
    if args.glow_out:
        export_glow(args.src, args.day, args.glow_out, life_path=args.life)
    if args.viewer:
        rel = os.path.relpath(os.path.abspath(args.src), os.path.dirname(os.path.abspath(args.viewer)))
        export_viewer(rel, args.viewer)


if __name__ == '__main__':
    main()
