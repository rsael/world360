#!/usr/bin/env python3
"""
Calibrated 360-degree metric stereo depth & 3D surface normal builder for VR / WebXR / 3D engines.

Runs Depth Anything V2 (Apache-2.0 ONNX, auto-downloaded on first run) across 28
overlapping 90-degree views, fits all 28 views jointly into one globally consistent metric
1/distance field anchored to camera eye height and optical infinity, and outputs:
  - `--out depth.png`        1024x512 16-bit RG inverse-depth PNG (`q = round((1/r)*0.7*65535)`)
  - `--gray-out depth-gray.png`  Standard 16-bit grayscale inverse-depth PNG (Blender/Unity/Unreal/ComfyUI)
  - `--normal-out normal.png`    360° surface normal map (world-space or tangent-space RGB) computed
                                 analytically from the reconstructed 3D sphere `P(u,v) = r(u,v) * dir(u,v)`
  - `--life-out life.png`        Pixel-aligned sky mask (R channel, strictly at/above horizon)
  - `--diag diag-depth.png`      High-contrast visual diagnostic

Supports surgical zero-warp fixes:
  - `--seg seg-raw.png --lock-exterior`: locks all window/skyline exterior pixels cleanly to 45 m infinity
  - `--smooth-box x0,y0,x1,y1`: flattens recessed doorway pockets back to wall depth
  - `--plane-box x0,y0,x1,y1`: fits a single crease-free 2D architectural depth plane across an entire
                               angled building facade (removes protruding eaves troughs & doorway dents)
"""
import argparse, os, time, urllib.request, numpy as np
from PIL import Image, ImageFilter

Image.MAX_IMAGE_PIXELS = None
DEFAULT_ONNX_URL = 'https://huggingface.co/onnx-community/depth-anything-v2-base/resolve/main/onnx/model.onnx'
W, H, NEAR, FAR = 1024, 512, 0.7, 45.0


def ensure_model(model_path):
    if model_path and os.path.exists(model_path):
        return model_path
    dst = model_path or os.path.expanduser('~/.cache/world360/depth-anything-v2-base.onnx')
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        print(f'Downloading Depth Anything V2 Base ONNX (~388 MB) -> {dst} ...', flush=True)
        urllib.request.urlretrieve(DEFAULT_ONNX_URL, dst)
    return dst


def dirs(u, v):
    az, el = u * 2 * np.pi, (0.5 - v) * np.pi
    return np.stack([np.sin(az) * np.cos(el), np.sin(el), -np.cos(az) * np.cos(el)], -1)


def uv(d):
    return (np.arctan2(d[..., 0], -d[..., 2]) / (2 * np.pi)) % 1.0, 0.5 - np.arcsin(np.clip(d[..., 1], -1, 1)) / np.pi


def bil(img, x, y, wrap):
    h, w = img.shape[:2]
    x0 = np.floor(x).astype(np.int64); y0 = np.floor(y).astype(np.int64)
    fx = x - x0; fy = y - y0
    if wrap:
        x1 = (x0 + 1) % w; x0 = x0 % w
    else:
        x1 = np.clip(x0 + 1, 0, w - 1); x0 = np.clip(x0, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1); y0 = np.clip(y0, 0, h - 1)
    if img.ndim == 3:
        fx = fx[..., None]; fy = fy[..., None]
    return (img[y0, x0] * (1 - fx) + img[y0, x1] * fx) * (1 - fy) + (img[y1, x0] * (1 - fx) + img[y1, x1] * fx) * fy


def dilate_max(a, n=1):
    out = a.copy()
    for _ in range(n):
        m = out.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                s = np.roll(out, dx, 1)
                if dy:
                    s = np.roll(s, dy, 0)
                    s[0 if dy > 0 else -1] = out[0 if dy > 0 else -1]
                m = np.maximum(m, s)
        out = m
    return out


def blur_2d_wrap(a, sigma=1.2):
    rad = max(2, int(round(sigma * 3.5)))
    gx = np.arange(-rad, rad + 1, dtype=np.float64)
    gk = np.exp(-0.5 * (gx / sigma) ** 2); gk /= gk.sum()
    tmp = sum(np.roll(a, int(d), 1) * w for d, w in zip(gx, gk))
    pad = np.pad(tmp, ((rad, rad), (0, 0)), mode='edge')
    return sum(pad[rad + int(d) : rad + int(d) + a.shape[0]] * w for d, w in zip(gx, gk))


def blur_2d_edge(a, sigma=1.5):
    rad = max(1, int(round(sigma * 3.0)))
    gx = np.arange(-rad, rad + 1, dtype=np.float64)
    gk = np.exp(-0.5 * (gx / sigma) ** 2); gk /= gk.sum()
    p1 = np.pad(a, ((0, 0), (rad, rad)), mode='edge')
    t = sum(p1[:, rad + int(d) : rad + int(d) + a.shape[1]] * w for d, w in zip(gx, gk))
    p2 = np.pad(t, ((rad, rad), (0, 0)), mode='edge')
    return sum(p2[rad + int(d) : rad + int(d) + a.shape[0], :] * w for d, w in zip(gx, gk))


def run_depth_anything(src_path, inf_mask, hcam, model_path, N=518):
    import onnxruntime as ort
    t0 = time.time()
    E = np.asarray(Image.open(src_path).convert('RGB').resize((4096, 2048), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    T = np.tan(np.radians(45.0))

    class View:
        def __init__(s, yaw, pitch):
            a, e = np.radians(yaw), np.radians(pitch)
            s.f = np.array([np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e)])
            s.r = np.array([np.cos(a), 0, np.sin(a)])
            s.u = np.cross(s.r, s.f)
        def rays(s):
            g = (np.arange(N) + 0.5) / N * 2 - 1; x, y = np.meshgrid(g, -g)
            d = s.f + x[..., None] * T * s.r + y[..., None] * T * s.u
            return d / np.linalg.norm(d, axis=-1, keepdims=True)
        def see(s, d):
            p = d @ s.f; ok = p > 0.2; q = np.where(ok, p, 1.0)
            x = (d @ s.r) / (q * T); y = (d @ s.u) / (q * T)
            return x, y, p, ok & (np.abs(x) < 0.94) & (np.abs(y) < 0.94)
        def at(s, x, y):
            return bil(s.D, (x + 1) / 2 * N - 0.5, (1 - y) / 2 * N - 0.5, False)

    views = [
        View(y, p)
        for p, n in [(-60, 6), (-20, 8), (20, 8), (60, 6)]
        for y in (np.arange(n) + (0.5 if abs(p) > 30 else 0)) * 360 / n
    ]
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, (os.cpu_count() or 2) - 1)
    net = ort.InferenceSession(model_path, so, providers=['CPUExecutionProvider'])
    inp_name = net.get_inputs()[0].name
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)

    for k, V in enumerate(views):
        u, v = uv(V.rays())
        im = bil(E, u * 4096 - 0.5, np.clip(v * 2048 - 0.5, 0, 2047), True).astype(np.float32)
        V.D = net.run(None, {inp_name: ((im - mean) / std).transpose(2, 0, 1)[None]})[0][0].astype(np.float64)
        if V.D.shape[0] != N:
            V.D = np.asarray(Image.fromarray(V.D.astype(np.float32)).resize((N, N), Image.Resampling.BILINEAR), dtype=np.float64)
        if (k + 1) % 7 == 0 or k == 0:
            print(f'  view {k + 1}/{len(views)} ({time.time() - t0:.1f}s)', flush=True)

    M = 30000
    i = np.arange(M) + 0.5
    el = np.arcsin(1 - 2 * i / M); az = i * 2.399963
    P = np.stack([np.sin(az) * np.cos(el), np.sin(el), -np.cos(az) * np.cos(el)], -1)
    K = len(views); seen = []
    for V in views:
        x, y, p, ok = V.see(P)
        seen.append((ok, np.where(ok, V.at(x, y), 0) * p, p, np.clip((0.94 - np.maximum(np.abs(x), np.abs(y))) / 0.35, 0, 1)))
    rows, rhs = [], []
    def eq(k, sel, wt, val):
        R = np.zeros((sel.sum(), 2 * K))
        R[:, 2 * k] = seen[k][1][sel] * wt
        R[:, 2 * k + 1] = seen[k][2][sel] * wt
        rows.append(R); rhs.append(val * wt)
    for a in range(K):
        for b in range(a + 1, K):
            both = seen[a][0] & seen[b][0]
            if both.sum() < 30:
                continue
            w = np.sqrt(seen[a][3][both] * seen[b][3][both])
            R = np.zeros((both.sum(), 2 * K))
            R[:, 2 * a] = seen[a][1][both] * w; R[:, 2 * a + 1] = seen[a][2][both] * w
            R[:, 2 * b] = -seen[b][1][both] * w; R[:, 2 * b + 1] = -seen[b][2][both] * w
            rows.append(R); rhs.append(np.zeros(both.sum()))
    su, sv = uv(P)
    infP = bil(inf_mask.astype(np.float32), su * W - 0.5, np.clip(sv * H - 0.5, 0, H - 1), True) if inf_mask is not None else np.zeros(M)
    for k in range(K):
        g = seen[k][0] & (P[:, 1] < -np.sin(np.radians(72)))
        if g.sum():
            eq(k, g, 12, -P[g, 1] / hcam)
        s = seen[k][0] & (infP > 0.9)
        if s.sum():
            eq(k, s, 3, np.zeros(s.sum()))
    sol = np.linalg.lstsq(np.concatenate(rows), np.concatenate(rhs), rcond=None)[0]
    uu, vv = np.meshgrid((np.arange(W) + 0.5) / W, (np.arange(H) + 0.5) / H)
    Dd = dirs(uu, vv)
    num = np.zeros((H, W)); den = np.zeros((H, W))
    for k, V in enumerate(views):
        x, y, p, ok = V.see(Dd)
        w = np.clip((0.94 - np.maximum(np.abs(x), np.abs(y))) / 0.35, 0, 1) ** 2 * ok
        num += w * p * (sol[2 * k] * np.where(ok, V.at(x, y), 0) + sol[2 * k + 1]); den += w
    print(f'Depth Anything V2 fitted in {time.time() - t0:.1f}s', flush=True)
    return np.maximum(num / np.maximum(den, 1e-6), 0).astype(np.float32)


def smooth_doorway_box(r, box_str):
    x0, y0, x1, y1 = [int(v) for v in box_str.split(',')]
    r_fixed = r.copy()
    r_top = np.median(r[max(0, y0 - 4) : y0 + 1, x0:x1], axis=0)
    r_bot = np.median(r[y1 - 3 : min(H, y1 + 2), x0:x1], axis=0)
    kx = np.arange(-5, 6, dtype=np.float64); ker = np.exp(-0.5 * (kx / 2.4) ** 2); ker /= ker.sum()
    r_top_s = np.convolve(np.pad(r_top, 5, mode='edge'), ker, mode='valid')
    r_bot_s = np.convolve(np.pad(r_bot, 5, mode='edge'), ker, mode='valid')
    t_y = np.linspace(0.0, 1.0, y1 - y0)[:, None]
    plane = r_top_s[None, :] * (1.0 - t_y) + r_bot_s[None, :] * t_y
    wx = np.ones(x1 - x0, dtype=np.float64)
    bx = min(10, (x1 - x0) // 4); by = min(6, (y1 - y0) // 4)
    if bx > 0:
        wx[:bx] = np.linspace(0, 1, bx); wx[-bx:] = np.linspace(1, 0, bx)
    wy = np.ones(y1 - y0, dtype=np.float64)
    if by > 0:
        wy[:by] = np.linspace(0, 1, by); wy[-by:] = np.linspace(1, 0, by)
    w = wy[:, None] * wx[None, :]
    patch = r[y0:y1, x0:x1]
    excess = np.maximum(0.0, patch - (plane + 0.3))
    r_fixed[y0:y1, x0:x1] = patch - excess * w
    return r_fixed


def fit_facade_plane_box(r, box_str):
    """Fit a crease-free 2D linear plane across an angled building facade (removes eaves troughs & doorway dents)."""
    x0, y0, x1, y1 = [int(v) for v in box_str.split(',')]
    r_fixed = r.copy()
    patch = r[y0:y1, x0:x1]
    ys_g, xs_g = np.mgrid[y0:y1, x0:x1]
    med = float(np.median(patch))
    # Anchor on inlier facade samples near median distance (excludes foreground trees & distant sky/hills)
    inlier = (patch >= med * 0.72) & (patch <= med * 1.45)
    if inlier.sum() < 20:
        return r_fixed
    A = np.stack([xs_g[inlier].ravel(), ys_g[inlier].ravel(), np.ones(int(inlier.sum()))], axis=1)
    coef, _, _, _ = np.linalg.lstsq(A, patch[inlier].ravel(), rcond=None)
    plane = coef[0] * xs_g + coef[1] * ys_g + coef[2]
    wx = np.ones(x1 - x0, dtype=np.float64)
    wy = np.ones(y1 - y0, dtype=np.float64)
    bx = min(10, (x1 - x0) // 4); by = min(8, (y1 - y0) // 4)
    if bx > 0:
        wx[:bx] = np.linspace(0, 1, bx); wx[-bx:] = np.linspace(1, 0, bx)
    if by > 0:
        wy[:by] = np.linspace(0, 1, by); wy[-by:] = np.linspace(1, 0, by)
    w = blur_2d_edge(inlier.astype(np.float64), 2.0) * wy[:, None] * wx[None, :]
    r_fixed[y0:y1, x0:x1] = patch * (1.0 - w) + plane * w
    r_fixed[y0:y1, x0:x1] = blur_2d_edge(r_fixed[y0:y1, x0:x1], 1.2) * (wy[:, None] * wx[None, :]) + r_fixed[y0:y1, x0:x1] * (1.0 - wy[:, None] * wx[None, :])
    return r_fixed


def compute_normals(r, space='world', smooth=1.0):
    """
    Compute exact 3D surface normals on the reconstructed sphere P(u,v) = r(u,v) * dir(u,v).
    Returns uint8 RGB image (H, W, 3) encoded as (N * 0.5 + 0.5) * 255.
      - space='world':   world-space unit normals (X right, Y up, Z back), ideal for 360° IBL/relighting shaders
      - space='tangent': tangent-space unit normals (R=right, G=up, B=toward camera), ideal for Blender/Unity/Unreal
    """
    r_s = blur_2d_wrap(r, sigma=smooth) if smooth > 0 else r
    uu, vv = np.meshgrid((np.arange(W) + 0.5) / W, (np.arange(H) + 0.5) / H)
    D = dirs(uu, vv)  # unit ray from camera outward
    P = D * r_s[:, :, None]

    # Central differences with horizontal 360° wrap and vertical edge clamp
    dPu = 0.5 * (np.roll(P, -1, axis=1) - np.roll(P, 1, axis=1))
    P_pad = np.pad(P, ((1, 1), (0, 0), (0, 0)), mode='edge')
    dPv = 0.5 * (P_pad[2:] - P_pad[:-2])

    # Cross product gives surface normal; orient toward camera (-D) so dot(N, -D) >= 0
    N = np.cross(dPu, dPv)
    nlen = np.linalg.norm(N, axis=-1, keepdims=True)
    N = np.where(nlen > 1e-8, N / np.maximum(nlen, 1e-8), -D)
    flip = np.sum(N * (-D), axis=-1, keepdims=True) < 0
    N = np.where(flip, -N, N)

    # At far infinity (>40m sky/horizon), face smoothly straight back toward viewer (-D)
    far_k = np.clip((r_s - 36.0) / 8.0, 0.0, 1.0)[:, :, None]
    N = N * (1.0 - far_k) + (-D) * far_k
    N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-8)

    if space == 'tangent':
        # Local tangent frame on the sphere at each (u, v): T = east/right, B = up, V = -D (toward viewer)
        az = uu * 2 * np.pi
        el = (0.5 - vv) * np.pi
        T = np.stack([np.cos(az), np.zeros_like(az), np.sin(az)], -1)
        V = -D
        B = np.cross(V, T)
        B /= np.maximum(np.linalg.norm(B, axis=-1, keepdims=True), 1e-8)
        nx = np.sum(N * T, axis=-1)
        ny = np.sum(N * B, axis=-1)
        nz = np.sum(N * V, axis=-1)
        N = np.stack([nx, ny, nz], -1)

    return np.clip((N * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description='Build calibrated 360° metric stereo depth & 3D surface normal maps.')
    ap.add_argument('--in', dest='src', required=True, help='Input 360 panorama (8K/4K/2K)')
    ap.add_argument('--out', required=True, help='Output 1024x512 16-bit RG inverse-depth PNG')
    ap.add_argument('--gray-out', help='Optional standard 16-bit grayscale inverse-depth PNG (Blender/Unity/Unreal)')
    ap.add_argument('--normal-out', help='Optional 360° surface normal map PNG')
    ap.add_argument('--normal-space', default='tangent', choices=['tangent', 'world'], help='Normal map space (default tangent)')
    ap.add_argument('--seg', help='Optional semantic mask (Red=sky, Blue=exterior window view, Black=interior)')
    ap.add_argument('--lock-exterior', action='store_true', help='Lock all Red+Blue regions in --seg to 45m infinity')
    ap.add_argument('--life-out', help='Optional output path for life.png (R=sky above horizon)')
    ap.add_argument('--eye', type=float, default=1.6, help='Camera eye height in meters (default 1.6)')
    ap.add_argument('--views-size', type=int, default=518, help='Per-view inference size (518 fast, 770 fine)')
    ap.add_argument('--model', help='Path to depth-anything-v2-base.onnx (auto-downloaded if omitted)')
    ap.add_argument('--cache', help='Optional .npy cache for raw fitted depth so finishing tweaks run in <1s')
    ap.add_argument('--smooth-box', action='append', default=[], help='Flatten recessed doorway pockets: x0,y0,x1,y1')
    ap.add_argument('--plane-box', action='append', default=[], help='Fit flat architectural plane across building facade: x0,y0,x1,y1')
    ap.add_argument('--diag', help='Optional color diagnostic PNG path')
    args = ap.parse_args()

    sky_bool = None
    ext_bool = None
    if args.seg:
        seg = np.asarray(Image.open(args.seg).convert('RGB').resize((W, H), Image.Resampling.BILINEAR), dtype=np.float32)
        yy = np.arange(H)[:, None]
        raw_sky = (seg[:, :, 0] > 140) & (seg[:, :, 2] < 110)
        sky_bool = raw_sky & (yy <= H // 2 + 3)
        ext_bool = ((seg[:, :, 0] + seg[:, :, 2]) > 110) & (seg[:, :, 1] < 100)
        if args.life_out:
            os.makedirs(os.path.dirname(os.path.abspath(args.life_out)), exist_ok=True)
            life = np.zeros((H, W, 3), dtype=np.uint8)
            life[:, :, 0] = np.asarray(Image.fromarray((sky_bool.astype(np.uint8) * 255)).filter(ImageFilter.GaussianBlur(0.8)))
            Image.fromarray(life).save(args.life_out)
            print(f'wrote {args.life_out} (sky={sky_bool.mean()*100:.1f}%)')

    inf_mask = ext_bool if (args.lock_exterior and ext_bool is not None) else sky_bool
    if args.cache and os.path.exists(args.cache):
        inv = np.load(args.cache)
    else:
        model = ensure_model(args.model)
        inv = run_depth_anything(args.src, inf_mask, args.eye, model, N=args.views_size)
        if args.cache:
            os.makedirs(os.path.dirname(os.path.abspath(args.cache)), exist_ok=True)
            np.save(args.cache, inv)

    inv = inv.astype(np.float64)
    el = (90 - (np.arange(H) + 0.5) / H * 180)[:, None] * np.ones((1, W))
    t = np.clip((-el - 70) / 14, 0, 1)
    inv = inv * (1 - t) + t * np.sin(np.radians(np.maximum(-el, 1))) / args.eye

    if args.lock_exterior and ext_bool is not None:
        inv_room = np.clip(inv, 1.0 / 11.0, 1.0 / 1.1)
        room_mask = dilate_max((~ext_bool).astype(np.float64), 1)
        ext_clean = 1.0 - room_mask
        ext_soft = np.asarray(
            Image.fromarray((ext_clean * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.0)),
            dtype=np.float64,
        ) / 255.0
        inv_room_fill = np.where(ext_bool, 0.0, inv_room)
        for _ in range(6):
            inv_room_fill = np.where(inv_room_fill > 1e-4, inv_room_fill, dilate_max(inv_room_fill, 1))
        inv_room_smooth = blur_2d_wrap(inv_room_fill, sigma=1.2)
        inv = inv_room_smooth * (1.0 - ext_soft) + (1.0 / FAR) * ext_soft
    else:
        if sky_bool is not None:
            sky_f = np.asarray(
                Image.fromarray((sky_bool.astype(np.uint8) * 255)).filter(ImageFilter.GaussianBlur(1.0)),
                dtype=np.float64,
            ) / 255.0
            inv = inv * (1.0 - sky_f) + (1.0 / FAR) * sky_f
        inv = np.clip(inv, 1.0 / FAR, 1.0 / NEAR)
        for _ in range(2):
            hi = dilate_max(inv, 1)
            lo = -dilate_max(-inv, 1)
            inv = np.where((hi - lo) > 0.35 * hi, hi, inv)
        inv = blur_2d_wrap(inv, sigma=0.85)

    r = 1.0 / np.clip(inv, 1.0 / FAR, 1.0 / NEAR)
    for box in args.smooth_box:
        r = smooth_doorway_box(r, box)
    for box in args.plane_box:
        r = fit_facade_plane_box(r, box)
    inv_final = np.clip(1.0 / r, 1.0 / FAR, 1.0 / NEAR)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    q = np.clip(np.round(inv_final * NEAR * 65535), 0, 65535).astype(np.uint16)
    dep_rgb = np.stack([(q >> 8).astype(np.uint8), (q & 255).astype(np.uint8), np.zeros((H, W), np.uint8)], -1)
    Image.fromarray(dep_rgb).save(args.out, optimize=True)

    r_final = 1.0 / inv_final
    print(f'wrote {args.out} | ground@45deg={np.median(r_final[int(0.75*H)]):.2f}m | far@45m={(r_final>40).mean()*100:.1f}%')

    if args.gray_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.gray_out)), exist_ok=True)
        # Normalized 16-bit grayscale inverse depth (white = near, black = 45m far)
        g_norm = np.clip((inv_final - 1.0 / FAR) / (1.0 / NEAR - 1.0 / FAR), 0.0, 1.0)
        q16 = np.round(g_norm * 65535.0).astype(np.uint16)
        Image.fromarray(q16).save(args.gray_out)
        print(f'wrote {args.gray_out} (16-bit grayscale depth)')

    if args.normal_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.normal_out)), exist_ok=True)
        n_rgb = compute_normals(r_final, space=args.normal_space, smooth=1.0)
        Image.fromarray(n_rgb).save(args.normal_out, optimize=True)
        print(f'wrote {args.normal_out} ({args.normal_space}-space 360° normals)')

    if args.diag:
        os.makedirs(os.path.dirname(os.path.abspath(args.diag)), exist_ok=True)
        vis = np.zeros((H, W, 3), dtype=np.uint8)
        vis[:, :, 0] = np.clip((r_final / 12.0) * 255, 0, 255).astype(np.uint8)
        vis[:, :, 1] = np.clip((r_final > 40.0) * 255, 0, 255).astype(np.uint8)
        vis[:, :, 2] = np.clip((r_final > 40.0) * 255, 0, 255).astype(np.uint8)
        Image.fromarray(vis).save(args.diag)


if __name__ == '__main__':
    main()
