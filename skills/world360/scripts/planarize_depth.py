#!/usr/bin/env python3
"""
Normal-guided 3D Plane Guided Filter for wobble-free 6DoF 360° stereo depth maps.

Problem:
  Raw depth maps (both generative 8K and monocular ONNX models) contain +-2-6 cm micro-ripples
  on flat walls, floors, ceilings, and window frames from wood grain, plank seams, or shading
  leakage. Under 6DoF head translation (desktop parallax or VR stereo IPD + head movement),
  those micro-ripples bend straight architectural lines into visible waves.

Solution:
  On any true 3D flat plane (a . X = 1), inverse depth is EXACTLY linear in the unit ray
  direction:  inv_r(d) = 1/r(d) = a_x * d_x + a_y * d_y + a_z * d_z.
  Grouping pixels by world-space surface normal (from a tangent-space or world-space 360°
  normal map, or purely spatially if no normal map is given) and fitting local 3D planes
  inv_r(d) = a . d in closed form reproduces flat walls, floors, and ceilings with ZERO
  curvature bias while preserving sharp 90° corners and eliminating straight-line wobble
  in both browser 6DoF and VR headsets.
"""
import argparse, time, numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def gauss_sep(arr, sx, sy):
    """Wrap-safe horizontal, edge-clamped vertical separable Gaussian blur."""
    H, W = arr.shape
    out = arr.astype(np.float64, copy=True)
    if sx > 0.1:
        r = max(1, int(np.ceil(sx * 3.0)))
        x = np.arange(-r, r + 1, dtype=np.float64)
        k = np.exp(-0.5 * (x / sx) ** 2)
        k /= k.sum()
        pad = np.concatenate([out[:, -r:], out, out[:, :r]], axis=1)
        tmp = np.zeros_like(out)
        for i, w in enumerate(k):
            tmp += w * pad[:, i : i + W]
        out = tmp
    if sy > 0.1:
        r = max(1, int(np.ceil(sy * 3.0)))
        y = np.arange(-r, r + 1, dtype=np.float64)
        k = np.exp(-0.5 * (y / sy) ** 2)
        k /= k.sum()
        pad = np.pad(out, ((r, r), (0, 0)), mode='edge')
        tmp = np.zeros_like(out)
        for i, w in enumerate(k):
            tmp += w * pad[i : i + H, :]
        out = tmp
    return out


def ray_basis(H, W):
    """Equirectangular unit ray D and OpenGL tangent basis (T right, B up) matching Three.js."""
    u = (np.arange(W) + 0.5) / W
    v = (np.arange(H) + 0.5) / H
    az = u[None, :] * (2.0 * np.pi)
    el = (0.5 - v[:, None]) * np.pi
    ca, sa = np.cos(az), np.sin(az)
    ce, se = np.cos(el), np.sin(el)
    dx = sa * ce
    dy = np.broadcast_to(se, (H, W)).copy()
    dz = -ca * ce
    Tx = np.broadcast_to(ca, (H, W))
    Ty = np.zeros((H, W))
    Tz = np.broadcast_to(sa, (H, W))
    Bx = -sa * se
    By = np.broadcast_to(ce, (H, W))
    Bz = ca * se
    return (dx, dy, dz), (Tx, Ty, Tz), (Bx, By, Bz)


def planarize_inv_depth(inv_raw, normal_rgb=None, normal_space='tangent', valid_mask=None,
                        sigma=24.0, normal_sharpness=10.0, polish=1.5, min_r=0.8, max_r=45.0):
    """
    Apply normal-guided 3D Plane Guided Filter in inverse-depth space: inv_r(d) = a . d.
    Computes smooth 3D plane coefficients at half resolution for speed (~2-3s), then
    evaluates exact a(u,v) . d(u,v) at full resolution.
    """
    H, W = inv_raw.shape
    # Work at half-res (512x256 for 1024x512) to fit smooth plane coefficients ~8x faster
    hs, ws = max(128, H // 2), max(256, W // 2)
    scale = ws / float(W)
    inv_s = np.array(Image.fromarray(inv_raw.astype(np.float32)).resize((ws, hs), Image.Resampling.BOX), dtype=np.float64)
    if valid_mask is not None:
        vm_s = np.array(Image.fromarray(valid_mask.astype(np.float32)).resize((ws, hs), Image.Resampling.BOX), dtype=np.float64)
        vm_s = np.clip(vm_s, 0.0, 1.0)
    else:
        vm_s = np.ones((hs, ws), dtype=np.float64)

    (dx, dy, dz), (Tx, Ty, Tz), (Bx, By, Bz) = ray_basis(hs, ws)
    sx = sy = sigma * scale
    reg = 1e-5

    dd = [dx * dx, dx * dy, dx * dz, dy * dy, dy * dz, dz * dz]
    dy_vec = [dx * inv_s, dy * inv_s, dz * inv_s]

    if normal_rgb is not None:
        n_im = Image.fromarray(normal_rgb).convert('RGB').resize((ws, hs), Image.Resampling.BOX)
        n_raw = np.array(n_im, dtype=np.float64) / 127.5 - 1.0
        n_raw /= np.maximum(np.linalg.norm(n_raw, axis=-1, keepdims=True), 1e-6)
        if normal_space == 'tangent':
            Nwx = n_raw[:, :, 0] * Tx + n_raw[:, :, 1] * Bx - n_raw[:, :, 2] * dx
            Nwy = n_raw[:, :, 0] * Ty + n_raw[:, :, 1] * By - n_raw[:, :, 2] * dy
            Nwz = n_raw[:, :, 0] * Tz + n_raw[:, :, 1] * Bz - n_raw[:, :, 2] * dz
            Nw = np.stack([Nwx, Nwy, Nwz], axis=-1)
        else:
            Nw = n_raw
        Nw /= np.maximum(np.linalg.norm(Nw, axis=-1, keepdims=True), 1e-6)
        # Smooth normals so plank bevels & narrow window moldings merge into their dominant architectural plane
        sm = max(2.0, 8.0 * scale)
        den_n = np.maximum(gauss_sep(vm_s, sm, sm), 1e-6)
        Nw_s = np.stack([gauss_sep(Nw[:, :, c] * vm_s, sm, sm) / den_n for c in range(3)], axis=-1)
        Nw_s /= np.maximum(np.linalg.norm(Nw_s, axis=-1, keepdims=True), 1e-6)

        dirs = np.array([
            [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
            [1, 1, 1], [-1, 1, 1], [1, -1, 1], [-1, -1, 1],
            [1, 1, -1], [-1, 1, -1], [1, -1, -1], [-1, -1, -1],
        ], dtype=np.float64)
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    else:
        dirs = [None]

    a_num = np.zeros((hs, ws, 3), dtype=np.float64)
    a_den = np.zeros((hs, ws), dtype=np.float64)

    for cdir in dirs:
        if cdir is not None:
            dot = np.clip(Nw_s[:, :, 0] * cdir[0] + Nw_s[:, :, 1] * cdir[1] + Nw_s[:, :, 2] * cdir[2], 0.0, 1.0)
            w = (dot ** normal_sharpness) * vm_s
            if w.max() < 1e-3:
                continue
        else:
            w = vm_s

        M00 = gauss_sep(w * dd[0], sx, sy) + reg
        M01 = gauss_sep(w * dd[1], sx, sy)
        M02 = gauss_sep(w * dd[2], sx, sy)
        M11 = gauss_sep(w * dd[3], sx, sy) + reg
        M12 = gauss_sep(w * dd[4], sx, sy)
        M22 = gauss_sep(w * dd[5], sx, sy) + reg
        b0 = gauss_sep(w * dy_vec[0], sx, sy)
        b1 = gauss_sep(w * dy_vec[1], sx, sy)
        b2 = gauss_sep(w * dy_vec[2], sx, sy)

        c00 = M11 * M22 - M12 * M12
        c01 = -(M01 * M22 - M12 * M02)
        c02 = M01 * M12 - M11 * M02
        c11 = M00 * M22 - M02 * M02
        c12 = -(M00 * M12 - M01 * M02)
        c22 = M00 * M11 - M01 * M01
        det = M00 * c00 + M01 * c01 + M02 * c02
        det_safe = np.where(np.abs(det) > 1e-12, det, 1.0)

        a0 = (c00 * b0 + c01 * b1 + c02 * b2) / det_safe
        a1 = (c01 * b0 + c11 * b1 + c12 * b2) / det_safe
        a2 = (c02 * b0 + c12 * b1 + c22 * b2) / det_safe
        pred = a0 * dx + a1 * dy + a2 * dz
        valid = (np.abs(det) > 1e-10) & (pred > 1.0 / max_r) & (pred < 1.0 / min_r)
        ww = np.where(valid, w, 0.0)
        a_num[:, :, 0] += ww * a0
        a_num[:, :, 1] += ww * a1
        a_num[:, :, 2] += ww * a2
        a_den += ww

    # Upsample smooth plane field a(u,v) to full resolution & evaluate exact inv_r = a . d
    has_a = a_den > 1e-4
    a_lo = np.zeros((hs, ws, 3), dtype=np.float64)
    for c in range(3):
        a_lo[:, :, c] = np.where(has_a, a_num[:, :, c] / np.maximum(a_den, 1e-8), 0.0)
        # Smooth plane coefficients slightly so adjacent planes meet with C2 continuity
        a_lo[:, :, c] = gauss_sep(a_lo[:, :, c], max(1.0, 2.5 * scale), max(1.0, 2.5 * scale)) / np.maximum(
            gauss_sep(has_a.astype(np.float64), max(1.0, 2.5 * scale), max(1.0, 2.5 * scale)), 1e-6
        )

    # Upsample plane vectors bilinearly (exact on every flat plane!)
    (Dfx, Dfy, Dfz), _, _ = ray_basis(H, W)
    a_hi = np.zeros((H, W, 3), dtype=np.float64)
    for c in range(3):
        a_hi[:, :, c] = np.array(Image.fromarray(a_lo[:, :, c].astype(np.float32)).resize((W, H), Image.Resampling.BILINEAR), dtype=np.float64)
    den_hi = np.array(Image.fromarray(has_a.astype(np.float32)).resize((W, H), Image.Resampling.BILINEAR), dtype=np.float64)

    pred_hi = a_hi[:, :, 0] * Dfx + a_hi[:, :, 1] * Dfy + a_hi[:, :, 2] * Dfz
    pred_hi = np.clip(pred_hi, 1.0 / max_r, 1.0 / min_r)
    inv_out = np.where(den_hi > 0.25, pred_hi, inv_raw)
    if polish > 0.1:
        inv_out = gauss_sep(inv_out, polish, polish)
    return np.clip(inv_out, 1.0 / max_r, 1.0 / min_r)


def sharp_bilateral_inv_depth(inv_raw, normal_rgb=None, normal_space='tangent', valid_mask=None,
                              rad=6, sig_s=4.0, sig_d=0.045, sig_n=0.35, min_r=0.8, max_r=45.0):
    """
    Fast separable Joint Normal + Depth Bilateral Filter in inverse-depth (1/r) space.
    Flattens micro-ripples (+-2-6 cm wood grain / shading jitter) on flat walls and floors
    while strictly stopping at depth discontinuities (sig_d) and 90-degree corners (sig_n)
    so foreground furniture, trees, and railings keep razor-sharp 3D stereo silhouettes in VR.
    """
    H, W = inv_raw.shape
    (dx, dy, dz), (Tx, Ty, Tz), (Bx, By, Bz) = ray_basis(H, W)
    if normal_rgb is not None:
        n_im = Image.fromarray(normal_rgb).convert('RGB').resize((W, H), Image.Resampling.BOX)
        nt = np.array(n_im, dtype=np.float64) / 127.5 - 1.0
        nt /= np.maximum(np.linalg.norm(nt, axis=-1, keepdims=True), 1e-6)
        if normal_space == 'tangent':
            Nw = np.stack([
                nt[:, :, 0] * Tx + nt[:, :, 1] * Bx - nt[:, :, 2] * dx,
                nt[:, :, 0] * Ty + nt[:, :, 1] * By - nt[:, :, 2] * dy,
                nt[:, :, 0] * Tz + nt[:, :, 1] * Bz - nt[:, :, 2] * dz,
            ], axis=-1)
        else:
            Nw = nt
        Nw /= np.maximum(np.linalg.norm(Nw, axis=-1, keepdims=True), 1e-6)
    else:
        Nw = None

    vm = np.ones((H, W), dtype=np.float64) if valid_mask is None else valid_mask.astype(np.float64)

    def pass_1d(arr, axis):
        num = np.zeros((H, W), dtype=np.float64)
        den = np.zeros((H, W), dtype=np.float64)
        for o in range(-rad, rad + 1):
            ws = np.exp(-0.5 * (o / sig_s) ** 2)
            if axis == 1:
                a_s = np.roll(arr, o, axis=1)
                v_s = np.roll(vm, o, axis=1)
                n_s = np.roll(Nw, o, axis=1) if Nw is not None else None
            else:
                if o == 0:
                    a_s, v_s, n_s = arr, vm, Nw
                elif o > 0:
                    a_s = np.concatenate([np.repeat(arr[:1], o, axis=0), arr[:-o]], axis=0)
                    v_s = np.concatenate([np.repeat(vm[:1], o, axis=0), vm[:-o]], axis=0)
                    n_s = np.concatenate([np.repeat(Nw[:1], o, axis=0), Nw[:-o]], axis=0) if Nw is not None else None
                else:
                    k = -o
                    a_s = np.concatenate([arr[k:], np.repeat(arr[-1:], k, axis=0)], axis=0)
                    v_s = np.concatenate([vm[k:], np.repeat(vm[-1:], k, axis=0)], axis=0)
                    n_s = np.concatenate([Nw[k:], np.repeat(Nw[-1:], k, axis=0)], axis=0) if Nw is not None else None
            wd = np.exp(-0.5 * ((a_s - arr) / sig_d) ** 2)
            wn = np.exp(-0.5 * np.sum((n_s - Nw) ** 2, axis=-1) / (sig_n ** 2)) if Nw is not None else 1.0
            w = ws * wd * wn * v_s
            num += w * a_s
            den += w
        return np.where(den > 1e-6, num / np.maximum(den, 1e-8), arr)

    out = pass_1d(pass_1d(inv_raw, 1), 0)
    out = pass_1d(pass_1d(out, 1), 0)
    return np.clip(out, 1.0 / max_r, 1.0 / min_r)


def planar_sharp_inv_depth(inv_raw, normal_rgb=None, normal_space='tangent', valid_mask=None,
                           sigma=22.0, sig_d=0.055, strata=10, normal_sharpness=6.0,
                           min_r=0.8, max_r=45.0):
    """
    Depth-Stratified Normal-Guided 3D Plane Guided Filter (Bilateral-Grid 3D Plane Fit).
    Combines wide-window 3D plane fitting (inv_r = a . d, eliminating straight-line wobble on
    walls, floors, ceilings, and window frames to <0.5mm) with depth-stratum edge stopping
    (preserving razor-sharp 3D stereo silhouettes around foreground furniture, pillars, and trees).
    """
    H, W = inv_raw.shape
    hs, ws = max(128, H // 2), max(256, W // 2)
    scale = ws / float(W)
    inv_s = np.array(Image.fromarray(inv_raw.astype(np.float32)).resize((ws, hs), Image.Resampling.BOX), dtype=np.float64)
    if valid_mask is not None:
        vm_s = np.clip(np.array(Image.fromarray(valid_mask.astype(np.float32)).resize((ws, hs), Image.Resampling.BOX), dtype=np.float64), 0.0, 1.0)
    else:
        vm_s = np.ones((hs, ws), dtype=np.float64)

    (dx, dy, dz), (Tx, Ty, Tz), (Bx, By, Bz) = ray_basis(hs, ws)
    sx = sy = sigma * scale
    reg = 1e-5
    dd = [dx * dx, dx * dy, dx * dz, dy * dy, dy * dz, dz * dz]
    dy_vec = [dx * inv_s, dy * inv_s, dz * inv_s]

    if normal_rgb is not None:
        n_im = Image.fromarray(normal_rgb).convert('RGB').resize((ws, hs), Image.Resampling.BOX)
        n_raw = np.array(n_im, dtype=np.float64) / 127.5 - 1.0
        n_raw /= np.maximum(np.linalg.norm(n_raw, axis=-1, keepdims=True), 1e-6)
        if normal_space == 'tangent':
            Nw = np.stack([
                n_raw[:, :, 0] * Tx + n_raw[:, :, 1] * Bx - n_raw[:, :, 2] * dx,
                n_raw[:, :, 0] * Ty + n_raw[:, :, 1] * By - n_raw[:, :, 2] * dy,
                n_raw[:, :, 0] * Tz + n_raw[:, :, 1] * Bz - n_raw[:, :, 2] * dz,
            ], axis=-1)
        else:
            Nw = n_raw
        Nw /= np.maximum(np.linalg.norm(Nw, axis=-1, keepdims=True), 1e-6)
        # 6 cardinal axis plane clusters (+X/-X/+Y/-Y/+Z/-Z) keep architectural walls/floors/ceilings razor-flat
        dirs = np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]], dtype=np.float64)
    else:
        Nw = None
        dirs = [None]

    # Build overlapping inverse-depth strata spanning valid pixels
    v_vals = inv_s[vm_s > 0.5]
    lo = float(np.percentile(v_vals, 1)) if v_vals.size else 1.0 / max_r
    hi = float(np.percentile(v_vals, 99.5)) if v_vals.size else 1.0 / min_r
    centers = np.linspace(lo, max(hi, lo + 0.05), strata)

    a_num = np.zeros((hs, ws, 3), dtype=np.float64)
    a_den = np.zeros((hs, ws), dtype=np.float64)

    for ck in centers:
        wd = np.exp(-0.5 * ((inv_s - ck) / sig_d) ** 2) * vm_s
        if wd.max() < 1e-3:
            continue
        for cdir in dirs:
            if cdir is not None:
                dot = np.clip(Nw[:, :, 0] * cdir[0] + Nw[:, :, 1] * cdir[1] + Nw[:, :, 2] * cdir[2], 0.0, 1.0)
                w = (dot ** normal_sharpness) * wd
                if w.max() < 1e-3:
                    continue
            else:
                w = wd

            M00 = gauss_sep(w * dd[0], sx, sy) + reg
            M01 = gauss_sep(w * dd[1], sx, sy)
            M02 = gauss_sep(w * dd[2], sx, sy)
            M11 = gauss_sep(w * dd[3], sx, sy) + reg
            M12 = gauss_sep(w * dd[4], sx, sy)
            M22 = gauss_sep(w * dd[5], sx, sy) + reg
            b0 = gauss_sep(w * dy_vec[0], sx, sy)
            b1 = gauss_sep(w * dy_vec[1], sx, sy)
            b2 = gauss_sep(w * dy_vec[2], sx, sy)

            c00 = M11 * M22 - M12 * M12
            c01 = -(M01 * M22 - M12 * M02)
            c02 = M01 * M12 - M11 * M02
            c11 = M00 * M22 - M02 * M02
            c12 = -(M00 * M12 - M01 * M02)
            c22 = M00 * M11 - M01 * M01
            det = M00 * c00 + M01 * c01 + M02 * c02
            det_safe = np.where(np.abs(det) > 1e-12, det, 1.0)

            a0 = (c00 * b0 + c01 * b1 + c02 * b2) / det_safe
            a1 = (c01 * b0 + c11 * b1 + c12 * b2) / det_safe
            a2 = (c02 * b0 + c12 * b1 + c22 * b2) / det_safe
            pred = a0 * dx + a1 * dy + a2 * dz
            valid = (np.abs(det) > 1e-10) & (pred > 1.0 / max_r) & (pred < 1.0 / min_r)
            ww = np.where(valid, w, 0.0)
            a_num[:, :, 0] += ww * a0
            a_num[:, :, 1] += ww * a1
            a_num[:, :, 2] += ww * a2
            a_den += ww

    has_a = a_den > 1e-4
    a_lo = np.zeros((hs, ws, 3), dtype=np.float64)
    for c in range(3):
        a_lo[:, :, c] = np.where(has_a, a_num[:, :, c] / np.maximum(a_den, 1e-8), 0.0)

    # Evaluate plane fit at full resolution while keeping sharp silhouettes from full-res inv_raw
    (Dfx, Dfy, Dfz), _, _ = ray_basis(H, W)
    a_hi = np.zeros((H, W, 3), dtype=np.float64)
    for c in range(3):
        a_hi[:, :, c] = np.array(Image.fromarray(a_lo[:, :, c].astype(np.float32)).resize((W, H), Image.Resampling.BILINEAR), dtype=np.float64)
    den_hi = np.array(Image.fromarray(has_a.astype(np.float32)).resize((W, H), Image.Resampling.BILINEAR), dtype=np.float64)
    pred_hi = np.clip(a_hi[:, :, 0] * Dfx + a_hi[:, :, 1] * Dfy + a_hi[:, :, 2] * Dfz, 1.0 / max_r, 1.0 / min_r)

    # Only adopt plane where pixel belongs to the same depth layer (stops 1-px silhouette haloing!)
    diff = np.abs(pred_hi - inv_raw)
    trust = (den_hi > 0.5) * np.exp(-0.5 * (diff / (sig_d * 1.4)) ** 2)
    inv_out = trust * pred_hi + (1.0 - trust) * inv_raw
    # Light edge-preserving bilateral polish (rad=3) removes any 1-px seam between strata
    inv_out = sharp_bilateral_inv_depth(inv_out, normal_rgb, normal_space=normal_space, valid_mask=valid_mask,
                                        rad=3, sig_s=2.0, sig_d=sig_d * 0.85, sig_n=0.45, min_r=min_r, max_r=max_r)
    return np.clip(inv_out, 1.0 / max_r, 1.0 / min_r)


def load_rg16(path):
    arr = np.array(Image.open(path))
    return (arr[:, :, 0].astype(np.float64) * 256.0 + arr[:, :, 1].astype(np.float64)) / 45874.5


def save_rg16(path, inv_r):
    q = np.clip(np.round(inv_r * 45874.5), 0, 65535).astype(np.uint16)
    rgb = np.stack([(q >> 8).astype(np.uint8), (q & 255).astype(np.uint8), np.zeros_like(q, dtype=np.uint8)], axis=-1)
    Image.fromarray(rgb, mode='RGB').save(path, optimize=True)


def main():
    ap = argparse.ArgumentParser(description='Depth-stratified 3D Plane Guided Filter for wobble-free 6DoF 360° VR depth')
    ap.add_argument('--in', dest='inp', required=True, help='Input 16-bit RG inverse-depth PNG')
    ap.add_argument('--out', required=True, help='Output regularized 16-bit RG inverse-depth PNG')
    ap.add_argument('--normal', help='Optional 360° normal map (tangent or world space RGB)')
    ap.add_argument('--normal-space', choices=['tangent', 'world'], default='tangent')
    ap.add_argument('--mode', choices=['hybrid', 'bilateral', 'plane'], default='hybrid',
                    help='hybrid (depth-stratified 3D planes: razor-straight walls + sharp 3D silhouettes, default), bilateral, or plane')
    ap.add_argument('--rad', type=int, default=6, help='Bilateral filter radius in pixels (default: 6)')
    ap.add_argument('--sig-s', type=float, default=4.0, help='Bilateral spatial sigma (default: 4.0)')
    ap.add_argument('--sig-d', type=float, default=0.055, help='Inverse-depth edge-stop sigma (default: 0.055)')
    ap.add_argument('--sig-n', type=float, default=0.35, help='Bilateral normal edge-stop sigma (default: 0.35)')
    ap.add_argument('--sigma', type=float, default=22.0, help='3D plane window sigma (default: 22)')
    ap.add_argument('--strata', type=int, default=10, help='Hybrid mode inverse-depth strata count (default: 10)')
    ap.add_argument('--sharpness', type=float, default=6.0, help='Normal selectivity power (default: 6)')
    ap.add_argument('--polish', type=float, default=3.2, help='Plane mode final C2 smoothing sigma (default: 3.2)')
    ap.add_argument('--min-r', type=float, default=0.8)
    ap.add_argument('--max-r', type=float, default=45.0)
    args = ap.parse_args()

    t0 = time.time()
    inv_raw = load_rg16(args.inp)
    norm_rgb = np.array(Image.open(args.normal).convert('RGB')) if args.normal else None
    if args.mode == 'hybrid':
        inv_out = planar_sharp_inv_depth(
            inv_raw, norm_rgb, normal_space=args.normal_space,
            sigma=args.sigma, sig_d=args.sig_d, strata=args.strata,
            normal_sharpness=args.sharpness, min_r=args.min_r, max_r=args.max_r,
        )
    elif args.mode == 'bilateral':
        inv_out = sharp_bilateral_inv_depth(
            inv_raw, norm_rgb, normal_space=args.normal_space,
            rad=args.rad, sig_s=args.sig_s, sig_d=args.sig_d, sig_n=args.sig_n,
            min_r=args.min_r, max_r=args.max_r,
        )
    else:
        inv_out = planarize_inv_depth(
            inv_raw, norm_rgb, normal_space=args.normal_space,
            sigma=args.sigma, normal_sharpness=args.sharpness,
            polish=args.polish, min_r=args.min_r, max_r=args.max_r,
        )
    save_rg16(args.out, inv_out)
    r0 = 1.0 / np.maximum(inv_raw, 1.0 / args.max_r)
    r1 = 1.0 / np.maximum(inv_out, 1.0 / args.max_r)
    print(f'wrote {args.out} ({args.mode}) in {time.time() - t0:.2f}s (median |dr|={np.median(np.abs(r1 - r0)) * 1000:.1f}mm)')


if __name__ == '__main__':
    main()
