#!/usr/bin/env python3
"""
Isotropic FAR-ONLY multi-scale pull-push background extender for watertight 360-degree VR stereo relief.

Seeds the inpainting pyramid strictly from true far-side background pixels (zero weight on near
foreground occluders like sills, columns, trees, or walls) so distant sky, skyline, sea, or mountains
extend smoothly behind foreground silhouettes with zero diagonal streaks and zero color bleed
when the viewer leans sideways in VR.

Pure NumPy + Pillow.

Usage:
  python3 fill_360.py --in out/2k.webp --depth out/depth.png --out out/fill.webp
"""
import argparse, os, numpy as np
from PIL import Image, ImageFilter


def max_f(a, k=5):
    hd, wd = a.shape
    p = k // 2
    ap = np.pad(a, ((p, p), (p, p)), mode='edge')
    ap[:, :p] = ap[:, wd : wd + p]
    ap[:, wd + p :] = ap[:, p : 2 * p]
    out = a.copy()
    for dy in range(k):
        for dx in range(k):
            out = np.maximum(out, ap[dy : dy + hd, dx : dx + wd])
    return out


def min_f(a, k=5):
    hd, wd = a.shape
    p = k // 2
    ap = np.pad(a, ((p, p), (p, p)), mode='edge')
    ap[:, :p] = ap[:, wd : wd + p]
    ap[:, wd + p :] = ap[:, p : 2 * p]
    out = a.copy()
    for dy in range(k):
        for dx in range(k):
            out = np.minimum(out, ap[dy : dy + hd, dx : dx + wd])
    return out


def down(a):
    return 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])


def up_wrap(a):
    h2, w2 = a.shape[0] * 2, a.shape[1] * 2
    if a.ndim == 3:
        chs = []
        for c in range(a.shape[2]):
            ch = np.pad(a[:, :, c], ((0, 0), (1, 1)), mode='wrap')
            u = np.asarray(Image.fromarray(ch, 'F').resize((w2 + 4, h2), Image.Resampling.BILINEAR))
            chs.append(u[:, 2 : w2 + 2])
        return np.stack(chs, -1)
    ch = np.pad(a, ((0, 0), (1, 1)), mode='wrap')
    u = np.asarray(Image.fromarray(ch, 'F').resize((w2 + 4, h2), Image.Resampling.BILINEAR))
    return u[:, 2 : w2 + 2]


def main():
    ap = argparse.ArgumentParser(description='Generate far-only pull-push fill map for 360 VR stereo lean parallax.')
    ap.add_argument('--in', dest='src', required=True, help='Input 2K or 8K panorama')
    ap.add_argument('--depth', required=True, help='Input 1024x512 16-bit RG depth.png')
    ap.add_argument('--out', required=True, help='Output 2048x1024 fill.webp/png')
    args = ap.parse_args()

    W, H = 2048, 1024
    wd, hd = 1024, 512
    img_hi = np.asarray(Image.open(args.src).convert('RGB').resize((W, H), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    img = np.asarray(Image.open(args.src).convert('RGB').resize((wd, hd), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    d_im = np.asarray(Image.open(args.depth).convert('RGB').resize((wd, hd), Image.Resampling.BILINEAR))
    inv_raw = (d_im[:, :, 0].astype(np.float32) * 256.0 + d_im[:, :, 1].astype(np.float32)) / 45874.5
    r = 1.0 / np.maximum(inv_raw, 1.0 / 45.0)

    r_max = max_f(r, 7)
    r_min = min_f(r, 7)
    cliff = r_max > (r_min * 1.38)
    near_seed = cliff & (r < r_max * 0.78)

    near_all = near_seed.copy()
    far_ref = np.where(near_seed, r_max, 0.0)
    for _ in range(48):
        nd = max_f(near_all.astype(np.float32), 3) > 0.5
        fd = max_f(far_ref, 3)
        can = nd & (~near_all) & (r < fd * 0.78)
        if not can.any():
            break
        near_all = near_all | can
        far_ref = np.where(can, fd, far_ref)

    bad_fringe = max_f(near_seed.astype(np.float32), 7) > 0.5
    far_valid = ((~near_all) & (~(bad_fringe & (r < r_max * 0.88)))).astype(np.float32)

    lv = [(img * far_valid[:, :, None], far_valid)]
    while lv[-1][1].shape[0] > 4:
        cw, wt = lv[-1]
        lv.append((down(cw), down(wt)))

    cw, wt = lv[-1]
    col = cw / np.maximum(wt[:, :, None], 1e-6)
    for cw, wt in reversed(lv[:-1]):
        u = up_wrap(col)
        k = np.clip(wt * 2.0, 0.0, 1.0)[:, :, None]
        here = cw / np.maximum(wt[:, :, None], 1e-6)
        col = np.where(wt[:, :, None] > 1e-5, here * k + u * (1.0 - k), u)

    col_2k = np.asarray(
        Image.fromarray(np.clip(col * 255.0, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.5)).resize((W, H), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    mask_near = 1.0 - far_valid
    mask_2k = np.asarray(
        Image.fromarray((mask_near * 255.0).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2.5)).resize((W, H), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0

    out = img_hi * (1.0 - mask_2k[:, :, None]) + col_2k * mask_2k[:, :, None]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    im_out = Image.fromarray(np.clip(out * 255.0, 0, 255).astype(np.uint8))
    if args.out.lower().endswith('.webp'):
        im_out.save(args.out, 'WEBP', quality=80, method=5)
    else:
        im_out.save(args.out)
    print(f'wrote {args.out} (far-only fill: {mask_near.mean()*100:.1f}%)')


if __name__ == '__main__':
    main()
