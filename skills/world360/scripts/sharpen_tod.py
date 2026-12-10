#!/usr/bin/env python3
"""
Emissive-safe frequency-separation 8K micro-detail transfer from a razor-sharp Day master
into pixel-aligned relit variations (Morning, Dusk, Evening, etc.).

Transfers fine architectural/surface micro-albedo while automatically masking off:
  - Sky gradients (via optional --life / --seg mask)
  - Newly glowing night lights, lamps, sunset highlights (anywhere relit > Day)
  - Water reflections (gentler blend)

Pure NumPy + Pillow.

Usage:
  python3 sharpen_tod.py --day out/8k.webp --tod out/dusk-8k.webp --out out/dusk-8k.webp
                         [--out-2k out/dusk-2k.webp] [--life out/life.png] [--strength 0.85]
"""
import argparse, os, numpy as np
from PIL import Image, ImageFilter

Image.MAX_IMAGE_PIXELS = None


def blur_f(a, sigma):
    """Fast Pillow Gaussian blur on float32 2D or 3D image (normalized 0..255)."""
    if a.ndim == 2:
        return np.asarray(
            Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(sigma)),
            dtype=np.float32,
        )
    return np.asarray(
        Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(sigma)),
        dtype=np.float32,
    )


def lap_std(rgb):
    h, w = rgb.shape[:2]
    g = (0.299 * rgb[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4, 0]
         + 0.587 * rgb[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4, 1]
         + 0.114 * rgb[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4, 2]).astype(np.float32)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.std())


def transfer_hf(day_rgb, tod_rgb, sky_mask, water_mask, strength=0.88, sigma=4.5):
    d = day_rgb.astype(np.float32)
    t = tod_rgb.astype(np.float32)
    ld = 0.299 * d[:, :, 0] + 0.587 * d[:, :, 1] + 0.114 * d[:, :, 2]
    lt = 0.299 * t[:, :, 0] + 0.587 * t[:, :, 1] + 0.114 * t[:, :, 2]
    bd = blur_f(ld, sigma)
    bt = blur_f(lt, sigma)

    # Protect newly glowing night lights / sunlit highlights where relit is brighter than Day
    em = np.clip((lt - ld * 1.10 - 14.0) / 30.0, 0.0, 1.0)
    em = blur_f(em * 255.0, 2.0) / 255.0

    w = np.full_like(ld, strength) * (1.0 - sky_mask) * (1.0 - em) * (1.0 - 0.45 * water_mask)

    eps = 12.0
    rat_d = (ld + eps) / (bd + eps)
    rat_t = (lt + eps) / (bt + eps)
    rat_out = rat_t * (1.0 - w) + rat_d * w
    l_out = bt * rat_out
    gain = np.clip((l_out + 4.0) / (lt + 4.0), 0.48, 1.75)
    out = t * gain[:, :, None]

    # Subtle high-frequency chroma micro-detail scaled by local lighting ratio
    cd = d - blur_f(d, 3.0)
    ct = t - blur_f(t, 3.0)
    cd -= (0.299 * cd[:, :, 0] + 0.587 * cd[:, :, 1] + 0.114 * cd[:, :, 2])[:, :, None]
    ct -= (0.299 * ct[:, :, 0] + 0.587 * ct[:, :, 1] + 0.114 * ct[:, :, 2])[:, :, None]
    lscale = np.clip((bt + 8.0) / (bd + 8.0), 0.15, 1.05)
    out += (cd * lscale[:, :, None] - ct) * (0.38 * w[:, :, None])
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description='Transfer 8K micro-detail from Day master to a relit panorama.')
    ap.add_argument('--day', required=True, help='Sharp Day 8K master panorama')
    ap.add_argument('--tod', required=True, help='Pixel-aligned relit panorama (Morning/Dusk/Evening)')
    ap.add_argument('--out', required=True, help='Output sharpened 8K path')
    ap.add_argument('--out-2k', help='Optional 2048x1024 output path')
    ap.add_argument('--life', help='Optional life.png (R=sky, B=water) mask')
    ap.add_argument('--strength', type=float, default=0.88, help='Detail transfer strength 0..1 (default 0.88)')
    ap.add_argument('--quality', type=int, default=90, help='WebP/JPEG quality (default 90)')
    args = ap.parse_args()

    day = np.asarray(Image.open(args.day).convert('RGB'))
    H, W = day.shape[:2]
    tod = np.asarray(Image.open(args.tod).convert('RGB').resize((W, H), Image.Resampling.LANCZOS))

    if args.life and os.path.exists(args.life):
        lf = np.asarray(Image.open(args.life).convert('RGB').resize((W, H), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        sky_m = blur_f(np.clip(lf[:, :, 0] * 1.2, 0, 1) * 255.0, 3.0) / 255.0
        wat_m = blur_f(np.clip(lf[:, :, 2] * 1.2, 0, 1) * 255.0, 3.0) / 255.0
    else:
        sky_m = np.zeros((H, W), dtype=np.float32)
        wat_m = np.zeros((H, W), dtype=np.float32)

    s0 = lap_std(tod)
    out = transfer_hf(day, tod, sky_m, wat_m, strength=args.strength)
    s1 = lap_std(out)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    im = Image.fromarray(out)
    ext = os.path.splitext(args.out)[1].lower()
    if ext == '.webp':
        im.save(args.out, 'WEBP', quality=args.quality, method=4)
    elif ext in ('.jpg', '.jpeg'):
        im.save(args.out, 'JPEG', quality=args.quality, subsampling=0)
    else:
        im.save(args.out)

    if args.out_2k:
        im.resize((2048, 1024), Image.Resampling.LANCZOS).save(args.out_2k, 'WEBP', quality=86, method=4)
    print(f'wrote {args.out} | lap_std {s0:.1f} -> {s1:.1f}')


if __name__ == '__main__':
    main()
