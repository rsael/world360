#!/usr/bin/env python3
"""
360-degree equirectangular seam leveling, super-sampled 8K/2K export, gentle sky-masked
architectural polish, and diagnostic inspection crops (overview, 1:1 center, wrap seam).

Pure NumPy + Pillow (no OpenCV/SciPy required).

Usage:
  python3 seam_level.py --in day-raw.png --out-8k out/8k.webp [--out-2k out/2k.webp]
                        [--out-png out/8k.png] [--seg seg-raw.png] [--polish 0.22]
                        [--diag-dir out/diag]
"""
import argparse, os, numpy as np
from PIL import Image, ImageFilter

Image.MAX_IMAGE_PIXELS = None


def seam_level(arr, span=360, strip=24, feather=6):
    """Smoothly equalize low-frequency exposure across x=0 <-> x=W-1 and feather the 6px seam."""
    H, W = arr.shape[:2]
    span = min(span, W // 6)
    L = arr[:, :strip].mean(axis=1)
    R = arr[:, -strip:].mean(axis=1)
    diff = R - L
    # 1D vertical Gaussian blur (pure NumPy) so local noise isn't transferred across the seam
    rad = 60
    kx = np.arange(-rad, rad + 1, dtype=np.float32)
    ker = np.exp(-0.5 * (kx / 22.0) ** 2)
    ker /= ker.sum()
    delta = np.stack(
        [np.convolve(np.pad(diff[:, c], rad, mode='edge'), ker, mode='valid') for c in range(3)],
        axis=-1,
    )
    ramp = 0.5 * (1.0 + np.cos(np.linspace(0, np.pi, span, dtype=np.float32)))[None, :, None]
    arr[:, :span] += 0.5 * delta[:, None, :] * ramp
    arr[:, -span:] -= 0.5 * delta[:, None, :] * ramp[:, ::-1, :]

    for i in range(feather):
        t = 0.5 * (1.0 - i / feather)
        a = arr[:, i].copy()
        b = arr[:, W - 1 - i].copy()
        arr[:, i] = a * (1.0 - t) + b * t
        arr[:, W - 1 - i] = b * (1.0 - t) + a * t
    return arr


def gentle_polish(arr, sky_mask=None, amount=0.22, sigma=1.0):
    """Subtle luminance-only micro-contrast polish (zero color shift, zero sky halos)."""
    if amount <= 0:
        return np.clip(arr, 0, 255).astype(np.uint8)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    blur = np.asarray(
        Image.fromarray(np.clip(lum, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(sigma)),
        dtype=np.float32,
    )
    det = lum - blur
    det = np.where(np.abs(det) > 1.2, np.clip(det, -24.0, 24.0), 0.0)
    w = (1.0 - sky_mask) * amount if sky_mask is not None else amount
    l_out = np.clip(lum + det * w, 0.0, 255.0)
    gain = np.clip((l_out + 4.0) / (lum + 4.0), 0.78, 1.30)
    return np.clip(arr * gain[:, :, None], 0, 255).astype(np.uint8)


def save_diag(out, diag_dir, prefix='diag'):
    os.makedirs(diag_dir, exist_ok=True)
    H, W = out.shape[:2]
    im = Image.fromarray(out)
    im.resize((1600, 800), Image.Resampling.LANCZOS).save(os.path.join(diag_dir, f'{prefix}-overview.jpg'), quality=90)
    # 1:1 native pixel crop at center horizon (1000x800)
    cx, cy = W // 2, H // 2
    im.crop((max(0, cx - 500), max(0, cy - 400), min(W, cx + 500), min(H, cy + 400))).save(
        os.path.join(diag_dir, f'{prefix}-1to1.jpg'), quality=92
    )
    # 360-degree wrap seam check (right edge stitched directly next to left edge)
    s = min(400, W // 8)
    seam = np.concatenate([out[H // 4 : 3 * H // 4, -s:], out[H // 4 : 3 * H // 4, :s]], axis=1)
    Image.fromarray(seam).resize((720, 860), Image.Resampling.LANCZOS).save(
        os.path.join(diag_dir, f'{prefix}-seam.jpg'), quality=90
    )


def main():
    ap = argparse.ArgumentParser(description='Seam-level and export 8K/2K 360° equirectangular panorama.')
    ap.add_argument('--in', dest='src', required=True, help='Input raw panorama (e.g. 11520x5760 PNG)')
    ap.add_argument('--out-8k', help='Output 8192x4096 WebP/PNG/JPG path')
    ap.add_argument('--out-2k', help='Optional 2048x1024 preview WebP/PNG/JPG path')
    ap.add_argument('--out-png', help='Optional lossless 8192x4096 PNG master path')
    ap.add_argument('--width', type=int, default=8192, help='Target width (default 8192; height = width/2)')
    ap.add_argument('--quality', type=int, default=90, help='WebP/JPEG quality for 8K output (default 90)')
    ap.add_argument('--polish', type=float, default=0.22, help='Gentle unsharp amount (default 0.22; 0 to disable)')
    ap.add_argument('--seg', help='Optional semantic mask (red=sky) to protect sky gradients from polish')
    ap.add_argument('--diag-dir', help='Optional directory to write overview, 1:1 crop, and wrap-seam diagnostics')
    ap.add_argument('--diag-prefix', default='diag', help='Filename prefix for diagnostic images')
    args = ap.parse_args()

    W = args.width
    H = W // 2
    im = Image.open(args.src).convert('RGB')
    orig_size = im.size
    if orig_size != (W, H):
        im = im.resize((W, H), Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.float32).copy()
    before_diff = float(np.abs(arr[:, 0] - arr[:, -1]).mean())

    arr = seam_level(arr)

    sky_mask = None
    if args.seg:
        seg = np.asarray(Image.open(args.seg).convert('RGB').resize((W, H), Image.Resampling.BILINEAR), dtype=np.float32)
        yy = np.arange(H)[:, None]
        sky_mask = ((seg[:, :, 0] > 150) & (seg[:, :, 2] < 100) & (yy <= H // 2 + 8)).astype(np.float32)

    out = gentle_polish(arr, sky_mask=sky_mask, amount=args.polish)
    after_diff = float(np.abs(out[:, 0].astype(np.float32) - out[:, -1].astype(np.float32)).mean())

    def save_img(img_pil, path, q):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        ext = os.path.splitext(path)[1].lower()
        if ext == '.webp':
            img_pil.save(path, 'WEBP', quality=q, method=4)
        elif ext in ('.jpg', '.jpeg'):
            img_pil.save(path, 'JPEG', quality=q, subsampling=0)
        else:
            img_pil.save(path)

    out_pil = Image.fromarray(out)
    if args.out_8k:
        save_img(out_pil, args.out_8k, args.quality)
        sz = os.path.getsize(args.out_8k) / 1024 / 1024
        print(f'wrote {args.out_8k} ({W}x{H}, {sz:.2f} MB) | src={orig_size[0]}x{orig_size[1]} | seam diff {before_diff:.2f} -> {after_diff:.2f}')
    if args.out_png:
        save_img(out_pil, args.out_png, 100)
    if args.out_2k:
        save_img(out_pil.resize((2048, 1024), Image.Resampling.LANCZOS), args.out_2k, min(args.quality, 86))
    if args.diag_dir:
        save_diag(out, args.diag_dir, args.diag_prefix)
        print(f'diagnostics written to {args.diag_dir}/')


if __name__ == '__main__':
    main()
