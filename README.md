# world360

Turn any prompt — or any existing 360° photo — into a production-ready **8K (`8192×4096`) VR & 3D environment pack** directly from your AI coding agent (`/world360`).

Built for **VR headsets** (Quest 3, Vision Pro, PCVR), **WebXR / Three.js**, **Blender**, **Unity**, **Unreal Engine**, and **Godot**.

## What it produces

| Output | Format | Ready for |
| --- | --- | --- |
| **8K & 2K 360° Panorama** | `8192×4096` & `2048×1024` seamless WebP/PNG (`0.0` wrap seam) | VR domes, WebXR, Three.js, Unity, Unreal, Godot |
| **Pixel-Locked Relighting** | Matching 8K **Morning / Day / Dusk / Evening** (or weather/mood) | Smooth Time-of-Day transitions with zero geometry shift |
| **3D Stereo Depth** | `depth.png` (16-bit RG inverse-depth) + `depth-gray.png` (16-bit grayscale) | Calibrated 28-view Depth Anything V2 with zero-warp window & facade plane fixes |
| **360° Surface Normals** | `normal.png` (tangent-space or world-space RGB) | Real-time relighting, shader bounce light, 3D displacement |
| **Far-Only Parallax Fill** | `fill.webp` (isotropic multi-scale pull-push) | Watertight VR head-lean parallax without edge smear or holes |
| **Emissive Glow & Sky Masks** | `glow.png` (lit windows/lamps) + `life.png` (sky above horizon) | Night bloom, Emission shaders, animated clouds |
| **6-Face Skybox Cubemap** | `skybox/{px,nx,py,ny,pz,nz}` (`2048×2048` / `4096×4096`) | Three.js `CubeTextureLoader`, Unity, Unreal, Godot |
| **HDRI / IBL Lighting** | `env.hdr` (32-bit Radiance RGBE `.hdr`) | Physically plausible speculars & IBL in Blender, Three.js `RGBELoader`, Unity, Unreal |
| **Browser Viewer** | `viewer.html` (single-file zero-build) | Instant drag-to-orbit inspection in any browser |

## Install

### Agent Skills CLI (Claude Code, Cursor, Codex, Antigravity, Gemini CLI)
```bash
npx skills add rsael/world360
```

### Claude Code Plugin
```bash
git clone https://github.com/rsael/world360.git ~/.claude/plugins/world360
```
Then inside Claude Code:
```
/plugin install ~/.claude/plugins/world360
```

## Provider-Agnostic Setup

`world360` does **not** lock you into one image API. Your agent uses whichever backend you already have:

- **Your agent's built-in or MCP image tool** — works with zero extra API keys.
- **OpenRouter** (`OPENROUTER_API_KEY`) — supports native-8K (`11520×5760` → super-sampled `8192×4096`) via `google/gemini-nano-banana-3` or any `--model`.
- **Google Gemini API** (`GEMINI_API_KEY` or `GOOGLE_API_KEY`) — direct Gemini image generation (`--model` configurable).
- **OpenAI / OpenAI-compatible API** (`OPENAI_API_KEY`, optional `OPENAI_BASE_URL` / `--base-url`).
- **Bring your own 360° photo / render** — skip generation and run seam leveling, relighting, depth, normals, fill, skybox, and `.hdr` export directly.

**Local runtime:**
- **Node.js 20+** (zero npm packages required)
- **Python 3.10+** with `numpy` and `Pillow` (`pip install numpy pillow`)
- **Optional (only for 3D depth & normal maps):** `pip install onnxruntime` (auto-caches Apache-2.0 Depth Anything V2 Base ONNX on first run)

## Example Prompts

```
/world360 generate an 8K 360° alpine glass cabin overlooking snowy peaks, with Morning, Dusk, and Evening relights, stereo depth, normal map, and a 4K .hdr HDRI for Blender.
```

```
/world360 turn my bedroom-360.jpg into a seamless 8K WebXR pack with calibrated depth, tangent-space normals, far-only parallax fill, and a 6-face skybox cubemap.
```

```
/world360 relight my day-8k.png to golden hour and blue-hour night, extract an evening emissive glow map, and export a browser viewer.
```

## What's Inside

```
skills/world360/
  SKILL.md                     # End-to-end agent workflow & CLI instructions
  assets/blank21.png           # Exact 2:1 equirectangular aspect-ratio seed
  references/
    prompting-guide.md         # Positive framing, surgical 8K cleanup, night photography tips
    depth-pitfalls.md          # Eliminating sill warping, skyline ridge fringes & doorway dents
  scripts/
    generate.mjs               # Provider-agnostic generator/relighter (OpenRouter, Gemini, OpenAI, custom URL)
    seam_level.py              # 360° wrap seam leveling (0.0 diff), super-sampled 8K/2K export & diagnostics
    sharpen_tod.py             # Emissive-safe 8K micro-detail transfer for relights
    depth_360.py               # 28-view metric Depth Anything V2, 16-bit RG + grayscale depth, 360° normals, facade plane & window locks
    fill_360.py                # Isotropic far-only multi-scale pull-push background extender
    export_formats.py          # 6-face skybox cubemap, Radiance .hdr HDRI, emissive glow map & HTML viewer
```

## License

MIT
