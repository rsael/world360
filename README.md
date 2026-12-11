# world360

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Live 8K 6DoF Demo](https://img.shields.io/badge/Live_Demo-sael.net%2Fworld360-0b66c3)](https://sael.net/world360)

Turn any prompt — or any existing 360° photo — into a production-ready **8K (`8192×4096`) 6DoF VR & 3D environment pack** from any AI coding agent (`/world360`).

**[Try the live 8K 6DoF interactive demo → sael.net/world360](https://sael.net/world360)**

![world360 example — 6-map 8K pack: Day 360°, Evening Aurora relight, native-8K 3D Depth, native-8K Surface Normals, Emissive Glow, and cabin-erased 8K Occlusion Fill](examples/nordic-fjord-cabin/showcase.jpg)

Built for **VR headsets** (Quest 3, Vision Pro, PCVR), **WebXR / Three.js**, **Blender**, **Unity**, **Unreal Engine**, and **Godot**.

## What it produces

| Output | Format | Ready for |
| --- | --- | --- |
| **8K & 2K 360° Panorama** | `8192×4096` & `2048×1024` seamless WebP/PNG (`0.0` wrap seam) | VR domes, WebXR, Three.js, Unity, Unreal, Godot |
| **Pixel-Locked Relighting** | Matching 8K **Morning / Day / Dusk / Evening** (true shadow-reversal relights) | Smooth Time-of-Day transitions with zero geometry shift |
| **3D Stereo Depth** | Native-8K `depth-8k.webp` + planarized 16-bit RG `depth.png` (or offline 28-view ONNX) | Wobble-free 6DoF mesh displacement in browser & VR (`planarize_depth.py`) |
| **360° Surface Normals** | Native-8K `normal-8k.webp` (OpenGL tangent-space or world-space RGB) | Real-time relighting, shader bounce light, normal-guided planar depth |
| **8K Occlusion Fill** | Native-8K cabin/foreground-erased `fill-8k.webp` (or offline pull-push `fill.webp`) | Seamless 6DoF head-lean parallax behind window frames & props |
| **Emissive Glow & Sky Masks** | `glow-4k.webp` (lit windows/fire/aurora) + `life.png` (sky above horizon) | Night bloom, Emission shaders, animated clouds |
| **6-Face Skybox Cubemap** | `skybox/{px,nx,py,ny,pz,nz}` (`2048×2048` / `4096×4096`) | Three.js `CubeTextureLoader`, Unity, Unreal, Godot |
| **HDRI / IBL Lighting** | `env.hdr` (32-bit Radiance RGBE `.hdr`) | Physically plausible speculars & IBL in Blender, Three.js `RGBELoader`, Unity, Unreal |
| **Interactive Split Viewer** | `viewer.html` (single-file zero-build Three.js) | Live 360° orbit with **Single**, draggable **Split Curtain**, and **All Maps** split bands |

## Try the Included Example & Split Viewer

- **Online (full 8K + 6DoF + WebXR VR):** [https://sael.net/world360](https://sael.net/world360)
- **Locally from this repo:** [`examples/nordic-fjord-cabin/`](examples/nordic-fjord-cabin/) includes the complete **native-8K** sample pack (`Day`, `Evening Aurora`, `Depth`, `Normals`, `Glow`, `Fill`, plus planarized 16-bit RG dual-layer depth maps) and a zero-build Three.js **8K 6DoF + WebXR VR** split-map viewer:

```bash
git clone https://github.com/rsael/world360.git
cd world360
npx serve .
```

Then open `http://localhost:3000/examples/nordic-fjord-cabin/` to orbit 360°, feel 6DoF 3D depth parallax, drag the **Split** curtain or toggle **All Maps** across every layer — or open it on a Quest 3 / Vision Pro and press **VR** for native 6DoF stereo WebXR.

## Install the Skill

### Universal Agent Skills CLI (works with Claude Code, Grok Build, Codex, Antigravity, Gemini CLI, and more)
```bash
npx skills add rsael/world360
```

### Manual Install (any Agent Skills-compatible tool)
Clone the repo and copy or symlink `skills/world360/` into your agent's skills directory (for example `~/.agents/skills/world360`, `.claude/skills/world360`, or your editor's local skills folder):

```bash
git clone https://github.com/rsael/world360.git
cp -r world360/skills/world360 ~/.agents/skills/world360
```

## Provider-Agnostic Setup

`world360` does **not** lock you into one API or vendor. Your agent automatically picks whichever backend you already have:

- **Your agent's built-in or MCP image tool** — works with zero extra API keys.
- **OpenRouter** (`OPENROUTER_API_KEY`) — supports native-8K (`11520×5760` → super-sampled `8192×4096`) via `google/gemini-nano-banana-3` or any `--model`.
- **Google Gemini API** (`GEMINI_API_KEY` or `GOOGLE_API_KEY`) — direct Gemini image generation (`--model` configurable).
- **OpenAI / OpenAI-compatible API** (`OPENAI_API_KEY`, optional `OPENAI_BASE_URL` / `--base-url`).
- **Bring your own 360° photo or render** — skip generation and run seam leveling, relighting, depth, normals, fill, skybox, `.hdr`, and split-viewer export directly.

**Local runtime:**
- **Node.js 20+** (zero npm packages required)
- **Python 3.10+** with `numpy` and `Pillow` (`pip install numpy pillow`)
- **Optional (for 3D depth & normal maps):** `pip install onnxruntime` (auto-caches Apache-2.0 Depth Anything V2 Base ONNX on first run)

## Example Prompts

```
/world360 generate an 8K 360° alpine glass cabin overlooking snowy fjords, with Morning, Dusk, and Evening relights, stereo depth, normal map, 4K .hdr HDRI, and an interactive split viewer.
```

```
/world360 turn my studio-360.jpg into a seamless 8K WebXR pack with calibrated 3D depth, tangent-space normals, far-only parallax fill, and a 6-face skybox cubemap.
```

```
/world360 relight my day-8k.png to golden hour and blue-hour night, extract an evening emissive glow map, and build a split-map 360° browser viewer.
```

## Repository Structure

```
skills/world360/
  SKILL.md                     # End-to-end agent workflow & CLI instructions
  assets/blank21.png           # Exact 2:1 equirectangular aspect-ratio seed
  references/
    prompting-guide.md         # Positive framing, surgical 8K cleanup, night craft
    depth-pitfalls.md          # Eliminating sill warping, skyline ridge fringes & doorway dents
  scripts/
    generate.mjs               # Provider-agnostic generator/relighter (OpenRouter, Gemini, OpenAI, custom URL)
    seam_level.py              # 360° wrap seam leveling (0.0 diff), super-sampled 8K/2K export & diagnostics
    sharpen_tod.py             # Emissive-safe 8K micro-detail transfer for relights
    depth_360.py               # 28-view metric Depth Anything V2, 16-bit RG + grayscale depth, 360° normals, facade plane & window locks
    planarize_depth.py         # Normal-guided 3D Plane Guided Filter (1/r = a·d) for wobble-free straight lines in browser & VR
    fill_360.py                # Isotropic far-only multi-scale pull-push background extender
    export_formats.py          # 6-face skybox cubemap, Radiance .hdr HDRI, emissive glow & interactive split-map viewer
examples/
  nordic-fjord-cabin/          # Complete example pack + interactive 360° split-map viewer (index.html)
```

## License

[MIT](LICENSE)
