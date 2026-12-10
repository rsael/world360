#!/usr/bin/env node
/**
 * Provider-agnostic 360-degree equirectangular panorama generator & reference-based relighter/editor.
 *
 * Works with whichever API key you already have (or any custom endpoint via --base-url / --model):
 *   - OpenRouter        (OPENROUTER_API_KEY, default model: google/gemini-nano-banana-3, native 8K 11520x5760)
 *   - Google Gemini API (GEMINI_API_KEY / GOOGLE_API_KEY, default model: gemini-3-pro-image-preview)
 *   - OpenAI Images API (OPENAI_API_KEY, default model: gpt-image-1; supports --base-url for compatible APIs)
 *
 * You can also skip this script entirely if your agent has a built-in/MCP image tool or you bring your own 360° photo.
 *
 * Usage:
 *   node generate.mjs --prompt "..." --out work/day-raw.png [--ref assets/blank21.png] [--size 8K|4K|2K]
 *                     [--provider auto|openrouter|gemini|openai] [--model <id>] [--base-url <url>]
 */
import { readFileSync, writeFileSync, statSync, mkdirSync } from 'node:fs';
import { dirname, extname, resolve, join, basename } from 'node:path';
import { execFileSync } from 'node:child_process';
import { tmpdir } from 'node:os';

function parseArgs(argv) {
  const args = { size: '8K', provider: 'auto' };
  for (let i = 2; i < argv.length; i++) {
    const k = argv[i];
    if (k === '--prompt' || k === '-p') args.prompt = argv[++i];
    else if (k === '--out' || k === '-o') args.out = argv[++i];
    else if (k === '--ref' || k === '-r') args.ref = argv[++i];
    else if (k === '--size' || k === '-s') args.size = argv[++i];
    else if (k === '--model' || k === '-m') args.model = argv[++i];
    else if (k === '--provider') args.provider = argv[++i];
    else if (k === '--base-url') args.baseUrl = argv[++i];
    else if (k === '--help' || k === '-h') {
      console.log(`Usage:
  node generate.mjs --prompt "<text>" --out <file.png> [options]

Options:
  --ref, -r <path>       Reference image (use assets/blank21.png for 2:1 ratio, or a master panorama for edits/relighting)
  --size, -s <size>      Target resolution tier: 8K, 4K, 2K, or WxH (default: 8K)
  --provider <name>      auto | openrouter | gemini | openai (default: auto-detect from env vars)
  --model, -m <id>       Override the model ID for the chosen provider
  --base-url <url>       Custom API base URL (for OpenAI-compatible or proxy endpoints)

Environment variables (any one):
  OPENROUTER_API_KEY     OpenRouter chat/completions image generation (supports native 8K)
  GEMINI_API_KEY         Direct Google Gemini API (or GOOGLE_API_KEY)
  OPENAI_API_KEY         OpenAI / OpenAI-compatible Images API (optional OPENAI_BASE_URL)`);
      process.exit(0);
    }
  }
  if (!args.prompt || !args.out) {
    console.error('Error: --prompt and --out are required. Run with --help for usage.');
    process.exit(1);
  }
  return args;
}

function loadRefImage(refPath) {
  const abs = resolve(refPath);
  const sz = statSync(abs).size;
  const ext = extname(abs).toLowerCase();
  let mime = ext === '.jpg' || ext === '.jpeg' ? 'image/jpeg' : ext === '.webp' ? 'image/webp' : 'image/png';
  // Many APIs reject >20-30MB payloads (HTTP 413). Auto-convert oversized PNGs to crisp 8K q=96 JPEG.
  if (sz > 18 * 1024 * 1024) {
    const tmp = join(tmpdir(), `world360-ref-${Date.now()}.jpg`);
    try {
      execFileSync('python3', ['-c', `
from PIL import Image
im = Image.open(${JSON.stringify(abs)}).convert('RGB')
if im.size[0] > 8192:
    im = im.resize((8192, 4096), Image.Resampling.LANCZOS)
im.save(${JSON.stringify(tmp)}, 'JPEG', quality=96, subsampling=0)
`], { stdio: 'inherit' });
      const buf = readFileSync(tmp);
      return { buf, b64: buf.toString('base64'), mime: 'image/jpeg', filename: 'ref.jpg' };
    } catch (err) {
      console.warn('Warning: reference >18MB and Python/Pillow resize failed; sending original:', err.message);
    }
  }
  const buf = readFileSync(abs);
  return { buf, b64: buf.toString('base64'), mime, filename: basename(abs) };
}

async function runOpenRouter(args, ref) {
  const key = process.env.OPENROUTER_API_KEY;
  if (!key) throw new Error('OPENROUTER_API_KEY is not set.');
  const base = (args.baseUrl || process.env.OPENROUTER_BASE_URL || 'https://openrouter.ai/api/v1').replace(/\/$/, '');
  const model = args.model || process.env.WORLD360_MODEL || 'google/gemini-nano-banana-3';
  const content = [];
  if (ref) content.push({ type: 'image_url', image_url: { url: `data:${ref.mime};base64,${ref.b64}` } });
  content.push({ type: 'text', text: args.prompt });

  const r = await fetch(`${base}/chat/completions`, {
    method: 'POST',
    headers: { Authorization: 'Bearer ' + key, 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model,
      modalities: ['image', 'text'],
      image_config: { image_size: args.size, aspect_ratio: '2:1' },
      messages: [{ role: 'user', content }],
    }),
  });
  const text = await r.text();
  if (!r.ok) throw new Error(`OpenRouter HTTP ${r.status}: ${text.slice(0, 600)}`);
  const j = JSON.parse(text);
  const imgs = j.choices?.[0]?.message?.images || [];
  const u = imgs[0]?.image_url?.url;
  if (!u) throw new Error(`OpenRouter returned no image: ${text.slice(0, 400)}`);
  const buf = u.startsWith('data:')
    ? Buffer.from(u.split(',')[1], 'base64')
    : Buffer.from(await (await fetch(u)).arrayBuffer());
  const cost = j.usage?.cost != null ? ` cost=$${Number(j.usage.cost).toFixed(3)}` : '';
  return { buf, meta: `provider=openrouter model=${model}${cost}` };
}

async function runGemini(args, ref) {
  const key = process.env.GEMINI_API_KEY || process.env.GOOGLE_API_KEY;
  if (!key) throw new Error('GEMINI_API_KEY (or GOOGLE_API_KEY) is not set.');
  const base = (args.baseUrl || 'https://generativelanguage.googleapis.com/v1beta').replace(/\/$/, '');
  const model = args.model || process.env.WORLD360_MODEL || 'gemini-3-pro-image-preview';
  const parts = [];
  if (ref) parts.push({ inline_data: { mime_type: ref.mime, data: ref.b64 } });
  parts.push({ text: args.prompt });

  const r = await fetch(`${base}/models/${encodeURIComponent(model)}:generateContent`, {
    method: 'POST',
    headers: { 'x-goog-api-key': key, 'Content-Type': 'application/json' },
    body: JSON.stringify({
      contents: [{ parts }],
      generationConfig: {
        responseModalities: ['IMAGE', 'TEXT'],
        imageConfig: { imageSize: args.size, aspectRatio: '2:1' },
      },
    }),
  });
  const text = await r.text();
  if (!r.ok) throw new Error(`Gemini API HTTP ${r.status}: ${text.slice(0, 600)}`);
  const j = JSON.parse(text);
  const candParts = j.candidates?.[0]?.content?.parts || [];
  const imgPart = candParts.find((p) => p.inlineData?.data || p.inline_data?.data);
  const b64 = imgPart?.inlineData?.data || imgPart?.inline_data?.data;
  if (!b64) throw new Error(`Gemini API returned no image: ${text.slice(0, 400)}`);
  return { buf: Buffer.from(b64, 'base64'), meta: `provider=gemini model=${model}` };
}

async function runOpenAI(args, ref) {
  const key = process.env.OPENAI_API_KEY;
  if (!key) throw new Error('OPENAI_API_KEY is not set.');
  const base = (args.baseUrl || process.env.OPENAI_BASE_URL || 'https://api.openai.com/v1').replace(/\/$/, '');
  const model = args.model || process.env.WORLD360_MODEL || 'gpt-image-1';
  const size = /^\d+x\d+$/.test(args.size) ? args.size : '1536x1024';

  let r;
  if (ref) {
    const fd = new FormData();
    fd.append('model', model);
    fd.append('prompt', args.prompt);
    fd.append('size', size);
    fd.append('image', new Blob([ref.buf], { type: ref.mime }), ref.filename);
    r = await fetch(`${base}/images/edits`, { method: 'POST', headers: { Authorization: 'Bearer ' + key }, body: fd });
  } else {
    r = await fetch(`${base}/images/generations`, {
      method: 'POST',
      headers: { Authorization: 'Bearer ' + key, 'Content-Type': 'application/json' },
      body: JSON.stringify({ model, prompt: args.prompt, size }),
    });
  }
  const text = await r.text();
  if (!r.ok) throw new Error(`OpenAI API HTTP ${r.status}: ${text.slice(0, 600)}`);
  const j = JSON.parse(text);
  const item = j.data?.[0];
  if (!item) throw new Error(`OpenAI API returned no image: ${text.slice(0, 400)}`);
  const buf = item.b64_json
    ? Buffer.from(item.b64_json, 'base64')
    : Buffer.from(await (await fetch(item.url)).arrayBuffer());
  return { buf, meta: `provider=openai model=${model} size=${size}` };
}

const args = parseArgs(process.argv);
const ref = args.ref ? loadRefImage(args.ref) : null;
const provider = args.provider === 'auto'
  ? (process.env.OPENROUTER_API_KEY ? 'openrouter'
    : (process.env.GEMINI_API_KEY || process.env.GOOGLE_API_KEY) ? 'gemini'
    : process.env.OPENAI_API_KEY ? 'openai'
    : null)
  : args.provider;

if (!provider) {
  console.error('Error: No supported API key found. Set OPENROUTER_API_KEY, GEMINI_API_KEY, or OPENAI_API_KEY (or use your agent\'s built-in image tool / an existing 360° photo).');
  process.exit(1);
}

const t0 = Date.now();
const runner = provider === 'openrouter' ? runOpenRouter : provider === 'gemini' ? runGemini : runOpenAI;
const { buf, meta } = await runner(args, ref);
mkdirSync(dirname(resolve(args.out)), { recursive: true });
writeFileSync(args.out, buf);
console.log(`wrote ${args.out} (${(buf.length / 1024 / 1024).toFixed(2)} MB) in ${((Date.now() - t0) / 1000).toFixed(1)}s [${meta}]`);
