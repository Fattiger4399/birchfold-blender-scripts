#!/usr/bin/env node
/**
 * Batch decoder for tevy multi-LOD GLB files (EXT_meshopt_compression + KHR_texture_basisu KTX2).
 * Usage:
 *   node tevy_glb_decode.mjs <jobs.json>
 *
 * Each job in jobs.json:
 *   { "asset_id": "tv_scots_pine", "raw_dir": "...", "out_dir": "...", "work_dir": "..." }
 *
 * Outputs:
 *   - Decoded standard GLBs in work_dir/lod{0,1,2}.glb (importable natively by Blender 5.2)
 *   - Clean deduplicated sibling PNG textures in out_dir/<slot>_basecolor.png / _normal.png / _roughness.png
 *   - work_dir/decode_meta.json with slot -> texture & linear material factor contracts
 */

import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import { createRequire } from 'module';
import { fileURLToPath } from 'url';
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import { MeshoptDecoder } from 'meshoptimizer';
import { PNG } from 'pngjs';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const basisDir = path.join(__dirname, 'node_modules/three/examples/jsm/libs/basis');
const basisCode = fs.readFileSync(path.join(basisDir, 'basis_transcoder.js'), 'utf8');
const basisMod = { exports: {} };
new Function('module', 'exports', '__filename', '__dirname', 'require', basisCode)(
  basisMod,
  basisMod.exports,
  path.join(basisDir, 'basis_transcoder.js'),
  basisDir,
  require
);
const BASIS_FACTORY = basisMod.exports;
const wasmBinary = fs.readFileSync(path.join(basisDir, 'basis_transcoder.wasm'));

function sanitizeSlot(name) {
  return (name || 'mat').toLowerCase().replace(/[^a-z0-9_]+/g, '_').replace(/^_+|_+$/g, '') || 'mat';
}

function sha256Buf(buf) {
  return crypto.createHash('sha256').update(buf).digest('hex');
}

function decodeKtx2ToRgba(ktxBytes, basisModule) {
  const { KTX2File } = basisModule;
  const ktxFile = new KTX2File(new Uint8Array(ktxBytes));
  if (!ktxFile.isValid()) {
    ktxFile.close();
    ktxFile.delete();
    throw new Error('Invalid KTX2 payload');
  }
  const width = ktxFile.getWidth();
  const height = ktxFile.getHeight();
  if (!ktxFile.startTranscoding()) {
    ktxFile.close();
    ktxFile.delete();
    throw new Error('KTX2 startTranscoding failed');
  }
  const cTFRGBA32 = 13;
  const dstSize = ktxFile.getImageTranscodedSizeInBytes(0, 0, 0, cTFRGBA32);
  const dst = new Uint8Array(dstSize);
  if (!ktxFile.transcodeImage(dst, 0, 0, 0, cTFRGBA32, 0, -1, -1)) {
    ktxFile.close();
    ktxFile.delete();
    throw new Error('KTX2 transcodeImage failed');
  }
  ktxFile.close();
  ktxFile.delete();
  return { rgba: Buffer.from(dst), width, height };
}

function rgbaToPngBuffer(rgba, width, height, mode = 'auto') {
  let hasAlpha = false;
  if (mode === 'auto' || mode === 'rgba') {
    for (let i = 3; i < rgba.length; i += 4) {
      if (rgba[i] < 255) {
        hasAlpha = true;
        break;
      }
    }
  }
  if (mode === 'gray_g') {
    // Extract G channel (glTF roughness) as grayscale PNG (colorType 0)
    const png = new PNG({ width, height, colorType: 0, inputColorType: 0, inputHasAlpha: false });
    const out = Buffer.alloc(width * height);
    for (let i = 0, p = 0; i < out.length; i++, p += 4) {
      out[i] = rgba[p + 1];
    }
    png.data = out;
    return { buf: PNG.sync.write(png, { colorType: 0 }), hasAlpha: false, channels: 1 };
  }
  if (mode === 'rgb' || !hasAlpha) {
    const png = new PNG({ width, height, colorType: 2, inputColorType: 6, inputHasAlpha: true });
    png.data = rgba;
    return { buf: PNG.sync.write(png, { colorType: 2 }), hasAlpha: false, channels: 3 };
  }
  const png = new PNG({ width, height, colorType: 6, inputColorType: 6, inputHasAlpha: true });
  png.data = rgba;
  return { buf: PNG.sync.write(png, { colorType: 6 }), hasAlpha: true, channels: 4 };
}

function decodeTextureToRgba(tex, basisModule) {
  const mime = tex.getMimeType();
  const img = tex.getImage();
  if (!img) return null;
  if (mime === 'image/ktx2') {
    return decodeKtx2ToRgba(img, basisModule);
  }
  if (mime === 'image/png') {
    const parsed = PNG.sync.read(Buffer.from(img));
    return { rgba: parsed.data, width: parsed.width, height: parsed.height };
  }
  return null;
}

async function processAsset(job, io, basisModule) {
  const { asset_id, raw_dir, out_dir, work_dir } = job;
  fs.mkdirSync(out_dir, { recursive: true });
  fs.mkdirSync(work_dir, { recursive: true });

  // Track deduplicated written PNGs by (role + sha256) and by slot+role (LOD0 takes precedence for shared slots)
  const writtenByHash = new Map(); // `${role}:${sha}` -> filename
  const slotMap = {}; // matName -> contract info
  const lodSummaries = [];

  for (const lodIdx of [0, 1, 2]) {
    const inGlb = path.join(raw_dir, `lod${lodIdx}.glb`);
    if (!fs.existsSync(inGlb)) continue;

    const doc = await io.read(inGlb);
    const root = doc.getRoot();

    // Decode all textures in-memory first
    const decodedTexMap = new Map();
    for (const tex of root.listTextures()) {
      const dec = decodeTextureToRgba(tex, basisModule);
      if (dec) {
        decodedTexMap.set(tex, dec);
        const { buf } = rgbaToPngBuffer(dec.rgba, dec.width, dec.height, 'auto');
        tex.setImage(new Uint8Array(buf));
        tex.setMimeType('image/png');
      }
    }

    // Export clean deduplicated sibling PNGs per material slot
    for (const mat of root.listMaterials()) {
      const matName = mat.getName() || `slot_${lodIdx}`;
      const safeSlot = sanitizeSlot(matName);

      // If already registered from LOD0 (higher res), keep LOD0 texture contract for shared slot names!
      if (slotMap[matName]) continue;

      const bcTex = mat.getBaseColorTexture();
      const nTex = mat.getNormalTexture();
      const mrTex = mat.getMetallicRoughnessTexture();

      const contract = {
        slot_name: matName,
        first_seen_lod: lodIdx,
        base_color_factor: Array.from(mat.getBaseColorFactor()).map(v => Number(v.toFixed(4))),
        roughness_factor: Number(mat.getRoughnessFactor().toFixed(4)),
        metallic_factor: Number(mat.getMetallicFactor().toFixed(4)),
        alpha_mode: mat.getAlphaMode(),
        alpha_cutoff: Number(mat.getAlphaCutoff().toFixed(4)),
        double_sided: Boolean(mat.getDoubleSided()),
        basecolor: null,
        normal: null,
        roughness: null,
        has_alpha_channel: false,
      };

      const saveTex = (texObj, role, mode) => {
        if (!texObj) return null;
        const dec = decodedTexMap.get(texObj);
        if (!dec) return null;
        const { buf, hasAlpha } = rgbaToPngBuffer(dec.rgba, dec.width, dec.height, mode);
        const h = sha256Buf(buf);
        const hashKey = `${role}:${h}`;
        let fname = writtenByHash.get(hashKey);
        if (!fname) {
          fname = `${safeSlot}_${role}.png`;
          // Guard against accidental filename collision with different content
          if (fs.existsSync(path.join(out_dir, fname))) {
            const existingHash = sha256Buf(fs.readFileSync(path.join(out_dir, fname)));
            if (existingHash !== h) {
              fname = `${safeSlot}_lod${lodIdx}_${role}.png`;
            }
          }
          fs.writeFileSync(path.join(out_dir, fname), buf);
          writtenByHash.set(hashKey, fname);
        }
        return { fname, width: dec.width, height: dec.height, hasAlpha };
      };

      const bcRes = saveTex(bcTex, 'basecolor', 'auto');
      if (bcRes) {
        contract.basecolor = bcRes.fname;
        contract.basecolor_size = [bcRes.width, bcRes.height];
        contract.has_alpha_channel = bcRes.hasAlpha;
      }
      const nRes = saveTex(nTex, 'normal', 'rgb');
      if (nRes) {
        contract.normal = nRes.fname;
        contract.normal_size = [nRes.width, nRes.height];
      }
      const mrRes = saveTex(mrTex, 'roughness', 'gray_g');
      if (mrRes) {
        contract.roughness = mrRes.fname;
        contract.roughness_size = [mrRes.width, mrRes.height];
      }

      slotMap[matName] = contract;
    }

    // Remove basisu & meshopt extensions so Blender 5.2 imports cleanly
    for (const ext of root.listExtensionsUsed()) {
      const ename = ext.extensionName;
      if (ename === 'KHR_texture_basisu' || ename === 'EXT_meshopt_compression') {
        ext.dispose();
      }
    }

    const outGlb = path.join(work_dir, `lod${lodIdx}.glb`);
    await io.write(outGlb, doc);
    lodSummaries.push({ lod: lodIdx, decoded_glb: outGlb });
  }

  const meta = { asset_id, lods: lodSummaries, slots: slotMap };
  fs.writeFileSync(path.join(work_dir, 'decode_meta.json'), JSON.stringify(meta, null, 2));
  return meta;
}

async function main() {
  const jobsPath = process.argv[2];
  if (!jobsPath || !fs.existsSync(jobsPath)) {
    console.error('Usage: node tevy_glb_decode.mjs <jobs.json>');
    process.exit(1);
  }
  const jobs = JSON.parse(fs.readFileSync(jobsPath, 'utf8'));

  await MeshoptDecoder.ready;
  const basisModule = await BASIS_FACTORY({ wasmBinary });
  basisModule.initializeBasis();

  const io = new NodeIO()
    .registerExtensions(ALL_EXTENSIONS)
    .registerDependencies({ 'meshopt.decoder': MeshoptDecoder });

  const t0 = Date.now();
  let ok = 0;
  for (let i = 0; i < jobs.length; i++) {
    const job = jobs[i];
    await processAsset(job, io, basisModule);
    ok++;
    if (ok % 10 === 0 || ok === jobs.length) {
      console.log(`[tevy_decode] ${ok}/${jobs.length} decoded (${((Date.now() - t0) / 1000).toFixed(1)}s)`);
    }
  }
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
