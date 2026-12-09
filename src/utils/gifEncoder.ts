/**
 * Pure TypeScript, zero-dependency GIF89a animated image encoder.
 * Features:
 * - Median-cut 256-color palette quantization across all frames
 * - Fast 5-bit RGB LUT (32×32×32) for O(1) pixel quantization
 * - Exact lockstep GIF89a variable-width LZW compression with 12-bit clear-code resets
 * - NETSCAPE2.0 infinite looping extension
 */

interface ColorBox {
  colors: Uint32Array; // packed 0xRRGGBB
  start: number;
  end: number;
  rMin: number;
  rMax: number;
  gMin: number;
  gMax: number;
  bMin: number;
  bMax: number;
}

function makeColorBox(colors: Uint32Array, start: number, end: number): ColorBox {
  let rMin = 255;
  let rMax = 0;
  let gMin = 255;
  let gMax = 0;
  let bMin = 255;
  let bMax = 0;
  for (let i = start; i < end; i += 1) {
    const c = colors[i];
    const r = (c >> 16) & 255;
    const g = (c >> 8) & 255;
    const b = c & 255;
    if (r < rMin) rMin = r;
    if (r > rMax) rMax = r;
    if (g < gMin) gMin = g;
    if (g > gMax) gMax = g;
    if (b < bMin) bMin = b;
    if (b > bMax) bMax = b;
  }
  return { colors, start, end, rMin, rMax, gMin, gMax, bMin, bMax };
}

function boxVolumeScore(box: ColorBox): number {
  const count = box.end - box.start;
  if (count <= 1) return 0;
  const dr = box.rMax - box.rMin;
  const dg = box.gMax - box.gMin;
  const db = box.bMax - box.bMin;
  const maxRange = Math.max(dr, dg, db);
  return maxRange * Math.sqrt(count);
}

/**
 * Builds a 256-entry RGB palette (Uint8Array of length 768) using median-cut quantization
 * over sampled pixels from all frames, ensuring crisp scientific gradients and annotations.
 */
function buildMedianCutPalette(frames: ImageData[]): Uint8Array {
  const palette = new Uint8Array(256 * 3);

  // Reserve a few key UI/annotation anchors so crisp white/cyan/amber/dark-bg always survive
  const anchorColors: [number, number, number][] = [
    [6, 10, 20],
    [10, 16, 32],
    [248, 250, 252],
    [148, 163, 184],
    [56, 189, 248],
    [255, 59, 127],
    [251, 146, 60],
  ];

  // Sample up to ~24,000 pixels evenly across all frames
  const totalPixels = frames.reduce((acc, f) => acc + f.width * f.height, 0);
  const targetSamples = Math.min(24000, totalPixels);
  const stride = Math.max(1, Math.floor(totalPixels / Math.max(1, targetSamples)));
  const sampled = new Uint32Array(Math.ceil(totalPixels / stride) + 16);
  let sampleCount = 0;

  let globalIdx = 0;
  for (let fi = 0; fi < frames.length; fi += 1) {
    const data = frames[fi].data;
    const len = data.length;
    for (let p = 0; p < len; p += 4) {
      if (globalIdx % stride === 0 && sampleCount < sampled.length) {
        sampled[sampleCount++] = (data[p] << 16) | (data[p + 1] << 8) | data[p + 2];
      }
      globalIdx += 1;
    }
  }

  const maxDynamicColors = 256 - anchorColors.length;
  const boxes: ColorBox[] = [];
  if (sampleCount > 0) {
    boxes.push(makeColorBox(sampled, 0, sampleCount));
  }

  while (boxes.length < maxDynamicColors) {
    let bestIdx = -1;
    let bestScore = 0;
    for (let i = 0; i < boxes.length; i += 1) {
      const score = boxVolumeScore(boxes[i]);
      if (score > bestScore) {
        bestScore = score;
        bestIdx = i;
      }
    }
    if (bestIdx === -1 || bestScore <= 0) break;

    const box = boxes[bestIdx];
    const dr = box.rMax - box.rMin;
    const dg = box.gMax - box.gMin;
    const db = box.bMax - box.bMin;

    // Sort slice along the widest channel
    const slice = box.colors.subarray(box.start, box.end);
    if (dr >= dg && dr >= db) {
      slice.sort((a, b) => ((a >> 16) & 255) - ((b >> 16) & 255));
    } else if (dg >= dr && dg >= db) {
      slice.sort((a, b) => ((a >> 8) & 255) - ((b >> 8) & 255));
    } else {
      slice.sort((a, b) => (a & 255) - (b & 255));
    }

    const mid = (box.start + box.end) >> 1;
    if (mid <= box.start || mid >= box.end) break;

    const left = makeColorBox(box.colors, box.start, mid);
    const right = makeColorBox(box.colors, mid, box.end);
    boxes[bestIdx] = left;
    boxes.push(right);
  }

  let palIdx = 0;
  for (const [r, g, b] of anchorColors) {
    palette[palIdx * 3] = r;
    palette[palIdx * 3 + 1] = g;
    palette[palIdx * 3 + 2] = b;
    palIdx += 1;
  }

  for (let i = 0; i < boxes.length && palIdx < 256; i += 1) {
    const box = boxes[i];
    let rSum = 0;
    let gSum = 0;
    let bSum = 0;
    const count = Math.max(1, box.end - box.start);
    for (let j = box.start; j < box.end; j += 1) {
      const c = box.colors[j];
      rSum += (c >> 16) & 255;
      gSum += (c >> 8) & 255;
      bSum += c & 255;
    }
    palette[palIdx * 3] = Math.round(rSum / count);
    palette[palIdx * 3 + 1] = Math.round(gSum / count);
    palette[palIdx * 3 + 2] = Math.round(bSum / count);
    palIdx += 1;
  }

  return palette;
}

/**
 * Builds a 32×32×32 (5-bit per channel) RGB lookup table mapping any RGB color
 * to its nearest entry in the 256-color palette in O(1) time.
 */
function buildRgb555Lut(palette: Uint8Array): Uint8Array {
  const lut = new Uint8Array(32 * 32 * 32);
  let idx = 0;
  for (let r5 = 0; r5 < 32; r5 += 1) {
    const r = (r5 << 3) | (r5 >> 2);
    for (let g5 = 0; g5 < 32; g5 += 1) {
      const g = (g5 << 3) | (g5 >> 2);
      for (let b5 = 0; b5 < 32; b5 += 1) {
        const b = (b5 << 3) | (b5 >> 2);
        let best = 0;
        let bestDist = 1e9;
        for (let p = 0; p < 256; p += 1) {
          const pr = palette[p * 3];
          const pg = palette[p * 3 + 1];
          const pb = palette[p * 3 + 2];
          const dr = r - pr;
          const dg = g - pg;
          const db = b - pb;
          // Perceptually weighted squared Euclidean distance
          const dist = dr * dr * 2 + dg * dg * 4 + db * db;
          if (dist < bestDist) {
            bestDist = dist;
            best = p;
            if (dist === 0) break;
          }
        }
        lut[idx++] = best;
      }
    }
  }
  return lut;
}

function quantizeFrame(frame: ImageData, lut: Uint8Array, outIndices: Uint8Array): void {
  const data = frame.data;
  const count = frame.width * frame.height;
  for (let i = 0; i < count; i += 1) {
    const p = i * 4;
    const r5 = data[p] >> 3;
    const g5 = data[p + 1] >> 3;
    const b5 = data[p + 2] >> 3;
    outIndices[i] = lut[(r5 << 10) | (g5 << 5) | b5];
  }
}

class ByteBuffer {
  private buf: Uint8Array;
  private pos = 0;

  constructor(initialCapacity = 65536) {
    this.buf = new Uint8Array(initialCapacity);
  }

  private ensure(extra: number): void {
    if (this.pos + extra <= this.buf.length) return;
    let nextLen = this.buf.length * 2;
    while (nextLen < this.pos + extra) nextLen *= 2;
    const next = new Uint8Array(nextLen);
    next.set(this.buf.subarray(0, this.pos));
    this.buf = next;
  }

  writeByte(b: number): void {
    this.ensure(1);
    this.buf[this.pos++] = b & 0xff;
  }

  writeU16LE(v: number): void {
    this.ensure(2);
    this.buf[this.pos++] = v & 0xff;
    this.buf[this.pos++] = (v >> 8) & 0xff;
  }

  writeBytes(bytes: Uint8Array): void {
    this.ensure(bytes.length);
    this.buf.set(bytes, this.pos);
    this.pos += bytes.length;
  }

  writeAscii(str: string): void {
    this.ensure(str.length);
    for (let i = 0; i < str.length; i += 1) {
      this.buf[this.pos++] = str.charCodeAt(i) & 0xff;
    }
  }

  toUint8Array(): Uint8Array {
    return this.buf.slice(0, this.pos);
  }
}

/**
 * Encodes an 8-bit indexed pixel array using GIF89a LZW compression with
 * exact encoder/decoder lockstep code-width transitions.
 */
function writeLzwImageData(out: ByteBuffer, indices: Uint8Array): void {
  const minCodeSize = 8;
  const clearCode = 1 << minCodeSize; // 256
  const eoiCode = clearCode + 1; // 257

  out.writeByte(minCodeSize);

  const HASH_SIZE = 16384; // power of 2, load factor <= 0.25
  const HASH_MASK = HASH_SIZE - 1;
  const hashKeys = new Int32Array(HASH_SIZE);
  const hashVals = new Int16Array(HASH_SIZE);
  hashKeys.fill(-1);

  const subBlock = new Uint8Array(255);
  let subPos = 0;
  let bitBuf = 0;
  let bitCount = 0;

  const flushSubBlock = () => {
    if (subPos === 0) return;
    out.writeByte(subPos);
    out.writeBytes(subBlock.subarray(0, subPos));
    subPos = 0;
  };

  const emitCode = (code: number, size: number) => {
    bitBuf |= code << bitCount;
    bitCount += size;
    while (bitCount >= 8) {
      subBlock[subPos++] = bitBuf & 0xff;
      bitBuf >>= 8;
      bitCount -= 8;
      if (subPos === 255) {
        flushSubBlock();
      }
    }
  };

  let codeSize = minCodeSize + 1; // 9
  let nextCode = eoiCode + 1; // 258

  emitCode(clearCode, codeSize);

  if (indices.length > 0) {
    let prefix = indices[0];

    for (let i = 1; i < indices.length; i += 1) {
      const k = indices[i];
      const key = (prefix << 8) | k;
      let slot = ((key * 2654435761) >>> 18) & HASH_MASK;
      let found = -1;

      while (true) {
        const existing = hashKeys[slot];
        if (existing === -1) break;
        if (existing === key) {
          found = hashVals[slot];
          break;
        }
        slot = (slot + 1) & HASH_MASK;
      }

      if (found !== -1) {
        prefix = found;
      } else {
        emitCode(prefix, codeSize);

        if (nextCode < 4096) {
          // Exact GIF89a lockstep: if nextCode reached (1 << codeSize),
          // decoder bumps codeSize right after receiving the code we just emitted.
          if (nextCode === 1 << codeSize) {
            codeSize += 1;
          }
          hashKeys[slot] = key;
          hashVals[slot] = nextCode;
          nextCode += 1;
        } else {
          // Dictionary full: emit clear code at 12 bits and reset table
          emitCode(clearCode, codeSize);
          hashKeys.fill(-1);
          codeSize = minCodeSize + 1;
          nextCode = eoiCode + 1;
        }

        prefix = k;
      }
    }

    emitCode(prefix, codeSize);
    if (nextCode === 1 << codeSize && codeSize < 12) {
      codeSize += 1;
    }
  }

  emitCode(eoiCode, codeSize);

  if (bitCount > 0) {
    subBlock[subPos++] = bitBuf & 0xff;
  }
  flushSubBlock();
  out.writeByte(0x00); // Block terminator
}

export interface GifEncodeOptions {
  width: number;
  height: number;
  fps: number;
  loopCount?: number; // 0 = infinite loop
  onProgress?: (fraction: number) => void;
}

/**
 * Encodes an array of ImageData frames into a valid looping GIF89a Blob.
 * Yields periodically so the browser UI remains responsive during multi-frame encoding.
 */
export async function encodeFramesToGif(
  frames: ImageData[],
  options: GifEncodeOptions,
): Promise<Blob> {
  if (frames.length === 0) {
    throw new Error('Cannot encode an empty frame list to GIF.');
  }

  const { width, height, fps, loopCount = 0, onProgress } = options;
  const delayCs = Math.max(2, Math.round(100 / Math.max(1, fps)));

  onProgress?.(0.05);
  await new Promise((r) => setTimeout(r, 0));

  const palette = buildMedianCutPalette(frames);
  const lut = buildRgb555Lut(palette);

  onProgress?.(0.15);
  await new Promise((r) => setTimeout(r, 0));

  const out = new ByteBuffer(Math.max(65536, width * height * Math.min(frames.length, 8)));

  // Header
  out.writeAscii('GIF89a');

  // Logical Screen Descriptor
  out.writeU16LE(width);
  out.writeU16LE(height);
  out.writeByte(0xf7); // GCT=1, colorRes=7, sort=0, size=7 (256 colors)
  out.writeByte(0x00); // Background color index
  out.writeByte(0x00); // Pixel aspect ratio

  // Global Color Table (256 * 3 bytes)
  out.writeBytes(palette);

  // NETSCAPE 2.0 Application Extension (looping)
  out.writeByte(0x21);
  out.writeByte(0xff);
  out.writeByte(0x0b);
  out.writeAscii('NETSCAPE2.0');
  out.writeByte(0x03);
  out.writeByte(0x01);
  out.writeU16LE(loopCount);
  out.writeByte(0x00);

  const indexBuf = new Uint8Array(width * height);

  for (let i = 0; i < frames.length; i += 1) {
    quantizeFrame(frames[i], lut, indexBuf);

    // Graphic Control Extension
    out.writeByte(0x21);
    out.writeByte(0xf9);
    out.writeByte(0x04);
    out.writeByte(0x04); // disposal = 1 (do not dispose), no transparency
    out.writeU16LE(delayCs);
    out.writeByte(0x00); // transparent color index
    out.writeByte(0x00); // block terminator

    // Image Descriptor
    out.writeByte(0x2c);
    out.writeU16LE(0); // left
    out.writeU16LE(0); // top
    out.writeU16LE(width);
    out.writeU16LE(height);
    out.writeByte(0x00); // no local color table, not interlaced

    // LZW compressed pixel stream
    writeLzwImageData(out, indexBuf);

    onProgress?.(0.15 + 0.85 * ((i + 1) / frames.length));
    if (i % 3 === 2) {
      await new Promise((r) => setTimeout(r, 0));
    }
  }

  // GIF Trailer
  out.writeByte(0x3b);

  const bytes = out.toUint8Array();
  const buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
  return new Blob([buffer], { type: 'image/gif' });
}
