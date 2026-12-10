import * as THREE from 'three';

export interface HardwareMaterials {
  blackAnodized: THREE.MeshStandardMaterial;
  blackAnodizedDark: THREE.MeshStandardMaterial;
  blackAnodizedSatin: THREE.MeshStandardMaterial;
  silverAnodized: THREE.MeshStandardMaterial;
  stainlessSteel: THREE.MeshStandardMaterial;
  knurledSteel: THREE.MeshStandardMaterial;
  knurledBrass: THREE.MeshStandardMaterial;
  arOpticalGlass: THREE.MeshStandardMaterial;
  polarizerGlass: THREE.MeshStandardMaterial;
  fiberJacketYellow: THREE.MeshStandardMaterial;
  fiberJacketBlue: THREE.MeshStandardMaterial;
  fiberTranslucentBuffer: THREE.MeshStandardMaterial;
  fiberFerruleCeramic: THREE.MeshStandardMaterial;
  siliconSubstrate: THREE.MeshStandardMaterial;
  picSiliconHandle: THREE.MeshStandardMaterial;
  picBoxOxide: THREE.MeshStandardMaterial;
  picBoxTopDeck: THREE.MeshStandardMaterial;
  picWaveguideCore: THREE.MeshStandardMaterial;
  picEoFilm: THREE.MeshStandardMaterial;
  picTopCladding: THREE.MeshStandardMaterial;
  opticAxisGizmo: THREE.MeshBasicMaterial;
  picGratingTeeth: THREE.MeshStandardMaterial;
  picFacetStackCladding: THREE.MeshStandardMaterial;
  sio2Cladding: THREE.MeshStandardMaterial;
  waveguideCore: THREE.MeshStandardMaterial;
  goldBondPad: THREE.MeshStandardMaterial;
  tinHeaterInstance: THREE.MeshStandardMaterial;
  opaEmitterInstance: THREE.MeshBasicMaterial;
  opaSplitterGlow: THREE.MeshBasicMaterial;
  anodizedRed: THREE.MeshStandardMaterial;
  anodizedGold: THREE.MeshStandardMaterial;
  thorlabsBlue: THREE.MeshStandardMaterial;
  laserChassis: THREE.MeshStandardMaterial;
  laserBezel: THREE.MeshStandardMaterial;
  detectorWindow: THREE.MeshStandardMaterial;
  breadboardBadge: THREE.MeshStandardMaterial;
  opaScreenBadge: THREE.MeshStandardMaterial;
  graduatedRing: THREE.MeshStandardMaterial;
  detectorPatchJacket: THREE.MeshStandardMaterial;
  consoleAluminum: THREE.MeshStandardMaterial;
  consoleButton: THREE.MeshStandardMaterial;
  ledGreen: THREE.MeshStandardMaterial;
}

let cachedMaterials: HardwareMaterials | null = null;

function createKnurlBumpTexture(): THREE.CanvasTexture | null {
  if (typeof document === 'undefined') return null;
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  ctx.fillStyle = '#808080';
  ctx.fillRect(0, 0, size, size);

  ctx.strokeStyle = '#d8d8d8';
  ctx.lineWidth = 2;
  const step = 8;
  for (let i = -size; i < size * 2; i += step) {
    ctx.beginPath();
    ctx.moveTo(i, 0);
    ctx.lineTo(i + size, size);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(i + size, 0);
    ctx.lineTo(i, size);
    ctx.stroke();
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(4, 2);
  return texture;
}

function createBreadboardBadgeTexture(): THREE.CanvasTexture | null {
  if (typeof document === 'undefined') return null;
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 64;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  ctx.fillStyle = '#141820';
  ctx.fillRect(0, 0, 256, 64);

  ctx.strokeStyle = '#6c788a';
  ctx.lineWidth = 2;
  ctx.strokeRect(3, 3, 250, 58);

  // Subtle Thorlabs blue bar
  ctx.fillStyle = '#0062bd';
  ctx.fillRect(10, 10, 6, 44);

  ctx.fillStyle = '#f1f5f9';
  ctx.font = 'bold 23px sans-serif';
  ctx.fillText('THORLABS', 24, 34);

  ctx.fillStyle = '#cbd5e1';
  ctx.font = 'bold 12px monospace';
  ctx.fillText('MB1224  1/4"-20  BREADBOARD', 24, 52);

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

function createOpaScreenBadgeTexture(): THREE.CanvasTexture | null {
  if (typeof document === 'undefined') return null;
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 48;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  ctx.fillStyle = '#12161e';
  ctx.fillRect(0, 0, 512, 48);

  ctx.strokeStyle = '#334155';
  ctx.lineWidth = 2;
  ctx.strokeRect(2, 2, 508, 44);

  ctx.fillStyle = '#0062bd';
  ctx.fillRect(8, 10, 8, 28);

  ctx.fillStyle = '#e2e8f0';
  ctx.font = 'bold 18px monospace';
  ctx.fillText('THORLABS FAR-FIELD IMAGING TARGET · ±45°', 26, 30);

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

function createGraduatedRingTexture(): THREE.CanvasTexture | null {
  if (typeof document === 'undefined') return null;
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 80;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  ctx.fillStyle = '#1b1f27';
  ctx.fillRect(0, 0, 512, 80);

  ctx.strokeStyle = '#e2e8f0';
  for (let i = 0; i < 72; i++) {
    const x = (i / 72) * 512;
    const isMajor = i % 6 === 0;
    const isCardinal = i % 18 === 0;
    ctx.lineWidth = isCardinal ? 2.5 : isMajor ? 1.8 : 1;
    ctx.beginPath();
    ctx.moveTo(x, 80);
    ctx.lineTo(x, isCardinal ? 38 : isMajor ? 48 : 60);
    ctx.stroke();
  }

  ctx.fillStyle = '#f8fafc';
  ctx.font = 'bold 18px monospace';
  const labels = ['0°', '90°', '180°', '270°'];
  for (let idx = 0; idx < 4; idx++) {
    const x = idx * 128 + 6;
    ctx.fillText(labels[idx], x, 26);
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.wrapS = THREE.RepeatWrapping;
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

export function getHardwareMaterials(): HardwareMaterials {
  if (cachedMaterials) {
    for (const mat of Object.values(cachedMaterials) as THREE.Material[]) {
    mat.userData.sharedCachedMaterial = true;
  }

  return cachedMaterials;
  }

  const knurlBump = createKnurlBumpTexture();
  const badgeMap = createBreadboardBadgeTexture();
  const opaScreenBadgeMap = createOpaScreenBadgeTexture();
  const graduatedMap = createGraduatedRingTexture();

  cachedMaterials = {
    blackAnodized: new THREE.MeshStandardMaterial({
      color: 0x1c1f26,
      roughness: 0.36,
      metalness: 0.84,
    }),
    blackAnodizedDark: new THREE.MeshStandardMaterial({
      color: 0x101217,
      roughness: 0.45,
      metalness: 0.74,
    }),
    blackAnodizedSatin: new THREE.MeshStandardMaterial({
      color: 0x282d37,
      roughness: 0.32,
      metalness: 0.86,
    }),
    silverAnodized: new THREE.MeshStandardMaterial({
      color: 0xc9d0da,
      roughness: 0.28,
      metalness: 0.86,
    }),
    stainlessSteel: new THREE.MeshStandardMaterial({
      color: 0xcbd2da,
      roughness: 0.22,
      metalness: 0.94,
    }),
    knurledSteel: new THREE.MeshStandardMaterial({
      color: 0x9aa3ae,
      roughness: 0.4,
      metalness: 0.88,
      bumpMap: knurlBump ?? undefined,
      bumpScale: 0.04,
    }),
    knurledBrass: new THREE.MeshStandardMaterial({
      color: 0xc9a03b,
      roughness: 0.32,
      metalness: 0.9,
      bumpMap: knurlBump ?? undefined,
      bumpScale: 0.035,
    }),
    // Zero transmission passes: crisp single-pass optical glass
    arOpticalGlass: new THREE.MeshStandardMaterial({
      color: 0xd6eeff,
      roughness: 0.04,
      metalness: 0.12,
      envMapIntensity: 1.8,
      transparent: true,
      opacity: 0.34,
      depthWrite: false,
    }),
    polarizerGlass: new THREE.MeshStandardMaterial({
      color: 0x45567a,
      roughness: 0.06,
      metalness: 0.16,
      envMapIntensity: 1.5,
      transparent: true,
      opacity: 0.48,
      depthWrite: false,
    }),
    fiberJacketYellow: new THREE.MeshStandardMaterial({
      color: 0xe8b900,
      roughness: 0.36,
      metalness: 0.06,
    }),
    fiberJacketBlue: new THREE.MeshStandardMaterial({
      color: 0x1d6fd6,
      roughness: 0.36,
      metalness: 0.08,
    }),
    fiberTranslucentBuffer: new THREE.MeshStandardMaterial({
      color: 0x8cc4ff,
      roughness: 0.12,
      metalness: 0.1,
      envMapIntensity: 1.5,
      transparent: true,
      opacity: 0.3,
      depthWrite: false,
    }),
    fiberFerruleCeramic: new THREE.MeshStandardMaterial({
      color: 0xf0f3f7,
      roughness: 0.2,
      metalness: 0.06,
    }),
    siliconSubstrate: new THREE.MeshStandardMaterial({
      color: 0x202736,
      roughness: 0.14,
      metalness: 0.88,
    }),
    picSiliconHandle: new THREE.MeshStandardMaterial({
      color: 0xa23c2c,
      roughness: 0.34,
      metalness: 0.28,
    }),
    picBoxOxide: new THREE.MeshStandardMaterial({
      color: 0x3b4048,
      roughness: 0.38,
      metalness: 0.16,
    }),
    picBoxTopDeck: new THREE.MeshStandardMaterial({
      color: 0xa56f6b,
      roughness: 0.42,
      metalness: 0.14,
    }),
    picWaveguideCore: new THREE.MeshStandardMaterial({
      color: 0xd09cf8,
      roughness: 0.2,
      metalness: 0.22,
      emissive: 0x6a35a6,
      emissiveIntensity: 0.48,
    }),
    picEoFilm: new THREE.MeshStandardMaterial({
      color: 0x2dd4bf,
      roughness: 0.16,
      metalness: 0.18,
      transparent: true,
      opacity: 0.48,
      depthWrite: false,
    }),
    picTopCladding: new THREE.MeshStandardMaterial({
      color: 0x94b8d8,
      roughness: 0.1,
      metalness: 0.06,
      transparent: true,
      opacity: 0.16,
      depthWrite: false,
    }),
    opticAxisGizmo: new THREE.MeshBasicMaterial({
      color: 0x22d3ee,
      toneMapped: false,
    }),
    picGratingTeeth: new THREE.MeshStandardMaterial({
      color: 0xecd6ff,
      roughness: 0.16,
      metalness: 0.3,
      emissive: 0xa466f0,
      emissiveIntensity: 0.65,
    }),
    picFacetStackCladding: new THREE.MeshStandardMaterial({
      color: 0x4b5563,
      roughness: 0.16,
      metalness: 0.15,
      transparent: true,
      opacity: 0.32,
      depthWrite: false,
    }),
    sio2Cladding: new THREE.MeshStandardMaterial({
      color: 0xb5d8fa,
      roughness: 0.08,
      metalness: 0.1,
      envMapIntensity: 1.5,
      transparent: true,
      opacity: 0.16,
      depthWrite: false,
    }),
    waveguideCore: new THREE.MeshStandardMaterial({
      color: 0x5c82b0,
      roughness: 0.18,
      metalness: 0.68,
      emissive: 0x182842,
      emissiveIntensity: 0.4,
    }),
    goldBondPad: new THREE.MeshStandardMaterial({
      color: 0xf0bf3c,
      roughness: 0.2,
      metalness: 0.95,
    }),
    tinHeaterInstance: new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.24,
      metalness: 0.72,
      emissive: 0x382010,
      emissiveIntensity: 0.6,
    }),
    opaEmitterInstance: new THREE.MeshBasicMaterial({
      color: 0xffffff,
      toneMapped: false,
    }),
    opaSplitterGlow: new THREE.MeshBasicMaterial({
      color: 0xff5599,
      transparent: true,
      opacity: 0.85,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      toneMapped: false,
    }),
    anodizedRed: new THREE.MeshStandardMaterial({
      color: 0xc4242c,
      roughness: 0.32,
      metalness: 0.8,
    }),
    anodizedGold: new THREE.MeshStandardMaterial({
      color: 0xd6a938,
      roughness: 0.26,
      metalness: 0.92,
    }),
    thorlabsBlue: new THREE.MeshStandardMaterial({
      color: 0x005cb8,
      roughness: 0.34,
      metalness: 0.35,
    }),
    laserChassis: new THREE.MeshStandardMaterial({
      color: 0x323845,
      roughness: 0.38,
      metalness: 0.62,
    }),
    laserBezel: new THREE.MeshStandardMaterial({
      color: 0x14171e,
      roughness: 0.46,
      metalness: 0.65,
    }),
    detectorWindow: new THREE.MeshStandardMaterial({
      color: 0x1a1226,
      roughness: 0.08,
      metalness: 0.55,
      emissive: 0x290c1c,
      emissiveIntensity: 0.3,
    }),
    breadboardBadge: new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: badgeMap ?? undefined,
      roughness: 0.32,
      metalness: 0.68,
    }),
    opaScreenBadge: new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: opaScreenBadgeMap ?? undefined,
      roughness: 0.34,
      metalness: 0.55,
    }),
    graduatedRing: new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: graduatedMap ?? undefined,
      roughness: 0.34,
      metalness: 0.78,
    }),
    detectorPatchJacket: new THREE.MeshStandardMaterial({
      color: 0xffc62e,
      roughness: 0.16,
      metalness: 0.1,
      envMapIntensity: 1.5,
      transparent: true,
      opacity: 0.36,
      depthWrite: false,
    }),
    consoleAluminum: new THREE.MeshStandardMaterial({
      color: 0xa4adb9,
      roughness: 0.28,
      metalness: 0.86,
    }),
    consoleButton: new THREE.MeshStandardMaterial({
      color: 0x262d38,
      roughness: 0.38,
      metalness: 0.25,
      emissive: 0x0e1826,
      emissiveIntensity: 0.5,
    }),
    ledGreen: new THREE.MeshStandardMaterial({
      color: 0x22c55e,
      emissive: 0x22c55e,
      emissiveIntensity: 1.4,
      roughness: 0.2,
      metalness: 0.1,
    }),
  };

  for (const mat of Object.values(cachedMaterials) as THREE.Material[]) {
    mat.userData.sharedCachedMaterial = true;
  }

  return cachedMaterials;
}
