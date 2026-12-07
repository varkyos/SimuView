import * as THREE from 'three';
import { BREADBOARD } from '../layout';
import { getHardwareMaterials } from '../materials';
import { loadThorlabsModelOrFallback } from '../modelLoader';

export interface BreadboardOptions {
  width?: number;
  depth?: number;
  thickness?: number;
  holeSpacing?: number;
  partNumber?: string;
}

let cachedHoleTileCanvas: HTMLCanvasElement | null = null;

function getBreadboardHoleTileCanvas(): HTMLCanvasElement | null {
  if (typeof document === 'undefined') return null;
  if (cachedHoleTileCanvas) return cachedHoleTileCanvas;

  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  // Base anodized plate color + subtle brushed grain
  ctx.fillStyle = '#1c1f26';
  ctx.fillRect(0, 0, size, size);
  ctx.fillStyle = 'rgba(255, 255, 255, 0.02)';
  for (let y = 0; y < size; y += 4) {
    ctx.fillRect(0, y, size, 1);
  }

  const cx = size * 0.5;
  const cy = size * 0.5;

  // Satin countersink bevel ring
  const bevelGrad = ctx.createLinearGradient(cx - 26, cy - 26, cx + 26, cy + 26);
  bevelGrad.addColorStop(0, '#323946');
  bevelGrad.addColorStop(1, '#12151c');
  ctx.beginPath();
  ctx.arc(cx, cy, 25, 0, Math.PI * 2);
  ctx.fillStyle = bevelGrad;
  ctx.fill();

  // Dark 1/4"-20 tapped bore
  ctx.beginPath();
  ctx.arc(cx, cy, 17, 0, Math.PI * 2);
  ctx.fillStyle = '#07090d';
  ctx.fill();

  // Subtle inner thread highlight
  ctx.beginPath();
  ctx.arc(cx, cy, 13, 0, Math.PI * 2);
  ctx.strokeStyle = '#1a202c';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  cachedHoleTileCanvas = canvas;
  return canvas;
}

/**
 * Procedural Thorlabs optical breadboard (default MB1224: 60 x 30 x 1.27 units, top at y = 0).
 * Supports ANY Thorlabs catalog breadboard size (MB1224, MB1824, MB2436, MB1218, MB1212, MB612, PBG1212)
 * with a tiled procedural 1/4"-20 tapped hole grid (2 triangles), 4 corner counterbored slots.
 */
export function createBreadboard(options: BreadboardOptions = {}): THREE.Group {
  const width = options.width ?? BREADBOARD.width;
  const depth = options.depth ?? BREADBOARD.depth;
  const thickness = options.thickness ?? BREADBOARD.thickness;
  const holeSpacing = options.holeSpacing ?? BREADBOARD.holeSpacing;
  const partNumber = options.partNumber ?? 'MB1224';

  return loadThorlabsModelOrFallback(partNumber, () => {
    const mats = getHardwareMaterials();
    const group = new THREE.Group();
    group.name = `thorlabs-${partNumber}-breadboard`;

    const bevel = Math.min(0.16, thickness * 0.14);

    // Main breadboard slab (top surface sits cleanly at y = 0)
    const mainBody = new THREE.Mesh(
      new THREE.BoxGeometry(width, thickness - bevel * 2, depth),
      mats.blackAnodized
    );
    mainBody.position.y = -thickness / 2;
    mainBody.receiveShadow = true;
    mainBody.castShadow = true;
    group.add(mainBody);

    // Top beveled cap plate (top face at y = 0)
    const topCap = new THREE.Mesh(
      new THREE.BoxGeometry(width - bevel * 2, bevel, depth - bevel * 2),
      mats.blackAnodized
    );
    topCap.position.y = -bevel / 2;
    topCap.receiveShadow = true;
    topCap.castShadow = false;
    group.add(topCap);

    // Bottom beveled plate
    const bottomCap = new THREE.Mesh(
      new THREE.BoxGeometry(width - bevel * 2, bevel, depth - bevel * 2),
      mats.blackAnodizedDark
    );
    bottomCap.position.y = -thickness + bevel / 2;
    bottomCap.castShadow = false;
    group.add(bottomCap);

    // Brushed side trim rails (honeycomb core perimeter look)
    const trimFrontBackGeo = new THREE.BoxGeometry(Math.max(1, width - 0.6), 0.22, 0.04);
    for (const zSign of [-1, 1]) {
      const trim = new THREE.Mesh(trimFrontBackGeo, mats.blackAnodizedSatin);
      trim.position.set(0, -thickness / 2, zSign * (depth / 2 + 0.01));
      trim.castShadow = false;
      group.add(trim);
    }

    // 4 real corner counterbored mounting slots
    const slotRecessGeo = new THREE.BoxGeometry(1.15, 0.04, 0.56);
    const slotRimGeo = new THREE.BoxGeometry(1.32, 0.02, 0.72);
    const cornerOffsetX = Math.min(1.5, width * 0.15);
    const cornerOffsetZ = Math.min(1.2, depth * 0.15);
    const cornerSlots: [number, number][] = [
      [-width / 2 + cornerOffsetX, -depth / 2 + cornerOffsetZ],
      [width / 2 - cornerOffsetX, -depth / 2 + cornerOffsetZ],
      [-width / 2 + cornerOffsetX, depth / 2 - cornerOffsetZ],
      [width / 2 - cornerOffsetX, depth / 2 - cornerOffsetZ],
    ];
    for (const [cx, cz] of cornerSlots) {
      const rim = new THREE.Mesh(slotRimGeo, mats.silverAnodized);
      rim.position.set(cx, 0.005, cz);
      rim.castShadow = false;
      group.add(rim);

      const recess = new THREE.Mesh(slotRecessGeo, mats.blackAnodizedDark);
      recess.position.set(cx, 0.012, cz);
      recess.castShadow = false;
      group.add(recess);
    }

    // Four rubber Sorbothane isolation feet underneath
    const footGeo = new THREE.CylinderGeometry(1.1, 1.25, 0.45, 14);
    const footInsetX = Math.min(3.2, width * 0.2);
    const footInsetZ = Math.min(3.2, depth * 0.2);
    const footOffsets: [number, number][] = [
      [-width / 2 + footInsetX, -depth / 2 + footInsetZ],
      [width / 2 - footInsetX, -depth / 2 + footInsetZ],
      [-width / 2 + footInsetX, depth / 2 - footInsetZ],
      [width / 2 - footInsetX, depth / 2 - footInsetZ],
    ];
    for (const [fx, fz] of footOffsets) {
      const foot = new THREE.Mesh(footGeo, mats.blackAnodizedDark);
      foot.position.set(fx, -thickness - 0.225, fz);
      foot.castShadow = false;
      group.add(foot);
    }

    // 1/4"-20 tapped hole grid via tiled procedural CanvasTexture (2 triangles)
    const marginX = Math.min(2.2, width * 0.12);
    const marginZ = Math.min(2.0, depth * 0.12);
    const cols = Math.max(1, Math.floor((width - marginX * 2) / holeSpacing) + 1);
    const rows = Math.max(1, Math.floor((depth - marginZ * 2) / holeSpacing) + 1);

    const tileCanvas = getBreadboardHoleTileCanvas();
    if (tileCanvas) {
      const holeTexture = new THREE.CanvasTexture(tileCanvas);
      holeTexture.wrapS = THREE.RepeatWrapping;
      holeTexture.wrapT = THREE.RepeatWrapping;
      holeTexture.repeat.set(cols, rows);
      holeTexture.colorSpace = THREE.SRGBColorSpace;
      holeTexture.anisotropy = 4;

      const holeMat = new THREE.MeshStandardMaterial({
        map: holeTexture,
        roughness: 0.36,
        metalness: 0.82,
      });

      const holePlate = new THREE.Mesh(
        new THREE.PlaneGeometry(cols * holeSpacing, rows * holeSpacing),
        holeMat
      );
      holePlate.rotation.x = -Math.PI / 2;
      holePlate.position.y = 0.004;
      holePlate.castShadow = false;
      holePlate.receiveShadow = true;
      group.add(holePlate);
    }

    // Authentic silver/white laser-etched THORLABS corner plate
    const badgeW = Math.min(5.2, width * 0.28);
    const badgeH = badgeW * 0.25;
    const badge = new THREE.Mesh(new THREE.PlaneGeometry(badgeW, badgeH), mats.breadboardBadge);
    badge.rotation.x = -Math.PI / 2;
    badge.position.set(-width / 2 + badgeW * 0.5 + cornerOffsetX + 1.1, 0.009, depth / 2 - 1.15);
    badge.castShadow = false;
    group.add(badge);

    return group;
  });
}
