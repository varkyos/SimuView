import * as THREE from 'three';
import { getHardwareMaterials } from '../materials';
import { loadThorlabsModelOrFallback } from '../modelLoader';

export interface PostAssemblyOptions {
  /** Base rotation around Y in radians (for BA1S slot orientation) */
  baseRotationY?: number;
  /** Angle around Y for the post holder's thumbscrew */
  thumbscrewAngle?: number;
  /** Height of the PH2/PH3 post holder in scene units (1 unit = 10 mm) */
  holderHeight?: number;
  /** Post outer radius (default 0.635 = Ø1/2" / 12.7 mm) */
  postRadius?: number;
  /** Whether to include the BA1S mounting base */
  includeBase?: boolean;
}

/**
 * Thorlabs BA1S-style slotted mounting base (25 x 4.8 x 25 mm -> 2.5 x 0.48 x 2.5 units).
 * Features authentic counterbored slots + stainless 1/4"-20 SHCS bolt with dark hex socket & washer.
 */
export function createMountingBase(partNumber = 'BA1S'): THREE.Group {
  return loadThorlabsModelOrFallback(partNumber, () => {
    const mats = getHardwareMaterials();
    const group = new THREE.Group();
    group.name = 'BA1S-base';

    const plate = new THREE.Mesh(new THREE.BoxGeometry(2.5, 0.42, 2.5), mats.blackAnodized);
    plate.position.y = 0.21;
    plate.castShadow = true;
    plate.receiveShadow = true;
    group.add(plate);

    const topStep = new THREE.Mesh(new THREE.BoxGeometry(2.34, 0.06, 2.34), mats.blackAnodizedSatin);
    topStep.position.y = 0.45;
    topStep.castShadow = false;
    topStep.receiveShadow = true;
    group.add(topStep);

    const slotGeo = new THREE.BoxGeometry(0.62, 0.08, 0.36);
    for (const side of [-1, 1]) {
      const slot = new THREE.Mesh(slotGeo, mats.blackAnodizedDark);
      slot.position.set(side * 0.88, 0.455, 0);
      slot.castShadow = false;
      group.add(slot);
    }

    // Bright stainless steel washer + 1/4"-20 SHCS bolt with dark hex socket recess
    const washer = new THREE.Mesh(
      new THREE.CylinderGeometry(0.3, 0.3, 0.055, 14),
      mats.silverAnodized
    );
    washer.position.set(-0.85, 0.508, 0);
    washer.castShadow = false;
    group.add(washer);

    const capScrew = new THREE.Mesh(
      new THREE.CylinderGeometry(0.21, 0.21, 0.26, 14),
      mats.knurledSteel
    );
    capScrew.position.set(-0.85, 0.65, 0);
    capScrew.castShadow = false;
    group.add(capScrew);

    const hexSocket = new THREE.Mesh(
      new THREE.CylinderGeometry(0.11, 0.11, 0.03, 6),
      mats.blackAnodizedDark
    );
    hexSocket.position.set(-0.85, 0.785, 0);
    hexSocket.castShadow = false;
    group.add(hexSocket);

    return group;
  });
}

/**
 * Thorlabs PH2/PH3 black-anodized Ø1/2" post holder with bottom relief groove
 * and silver knurled 8-32 thumbscrew featuring a dark recessed hex bore.
 */
export function createPostHolder(
  height = 3.2,
  thumbscrewAngle = Math.PI * 0.25,
  partNumber = 'PH3'
): THREE.Group {
  return loadThorlabsModelOrFallback(partNumber, () => {
    const mats = getHardwareMaterials();
    const group = new THREE.Group();
    group.name = `${partNumber}-post-holder`;

    const outerR = 0.84;
    const innerR = 0.67;

    // Lower flared base collar + machined relief groove
    const baseCollar = new THREE.Mesh(
      new THREE.CylinderGeometry(outerR + 0.07, outerR + 0.12, 0.32, 20),
      mats.blackAnodized
    );
    baseCollar.position.y = 0.16;
    baseCollar.castShadow = true;
    baseCollar.receiveShadow = true;
    group.add(baseCollar);

    const reliefGroove = new THREE.Mesh(
      new THREE.CylinderGeometry(outerR - 0.05, outerR - 0.05, 0.1, 20),
      mats.blackAnodizedDark
    );
    reliefGroove.position.y = 0.36;
    reliefGroove.castShadow = false;
    group.add(reliefGroove);

    // Main cylindrical body
    const body = new THREE.Mesh(
      new THREE.CylinderGeometry(outerR, outerR, height - 0.4, 22),
      mats.blackAnodized
    );
    body.position.y = 0.4 + (height - 0.4) / 2;
    body.castShadow = true;
    body.receiveShadow = true;
    group.add(body);

    // Top chamfer ring
    const topRing = new THREE.Mesh(
      new THREE.TorusGeometry((outerR + innerR) / 2, (outerR - innerR) / 2, 10, 22),
      mats.blackAnodizedSatin
    );
    topRing.rotation.x = Math.PI / 2;
    topRing.position.y = height - 0.04;
    topRing.castShadow = false;
    group.add(topRing);

    const bore = new THREE.Mesh(
      new THREE.CylinderGeometry(innerR, innerR, 0.04, 18),
      mats.blackAnodizedDark
    );
    bore.position.y = height - 0.01;
    bore.castShadow = false;
    group.add(bore);

    // Silver knurled 8-32 thumbscrew with dark recessed hex bore
    const screwGroup = new THREE.Group();
    screwGroup.position.y = height - 0.55;
    screwGroup.rotation.y = thumbscrewAngle;

    const boss = new THREE.Mesh(
      new THREE.CylinderGeometry(0.24, 0.26, 0.32, 12),
      mats.blackAnodizedSatin
    );
    boss.rotation.z = Math.PI / 2;
    boss.position.x = outerR + 0.1;
    boss.castShadow = false;
    screwGroup.add(boss);

    const shaft = new THREE.Mesh(
      new THREE.CylinderGeometry(0.11, 0.11, 0.42, 10),
      mats.stainlessSteel
    );
    shaft.rotation.z = Math.PI / 2;
    shaft.position.x = outerR + 0.34;
    shaft.castShadow = false;
    screwGroup.add(shaft);

    const knob = new THREE.Mesh(
      new THREE.CylinderGeometry(0.32, 0.32, 0.36, 16),
      mats.knurledSteel
    );
    knob.rotation.z = Math.PI / 2;
    knob.position.x = outerR + 0.66;
    knob.castShadow = false;
    screwGroup.add(knob);

    const hexBore = new THREE.Mesh(
      new THREE.CylinderGeometry(0.12, 0.12, 0.03, 6),
      mats.blackAnodizedDark
    );
    hexBore.rotation.z = Math.PI / 2;
    hexBore.position.x = outerR + 0.85;
    hexBore.castShadow = false;
    screwGroup.add(hexBore);

    group.add(screwGroup);
    return group;
  });
}

/**
 * Thorlabs TR2/TR3 Ø1/2" brushed stainless steel optical post with top chamfer
 * and cross-drilled hex adjustment through-hole.
 */
export function createOpticalPost(
  bottomY: number,
  topY: number,
  radius = 0.635,
  partNumber = 'TR3'
): THREE.Group {
  const length = Math.max(0.4, topY - bottomY);
  return loadThorlabsModelOrFallback(partNumber, () => {
    const mats = getHardwareMaterials();
    const group = new THREE.Group();
    group.name = `${partNumber}-optical-post`;

    const chamferH = 0.08;
    const shaftLen = Math.max(0.2, length - chamferH);

    const post = new THREE.Mesh(
      new THREE.CylinderGeometry(radius, radius, shaftLen, 20),
      mats.stainlessSteel
    );
    post.position.y = bottomY + shaftLen / 2;
    post.castShadow = true;
    post.receiveShadow = true;
    group.add(post);

    // Top beveled chamfer cap
    const topChamfer = new THREE.Mesh(
      new THREE.CylinderGeometry(radius * 0.84, radius, chamferH, 20),
      mats.stainlessSteel
    );
    topChamfer.position.y = topY - chamferH / 2;
    topChamfer.castShadow = false;
    group.add(topChamfer);

    // Cross-drilled hex adjustment through-hole near top
    const hole = new THREE.Mesh(
      new THREE.CylinderGeometry(0.12, 0.12, radius * 2.02, 10),
      mats.blackAnodizedDark
    );
    hole.rotation.z = Math.PI / 2;
    hole.position.y = Math.max(bottomY + 0.5, topY - 0.65);
    hole.castShadow = false;
    group.add(hole);

    return group;
  });
}

/**
 * Complete Thorlabs mounting stack: BA1S base (optional) + PH2/PH3 post holder + TR2/TR3 post
 * rising from breadboard top (y = 0) up to `targetHeight`.
 */
export function createPostAssembly(
  targetHeight: number,
  options: PostAssemblyOptions = {}
): THREE.Group {
  const {
    baseRotationY = 0,
    thumbscrewAngle = Math.PI * 0.28,
    holderHeight = Math.min(3.4, Math.max(1.8, targetHeight * 0.5)),
    postRadius = 0.635,
    includeBase = true,
  } = options;

  const assembly = new THREE.Group();
  assembly.name = 'thorlabs-post-assembly';

  let currentY = 0;

  if (includeBase) {
    const base = createMountingBase('BA1S');
    base.rotation.y = baseRotationY;
    assembly.add(base);
    currentY = 0.48;
  }

  const holderPart = holderHeight <= 2.6 ? 'PH2' : 'PH3';
  const holder = createPostHolder(holderHeight, thumbscrewAngle, holderPart);
  holder.position.y = currentY;
  assembly.add(holder);

  const postPart = targetHeight - currentY <= 4.2 ? 'TR2' : 'TR3';
  const postBottomY = currentY + 0.4;
  const postTopY = Math.max(postBottomY + 0.5, targetHeight);
  const post = createOpticalPost(postBottomY, postTopY, postRadius, postPart);
  assembly.add(post);

  return assembly;
}
