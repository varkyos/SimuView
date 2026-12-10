import * as THREE from 'three';
import { LIGHT_SEGMENTS, OPTICAL_AXIS_Y, POSITIONS } from '../layout';
import type { CompiledCircuitScene } from '../../circuit/circuitSchema';
import type {
  GpuQualityMode,
  LightSegmentConfig,
  LightSegmentId,
  OpticalParams,
  OpticalTelemetry,
} from '../../types/optics';
import {
  createLightPath,
  createLightPathFromCompiled,
  type LightPathAssembly,
} from './lightPath';
import { OpaBeamSystem } from './OpaBeamSystem';

interface PolarizationIndicator {
  group: THREE.Group;
  rotatingGroup: THREE.Group;
  ringMaterial: THREE.MeshBasicMaterial;
  arrowMaterial: THREE.MeshBasicMaterial;
  geometries: THREE.BufferGeometry[];
}

export class BeamSystem {
  public readonly group: THREE.Group;
  private lightPath: LightPathAssembly;
  private readonly opaBeamSystem: OpaBeamSystem;
  private readonly polarizationIndicator: PolarizationIndicator;

  // Reusable scratch objects (zero per-call allocations during slider drags)
  private readonly polBaseColor = new THREE.Color(0xff4f94);
  private readonly polCoolColor = new THREE.Color(0xb85cff);
  private readonly polWarmColor = new THREE.Color(0xff5e2b);
  private readonly scratchPolColor = new THREE.Color();
  private readonly scratchOrigin = new THREE.Vector3();

  private lastParams: OpticalParams | null = null;
  private lastTelemetry: OpticalTelemetry | null = null;
  private elapsedTime = 0;
  private isPlaying = true;
  private flowSpeed = 1.0;

  constructor(configs: LightSegmentConfig[] = LIGHT_SEGMENTS) {
    this.group = new THREE.Group();
    this.group.name = 'beam-system-root';

    this.lightPath = createLightPath(configs);
    this.group.add(this.lightPath.group);

    // Pure GPU TSL PIC-OPA free-space steered beams, 3D radiation lobe shell & near-field phase fronts
    this.opaBeamSystem = new OpaBeamSystem();
    this.group.add(this.opaBeamSystem.group);

    // Free-space polarization vector ring right after the Polarizer (x = -12.6 by default)
    this.polarizationIndicator = this.createPolarizationIndicator();
    this.polarizationIndicator.group.position.set(POSITIONS.polarizer + 1.9, OPTICAL_AXIS_Y, 0);
    this.group.add(this.polarizationIndicator.group);
  }

  private createPolarizationIndicator(): PolarizationIndicator {
    const group = new THREE.Group();
    group.name = 'polarization-vector-indicator';

    const rotatingGroup = new THREE.Group();
    group.add(rotatingGroup);

    const geometries: THREE.BufferGeometry[] = [];

    const ringMaterial = new THREE.MeshBasicMaterial({
      color: 0xff5e9c,
      transparent: true,
      opacity: 0.36,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.FrontSide,
      toneMapped: false,
    });

    const arrowMaterial = new THREE.MeshBasicMaterial({
      color: 0xffc8e2,
      transparent: true,
      opacity: 0.78,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.FrontSide,
      toneMapped: false,
    });

    // Translucent ring in YZ plane (normal along +X)
    const ringGeo = new THREE.TorusGeometry(0.68, 0.024, 8, 28);
    ringGeo.rotateY(Math.PI / 2);
    geometries.push(ringGeo);
    const ringMesh = new THREE.Mesh(ringGeo, ringMaterial);
    ringMesh.renderOrder = 12;
    rotatingGroup.add(ringMesh);

    // Double-headed E-field vector along local Y axis (rotates around X with polarizerAngleDeg)
    const shaftGeo = new THREE.CylinderGeometry(0.02, 0.02, 1.04, 8);
    geometries.push(shaftGeo);
    const shaftMesh = new THREE.Mesh(shaftGeo, arrowMaterial);
    shaftMesh.renderOrder = 13;
    rotatingGroup.add(shaftMesh);

    const coneGeo = new THREE.ConeGeometry(0.068, 0.19, 8);
    geometries.push(coneGeo);

    const topCone = new THREE.Mesh(coneGeo, arrowMaterial);
    topCone.position.set(0, 0.56, 0);
    topCone.renderOrder = 13;
    rotatingGroup.add(topCone);

    const bottomCone = new THREE.Mesh(coneGeo, arrowMaterial);
    bottomCone.position.set(0, -0.56, 0);
    bottomCone.rotation.z = Math.PI;
    bottomCone.renderOrder = 13;
    rotatingGroup.add(bottomCone);

    return { group, rotatingGroup, ringMaterial, arrowMaterial, geometries };
  }

  /**
   * Rebuilds the merged 2-draw-call TSL Uber-Beam, polarization indicator, and
   * PIC-OPA radiation anchor cleanly from any imported `CompiledCircuitScene`.
   */
  public rebuildFromCircuit(compiled: CompiledCircuitScene): void {
    // 1. Dispose old merged beam geometry & materials
    this.group.remove(this.lightPath.group);
    try {
      this.lightPath.dispose();
    } catch {
      // Ignore teardown errors on prior renderer
    }

    // 2. Build new 2-draw-call merged Uber-Beam (or empty group for Blank Breadboard)
    this.lightPath = createLightPathFromCompiled(
      compiled.segments,
      Boolean(compiled.primaryPolarizerNode)
    );
    this.group.add(this.lightPath.group);

    // Sync accumulated time immediately so wavefronts don't jump
    if (this.lightPath.coreHandle && this.lightPath.haloHandle) {
      this.lightPath.coreHandle.uniforms.uTime.value = this.elapsedTime;
      this.lightPath.haloHandle.uniforms.uTime.value = this.elapsedTime;
    }

    // 3. Position polarization vector ring ahead of primaryPolarizerNode (or hide if none)
    const polNode = compiled.primaryPolarizerNode;
    if (polNode) {
      const outPort =
        polNode.portsWorld.out ??
        Object.values(polNode.portsWorld).find((p) => p.normal3D[0] !== 0 || p.normal3D[2] !== 0);
      if (outPort) {
        this.polarizationIndicator.group.position.set(
          outPort.position3D[0] + outPort.normal3D[0] * 1.4,
          outPort.position3D[1],
          outPort.position3D[2] + outPort.normal3D[2] * 1.4
        );
      } else {
        const cosR = Math.cos(polNode.rotationRad);
        const sinR = Math.sin(polNode.rotationRad);
        this.polarizationIndicator.group.position.set(
          polNode.position3D[0] + cosR * 1.9,
          compiled.opticalAxisY,
          polNode.position3D[2] - sinR * 1.9
        );
      }
      this.polarizationIndicator.group.rotation.set(0, polNode.rotationRad, 0);
      this.polarizationIndicator.group.visible = true;
    } else {
      this.polarizationIndicator.group.visible = false;
    }

    // 4. Anchor & enable/disable OpaBeamSystem based on compiled OPA chip & screen
    if (compiled.hasOpaChip && compiled.opaNode) {
      const opaNode = compiled.opaNode;
      const facetPort =
        opaNode.portsWorld.out ??
        Object.values(opaNode.portsWorld).find((p) => p.type === 'opa-facet');

      if (facetPort) {
        this.scratchOrigin.set(...facetPort.position3D);
      } else {
        const cosR = Math.cos(opaNode.rotationRad);
        const sinR = Math.sin(opaNode.rotationRad);
        this.scratchOrigin.set(
          opaNode.position3D[0] + cosR * POSITIONS.chipHalfLength,
          compiled.opticalAxisY,
          opaNode.position3D[2] - sinR * POSITIONS.chipHalfLength
        );
      }

      let screenDist = POSITIONS.opaScreenX - POSITIONS.chipHalfLength;
      if (compiled.opaScreenNode) {
        const sx = compiled.opaScreenNode.position3D[0] - this.scratchOrigin.x;
        const sz = compiled.opaScreenNode.position3D[2] - this.scratchOrigin.z;
        const fwdX = Math.cos(opaNode.rotationRad);
        const fwdZ = -Math.sin(opaNode.rotationRad);
        const projected = sx * fwdX + sz * fwdZ;
        screenDist = projected > 2.5 ? projected : Math.hypot(sx, sz);
        screenDist = THREE.MathUtils.clamp(screenDist, 4.0, 48.0);
      }

      const chipCenterVec = new THREE.Vector3(
        opaNode.position3D[0],
        compiled.opticalAxisY,
        opaNode.position3D[2],
      );
      this.opaBeamSystem.setAnchor(this.scratchOrigin, opaNode.rotationRad, screenDist, chipCenterVec);
      this.opaBeamSystem.setEnabledForCircuit(true);
    } else {
      this.opaBeamSystem.setEnabledForCircuit(false);
    }

    // 5. Re-apply active optical parameters immediately
    if (this.lastParams && this.lastTelemetry) {
      this.applyOpticalState(this.lastParams, this.lastTelemetry);
    }
  }

  public setPlaying(playing: boolean): void {
    this.isPlaying = playing;
    this.opaBeamSystem.setPlaying(playing);
  }

  public setFlowSpeed(speed: number): void {
    this.flowSpeed = Math.max(0, speed);
    this.opaBeamSystem.setFlowSpeed(this.flowSpeed);
  }

  public setQualityMode(mode: GpuQualityMode): void {
    this.opaBeamSystem.setQualityMode(mode);
    if (this.lastParams && this.lastTelemetry) {
      this.opaBeamSystem.applyOpticalState(this.lastParams, this.lastTelemetry);
    }
  }

  public setSegmentIntensity(_id: LightSegmentId, _intensity: number): void {
    // Dynamic per-segment base intensities are baked per-vertex on rebuildFromCircuit()
  }

  public getTotalLength(): number {
    return this.lightPath.totalLength;
  }

  public applyOpticalState(params: OpticalParams, telemetry: OpticalTelemetry): void {
    this.lastParams = params;
    this.lastTelemetry = telemetry;

    const wavelengthShift = THREE.MathUtils.clamp((params.wavelengthNm - 1550) / 30, -1, 1);
    const powerScale = THREE.MathUtils.clamp(
      0.35 + Math.sqrt(Math.max(params.laserPowerMw, 0.1) / 10) * 0.65,
      0.35,
      1.6
    );
    const polRad = (params.polarizerAngleDeg * Math.PI) / 180;
    const polTrans = THREE.MathUtils.clamp(telemetry.polarizerTransmission, 0, 1);

    // 1. Update merged uber-beam TSL uniforms & per-segment intensities
    if (telemetry.solverResult && this.lightPath.updateSegmentIntensities) {
      this.lightPath.updateSegmentIntensities(
        telemetry.solverResult.connectionPowerMw,
        Math.max(params.laserPowerMw, 0.1)
      );
    }
    if (this.lightPath.coreHandle && this.lightPath.haloHandle) {
      const coreU = this.lightPath.coreHandle.uniforms;
      const haloU = this.lightPath.haloHandle.uniforms;

      coreU.uPolarizerTrans.value = polTrans;
      haloU.uPolarizerTrans.value = polTrans;

      coreU.uWavelengthShift.value = wavelengthShift;
      haloU.uWavelengthShift.value = wavelengthShift;

      coreU.uPowerScale.value = powerScale;
      haloU.uPowerScale.value = powerScale;

      coreU.uPolarizationAngle.value = polRad;
      haloU.uPolarizationAngle.value = polRad;
    }

    // 2. Update PIC-OPA free-space steered beams, 3D radiation shell & coherent wavefronts
    this.opaBeamSystem.applyOpticalState(params, telemetry);

    // 3. Update free-space polarization vector ring (zero allocations)
    if (this.polarizationIndicator.group.visible) {
      this.polarizationIndicator.rotatingGroup.rotation.x = polRad;
      const polVis = THREE.MathUtils.clamp(0.25 + polTrans * 0.75, 0.25, 1.0);
      this.polarizationIndicator.ringMaterial.opacity = 0.34 * polVis;
      this.polarizationIndicator.arrowMaterial.opacity = 0.78 * polVis;

      this.scratchPolColor.copy(this.polBaseColor);
      if (wavelengthShift < 0) {
        this.scratchPolColor.lerp(this.polCoolColor, -wavelengthShift);
      } else if (wavelengthShift > 0) {
        this.scratchPolColor.lerp(this.polWarmColor, wavelengthShift);
      }
      this.polarizationIndicator.ringMaterial.color.copy(this.scratchPolColor);
    }
  }

  public update(deltaSeconds: number): void {
    if (!this.isPlaying) {
      return;
    }

    const clampedDelta = Math.min(Math.max(deltaSeconds, 0), 0.1);
    this.elapsedTime += clampedDelta * this.flowSpeed;

    if (this.lightPath.coreHandle && this.lightPath.haloHandle) {
      this.lightPath.coreHandle.uniforms.uTime.value = this.elapsedTime;
      this.lightPath.haloHandle.uniforms.uTime.value = this.elapsedTime;
    }

    this.opaBeamSystem.update(deltaSeconds);
  }

  public dispose(): void {
    this.lightPath.dispose();
    this.opaBeamSystem.dispose();

    for (const geo of this.polarizationIndicator.geometries) {
      geo.dispose();
    }
    this.polarizationIndicator.ringMaterial.dispose();
    this.polarizationIndicator.arrowMaterial.dispose();
  }
}
