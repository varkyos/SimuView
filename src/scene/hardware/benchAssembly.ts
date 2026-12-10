import * as THREE from 'three';
import type { OpticalParams, OpticalTelemetry, OutputMode } from '../../types/optics';
import { batchStaticSubtree } from '../gpu/staticBatcher';
import { createBreadboard } from './breadboard';
import {
  createChipRig,
  createFiberClamp,
  createInputUHNA3Fiber,
  createOutputUHNA3Fiber,
  createTranslationStageAndClamp,
} from './fibersAndChip';
import { createOpaFarFieldScreenRig } from './opaScreen';
import {
  createCollimatorLens,
  createDetectorPatchFiber,
  createFiberPort,
  createLaserSourceRig,
  createPolarizerRig,
  createTabletopPhotodetectorRig,
} from './optics';

export interface OpticalBenchRig {
  group: THREE.Group;
  /**
   * Updates animated hardware, dual-mode visibility (`opa` vs `photodetector`),
   * PIC-OPA emitters/heaters, Far-Field Projection Screen shader, and live OLED displays.
   * Returns `true` ONLY when shadow-casting mechanical geometry changed (mode switch or
   * polarizer angle change), enabling demand-only shadow map updates in SceneController.
   */
  update: (params: OpticalParams, telemetry: OpticalTelemetry, dt: number) => boolean;
  dispose: () => void;
}

/**
 * Assembles the complete dual-mode 3D Thorlabs optical benchtop with museum-grade
 * CAD-replica fidelity, static geometry batching per mode group, and zero-idle-upload
 * hybrid GPU displays.
 */
export function createOpticalBenchRig(): OpticalBenchRig {
  const bench = new THREE.Group();
  bench.name = 'thorlabs-optical-bench';

  // ---------------------------------------------------------------------------
  // 1. Always-visible shared benchtop & input optical train (batched statically)
  // ---------------------------------------------------------------------------
  const sharedGroup = new THREE.Group();
  sharedGroup.name = 'shared-bench-and-input-train';

  sharedGroup.add(createBreadboard());

  const laserRig = createLaserSourceRig();
  sharedGroup.add(laserRig.group);
  sharedGroup.add(createCollimatorLens());

  const polarizerRig = createPolarizerRig();
  sharedGroup.add(polarizerRig.group);
  sharedGroup.add(createFiberPort('input'));

  sharedGroup.add(createInputUHNA3Fiber());
  sharedGroup.add(createFiberClamp('input'));
  sharedGroup.add(createTranslationStageAndClamp());

  batchStaticSubtree(sharedGroup);
  bench.add(sharedGroup);

  // Dual-mode photonic chip (classic waveguide vs PIC-OPA die)
  const chipRig = createChipRig();
  bench.add(chipRig.group);

  // ---------------------------------------------------------------------------
  // 2. Photodetector output branch (batched internally, toggled as one group)
  // ---------------------------------------------------------------------------
  const photodetectorOutputGroup = new THREE.Group();
  photodetectorOutputGroup.name = 'photodetector-output-branch';
  photodetectorOutputGroup.userData.dynamic = true;

  photodetectorOutputGroup.add(createOutputUHNA3Fiber());
  photodetectorOutputGroup.add(createFiberClamp('output'));
  photodetectorOutputGroup.add(createFiberPort('output'));
  photodetectorOutputGroup.add(createDetectorPatchFiber());

  const detectorRig = createTabletopPhotodetectorRig();
  photodetectorOutputGroup.add(detectorRig.group);

  batchStaticSubtree(photodetectorOutputGroup);
  bench.add(photodetectorOutputGroup);

  // ---------------------------------------------------------------------------
  // 3. PIC-OPA Far-Field Projection Screen branch (batched internally)
  // ---------------------------------------------------------------------------
  const opaOutputGroup = new THREE.Group();
  opaOutputGroup.name = 'opa-output-branch';
  opaOutputGroup.userData.dynamic = true;

  const opaScreenRig = createOpaFarFieldScreenRig();
  opaOutputGroup.add(opaScreenRig.group);

  batchStaticSubtree(opaOutputGroup);
  bench.add(opaOutputGroup);

  // Runtime state tracking
  let traceElapsed = 0;
  const TRACE_INTERVAL = 0.1; // 10 Hz uniform-only oscilloscope trace shift

  let lastLaserPower = -1;
  let lastLaserWavelength = -1;
  let lastPolarizerDeg = Number.NaN;
  let lastOutputMode: OutputMode | null = null;

  return {
    group: bench,
    update: (params: OpticalParams, telemetry: OpticalTelemetry, dt: number): boolean => {
      const modeChanged = params.outputMode !== lastOutputMode;
      const polarizerMoved = params.polarizerAngleDeg !== lastPolarizerDeg;

      if (modeChanged) {
        lastOutputMode = params.outputMode;
        const isOpa = params.outputMode === 'opa';
        opaOutputGroup.visible = isOpa;
        photodetectorOutputGroup.visible = !isOpa;
      }

      if (polarizerMoved) {
        lastPolarizerDeg = params.polarizerAngleDeg;
        polarizerRig.setAngleDeg(params.polarizerAngleDeg);
      }

      // Update dual-mode photonic chip (PIC-OPA waveguides, phase shifters, end-fire/surface emitters & overhead canopy)
      const chipChanged = chipRig.update(params, telemetry, dt);

      let screenChanged = false;
      if (params.outputMode === 'opa') {
        screenChanged = opaScreenRig.update(params, telemetry, dt);
      } else {
        detectorRig.updateDisplay(params, telemetry);
        traceElapsed += dt;
        if (traceElapsed >= TRACE_INTERVAL) {
          traceElapsed = 0;
          detectorRig.pushTraceSample(telemetry.detectedPowerDbm);
        }
      }

      // Dirty-checked S1FC1550 Laser OLED upload
      if (
        Math.abs(params.laserPowerMw - lastLaserPower) > 0.01 ||
        Math.abs(params.wavelengthNm - lastLaserWavelength) > 0.01
      ) {
        lastLaserPower = params.laserPowerMw;
        lastLaserWavelength = params.wavelengthNm;
        laserRig.updateDisplay(params.laserPowerMw, params.wavelengthNm);
      }

      return modeChanged || polarizerMoved || chipChanged || screenChanged;
    },
    dispose: () => {
      laserRig.dispose();
      chipRig.dispose?.();
      detectorRig.dispose();
      opaScreenRig.dispose();
    },
  };
}

/**
 * Backward-compatible helper returning just the assembled THREE.Group.
 */
export function createOpticalBench(): THREE.Group {
  return createOpticalBenchRig().group;
}
