export type FdtdStructureKind =
  | 'waveguide'
  | 'edge-coupler'
  | 'mmi-splitter'
  | 'opa-emitters'
  | 'microring';

export interface FdtdConfig {
  structure: FdtdStructureKind;
  wavelengthNm: number;
  coreWidthUm: number;
  gapZUm: number;
  dxUm: number;
  phaseStepRad: number;
}

export interface FdtdFluxMetrics {
  step: number;
  fluxIn: number;
  fluxOut: number;
  transmissionPct: number;
  maxAbsEz: number;
}

export const FDTD_NX = 192;
export const FDTD_NY = 128;
const DX_UM = 0.05; // 50 nm grid spacing
const COURANT_S = 0.5; // < 1/sqrt(2)

export class Fdtd2DEngine {
  public readonly nx = FDTD_NX;
  public readonly ny = FDTD_NY;
  public readonly ez = new Float32Array(FDTD_NX * FDTD_NY);
  public readonly hx = new Float32Array(FDTD_NX * FDTD_NY);
  public readonly hy = new Float32Array(FDTD_NX * FDTD_NY);
  public readonly eps = new Float32Array(FDTD_NX * FDTD_NY);
  public readonly sigmaE = new Float32Array(FDTD_NX * FDTD_NY);
  public readonly sigmaH = new Float32Array(FDTD_NX * FDTD_NY);

  public stepCount = 0;
  private config: FdtdConfig;
  private fluxInAccum = 0;
  private fluxOutAccum = 0;
  private fluxSamples = 0;

  constructor(config: FdtdConfig) {
    this.config = { ...config };
    this.rebuildGeometry(config);
  }

  public rebuildGeometry(config: FdtdConfig): void {
    this.config = { ...config };
    this.resetFields();

    const nx = this.nx;
    const ny = this.ny;
    const pml = 14;
    const sigmaMax = 0.35;

    for (let y = 0; y < ny; y += 1) {
      for (let x = 0; x < nx; x += 1) {
        const idx = y * nx + x;
        this.eps[idx] = 1.44 * 1.44; // SiO2 cladding background

        const dxPml = Math.max(0, pml - x, x - (nx - 1 - pml)) / pml;
        const dyPml = Math.max(0, pml - y, y - (ny - 1 - pml)) / pml;
        const s = sigmaMax * (dxPml * dxPml + dyPml * dyPml);
        this.sigmaE[idx] = s;
        this.sigmaH[idx] = s;
      }
    }

    const cy = Math.floor(ny / 2);
    const halfW = Math.max(2, Math.round((config.coreWidthUm * 0.2) / DX_UM));
    const nCore2 = 1.985 * 1.985; // SiN core

    if (config.structure === 'waveguide') {
      for (let y = cy - halfW; y <= cy + halfW; y += 1) {
        if (y < 0 || y >= ny) continue;
        for (let x = 0; x < nx; x += 1) {
          this.eps[y * nx + x] = nCore2;
        }
      }
    } else if (config.structure === 'edge-coupler') {
      const gapCells = Math.max(0, Math.min(40, Math.round(config.gapZUm / (DX_UM * 5))));
      const dyCells = Math.round(config.dxUm / (DX_UM * 5));
      const facetX = 54;
      const chipStartX = facetX + gapCells;
      // Fiber core on left
      const fiberHalf = Math.max(4, Math.round(0.45 / DX_UM));
      for (let y = cy - fiberHalf + dyCells; y <= cy + fiberHalf + dyCells; y += 1) {
        if (y < 0 || y >= ny) continue;
        for (let x = 0; x < facetX; x += 1) {
          this.eps[y * nx + x] = 1.48 * 1.48;
        }
      }
      // Air gap
      for (let y = 0; y < ny; y += 1) {
        for (let x = facetX; x < chipStartX; x += 1) {
          this.eps[y * nx + x] = 1.0;
        }
      }
      // SiN waveguide on right
      for (let y = cy - halfW; y <= cy + halfW; y += 1) {
        if (y < 0 || y >= ny) continue;
        for (let x = chipStartX; x < nx; x += 1) {
          this.eps[y * nx + x] = nCore2;
        }
      }
    } else if (config.structure === 'mmi-splitter') {
      for (let y = cy - halfW; y <= cy + halfW; y += 1) {
        for (let x = 0; x < 64; x += 1) this.eps[y * nx + x] = nCore2;
      }
      for (let y = cy - 16; y <= cy + 16; y += 1) {
        for (let x = 64; x < 124; x += 1) this.eps[y * nx + x] = nCore2;
      }
      for (const offset of [-10, 10]) {
        for (let y = cy + offset - halfW; y <= cy + offset + halfW; y += 1) {
          if (y < 0 || y >= ny) continue;
          for (let x = 124; x < nx; x += 1) this.eps[y * nx + x] = nCore2;
        }
      }
    } else if (config.structure === 'opa-emitters') {
      const pitchCells = 12;
      for (let e = -2; e <= 2; e += 1) {
        const ey = cy + e * pitchCells;
        for (let y = ey - 2; y <= ey + 2; y += 1) {
          if (y < 0 || y >= ny) continue;
          for (let x = 0; x < 72; x += 1) this.eps[y * nx + x] = nCore2;
        }
      }
      for (let y = 0; y < ny; y += 1) {
        for (let x = 72; x < nx; x += 1) this.eps[y * nx + x] = 1.0; // free-space
      }
    } else if (config.structure === 'microring') {
      for (let y = cy + 20 - 3; y <= cy + 20 + 3; y += 1) {
        if (y < 0 || y >= ny) continue;
        for (let x = 0; x < nx; x += 1) this.eps[y * nx + x] = nCore2;
      }
      const rOut = 22;
      const rIn = 15;
      const rcx = Math.floor(nx * 0.5);
      const rcy = cy - 6;
      for (let y = 0; y < ny; y += 1) {
        for (let x = 0; x < nx; x += 1) {
          const r = Math.hypot(x - rcx, y - rcy);
          if (r >= rIn && r <= rOut) this.eps[y * nx + x] = nCore2;
        }
      }
    }
  }

  public resetFields(): void {
    this.ez.fill(0);
    this.hx.fill(0);
    this.hy.fill(0);
    this.stepCount = 0;
    this.fluxInAccum = 0;
    this.fluxOutAccum = 0;
    this.fluxSamples = 0;
  }

  public step(numSteps = 6): FdtdFluxMetrics {
    const nx = this.nx;
    const ny = this.ny;
    const omega = (2 * Math.PI * COURANT_S * DX_UM) / Math.max(0.4, this.config.wavelengthNm / 1000);
    const cy = Math.floor(ny / 2);

    let maxAbsEz = 0;

    for (let s = 0; s < numSteps; s += 1) {
      this.stepCount += 1;

      // 1. Update Hx, Hy
      for (let y = 0; y < ny - 1; y += 1) {
        const row = y * nx;
        const nextRow = (y + 1) * nx;
        for (let x = 0; x < nx - 1; x += 1) {
          const idx = row + x;
          const damp = 1 / (1 + this.sigmaH[idx]);
          const decay = (1 - this.sigmaH[idx]) * damp;
          this.hx[idx] = decay * this.hx[idx] - COURANT_S * damp * (this.ez[nextRow + x] - this.ez[idx]);
          this.hy[idx] = decay * this.hy[idx] + COURANT_S * damp * (this.ez[idx + 1] - this.ez[idx]);
        }
      }

      // 2. Update Ez
      for (let y = 1; y < ny - 1; y += 1) {
        const row = y * nx;
        const prevRow = (y - 1) * nx;
        for (let x = 1; x < nx - 1; x += 1) {
          const idx = row + x;
          const damp = 1 / (1 + this.sigmaE[idx]);
          const decay = (1 - this.sigmaE[idx]) * damp;
          const curlH = this.hy[idx] - this.hy[idx - 1] - (this.hx[idx] - this.hx[prevRow + x]);
          const ezNext = decay * this.ez[idx] + (COURANT_S / this.eps[idx]) * damp * curlH;
          this.ez[idx] = ezNext;
        }
      }

      // 3. Soft CW Gaussian / phased-array source
      const ramp = Math.min(1, this.stepCount / 30);
      const srcX = 24;
      if (this.config.structure === 'opa-emitters') {
        for (let e = -2; e <= 2; e += 1) {
          const ey = cy + e * 12;
          const phase = e * this.config.phaseStepRad;
          const val = ramp * Math.sin(omega * this.stepCount - phase);
          for (let dy = -2; dy <= 2; dy += 1) {
            const y = ey + dy;
            if (y > 1 && y < ny - 1) {
              this.ez[y * nx + srcX] += val * 0.45;
            }
          }
        }
      } else {
        const srcY = this.config.structure === 'microring' ? cy + 20 : cy;
        const val = ramp * Math.sin(omega * this.stepCount);
        for (let dy = -4; dy <= 4; dy += 1) {
          const y = srcY + dy;
          if (y > 1 && y < ny - 1) {
            const w = Math.exp(-(dy * dy) / 8);
            this.ez[y * nx + srcX] += val * w * 0.5;
          }
        }
      }

      // 4. Flux monitors at x=36 (in) and x=168 (out)
      let fIn = 0;
      let fOut = 0;
      for (let y = 18; y < ny - 18; y += 1) {
        const iIn = y * nx + 36;
        const iOut = y * nx + 168;
        fIn += this.ez[iIn] * this.ez[iIn];
        fOut += this.ez[iOut] * this.ez[iOut];
      }
      this.fluxInAccum += fIn;
      this.fluxOutAccum += fOut;
      this.fluxSamples += 1;
    }

    for (let i = 0; i < this.ez.length; i += 1) {
      const a = Math.abs(this.ez[i]);
      if (a > maxAbsEz) maxAbsEz = a;
    }

    const avgIn = this.fluxSamples > 0 ? this.fluxInAccum / this.fluxSamples : 0;
    const avgOut = this.fluxSamples > 0 ? this.fluxOutAccum / this.fluxSamples : 0;
    const tx = avgIn > 1e-8 ? Math.min(100, (avgOut / avgIn) * 100) : 0;

    return {
      step: this.stepCount,
      fluxIn: avgIn,
      fluxOut: avgOut,
      transmissionPct: tx,
      maxAbsEz,
    };
  }
}
