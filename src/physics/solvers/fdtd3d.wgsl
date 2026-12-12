// ============================================================================
// SimuView 3D WebGPU Maxwell FDTD + 12-Cell Roden-Gedney CPML Compute Shaders
// ============================================================================
// Normalized Maxwell units: H_tilde = eta_0 * H, so E and H_tilde share O(1)
// float32 dynamic range across all 6 field components (Ex, Ey, Ez, Hx, Hy, Hz).
//
// Separate GPUBuffer architecture: every field component and material array is
// bound as its own float32 storage buffer, keeping every shader entry point
// strictly within WebGPU's baseline maxStorageBuffersPerShaderStage = 8.
// ============================================================================

struct SimParams {
  nx: u32,
  ny: u32,
  nz: u32,
  pml: u32,
  sx: f32,        // c0 * dt / dx
  sy: f32,        // c0 * dt / dy
  sz: f32,        // c0 * dt / dz
  omegaDt: f32,   // 2 * pi * c0 * dt / lambda0
  step: u32,
  srcX: u32,
  inMonX: u32,
  refMonX: u32,
  outMonX: u32,
  topMonY: u32,
  sliceAxis: u32, // 0 = XY (fixed z), 1 = XZ (fixed y), 2 = YZ (fixed x)
  sliceIndex: u32,
  sliceMode: u32, // 0 = Ez, 1 = |E|^2
  sourcePol: u32, // 0 = Ez (TE/TMz), 1 = Ey
  rampSteps: f32,
  sourceAmp: f32,
  sourceMode: u32,      // 0 = single-wavelength CW, 1 = broadband C-band Gaussian pulse
  pulseT0: f32,         // pulse peak delay (time steps)
  pulseTau: f32,        // pulse Gaussian width sigma (time steps)
  metalVoxelCount: u32, // sparse count of dispersive TiN/Au ADE voxels
  bcBitfield: u32,      // 6-face BC codes (3 bits/face: xMin..zMax; 0=PML,1=PEC,2=PMC,3=Periodic,4=Sym,5=AntiSym)
  padBc0: u32,
  padBc1: u32,
  padBc2: u32,
}

// Multi-frequency table for single-run broadband C-band DFT sweeps (up to 32 frequencies)
struct BroadbandFreqTable {
  freqCount: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
  omegaDt: array<vec4<f32>, 8>,
}

// Unconditionally stable semi-implicit Drude-Lorentz ADE parameters (TiN & Au)
struct AdeMatCoeffs {
  kD: f32,
  betaD: f32,
  aL: f32,
  cL: f32,
  betaL: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
}

struct AdeMaterialTable {
  mats: array<AdeMatCoeffs, 2>, // [0] = TiN (matId 1), [1] = Au (matId 2)
}

struct MetalVoxelMeta {
  voxelIdx: u32,
  matId: u32,        // 1 = TiN, 2 = Au
  fillFraction: f32, // subpixel metal fill fraction in (0, 1]
  pad: u32,
}

// 1D CPML grading profiles packed into vec4 arrays (supports up to 512 cells per axis)
// Stored in a uniform buffer (< 16 KB) so updateH/updateE use zero extra storage buffer slots.
struct CpmlAxisProfiles {
  invKappaEx: array<vec4<f32>, 128>,
  invKappaHx: array<vec4<f32>, 128>,
  invKappaEy: array<vec4<f32>, 128>,
  invKappaHy: array<vec4<f32>, 128>,
  invKappaEz: array<vec4<f32>, 128>,
  invKappaHz: array<vec4<f32>, 128>,
}

// 1D CPML exponential convolution coefficients for the 12-cell lower & upper PML slabs
// Index 0..pml-1 = lower face (0..pml-1), index pml..2*pml-1 = upper face (N-pml..N-1)
struct CpmlSlabCoeffs {
  bE: array<vec4<f32>, 16>, // up to 64 slab indices (pml <= 32)
  cE: array<vec4<f32>, 16>,
  bH: array<vec4<f32>, 16>,
  cH: array<vec4<f32>, 16>,
}

fn readVec4Elem(arr: ptr<function, vec4<f32>>, lane: u32) -> f32 {
  let v = *arr;
  if (lane == 0u) { return v.x; }
  if (lane == 1u) { return v.y; }
  if (lane == 2u) { return v.z; }
  return v.w;
}

fn idx3(x: u32, y: u32, z: u32, nx: u32, ny: u32) -> u32 {
  return (z * ny + y) * nx + x;
}

// ============================================================================
// PASS 1: 3D Yee Leapfrog Magnetic Field Update (Hx, Hy, Hz)
// Storage buffers: Ex, Ey, Ez, Hx, Hy, Hz, Da, Db (8 total)
// ============================================================================
@group(0) @binding(0) var<uniform> simH: SimParams;
@group(0) @binding(1) var<uniform> kappaH: CpmlAxisProfiles;
@group(0) @binding(2) var<storage, read> Ex_h: array<f32>;
@group(0) @binding(3) var<storage, read> Ey_h: array<f32>;
@group(0) @binding(4) var<storage, read> Ez_h: array<f32>;
@group(0) @binding(5) var<storage, read_write> Hx_h: array<f32>;
@group(0) @binding(6) var<storage, read_write> Hy_h: array<f32>;
@group(0) @binding(7) var<storage, read_write> Hz_h: array<f32>;
@group(1) @binding(0) var<storage, read> Da_h: array<f32>;
@group(1) @binding(1) var<storage, read> Db_h: array<f32>;

@compute @workgroup_size(8, 8, 4)
fn updateH(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = gid.x;
  let y = gid.y;
  let z = gid.z;
  let nx = simH.nx;
  let ny = simH.ny;
  let nz = simH.nz;

  if (x >= nx - 1u || y >= ny - 1u || z >= nz - 1u) {
    return;
  }

  let i = idx3(x, y, z, nx, ny);
  let iXp = i + 1u;
  let iYp = i + nx;
  let iZp = i + nx * ny;

  let da = Da_h[i];
  let db = Db_h[i];

  var vKx = kappaH.invKappaHx[x >> 2u];
  var vKy = kappaH.invKappaHy[y >> 2u];
  var vKz = kappaH.invKappaHz[z >> 2u];
  let ikx = readVec4Elem(&vKx, x & 3u);
  let iky = readVec4Elem(&vKy, y & 3u);
  let ikz = readVec4Elem(&vKz, z & 3u);

  let dEzDy = (Ez_h[iYp] - Ez_h[i]) * simH.sy * iky;
  let dEyDz = (Ey_h[iZp] - Ey_h[i]) * simH.sz * ikz;
  Hx_h[i] = da * Hx_h[i] - db * (dEzDy - dEyDz);

  let dExDz = (Ex_h[iZp] - Ex_h[i]) * simH.sz * ikz;
  let dEzDx = (Ez_h[iXp] - Ez_h[i]) * simH.sx * ikx;
  Hy_h[i] = da * Hy_h[i] - db * (dExDz - dEzDx);

  let dEyDx = (Ey_h[iXp] - Ey_h[i]) * simH.sx * ikx;
  let dExDy = (Ex_h[iYp] - Ex_h[i]) * simH.sy * iky;
  Hz_h[i] = da * Hz_h[i] - db * (dEyDx - dExDy);
}

// ============================================================================
// PASS 1B: 12-Cell Roden-Gedney CPML Convolution Updates for H (±X, ±Y, ±Z)
// Each face pass uses 7 storage buffers (<= 8 limit).
// ============================================================================
@group(0) @binding(0) var<uniform> simCpmlH: SimParams;
@group(0) @binding(1) var<uniform> slabH: CpmlSlabCoeffs;
@group(0) @binding(2) var<storage, read> eA_cpmlH: array<f32>;
@group(0) @binding(3) var<storage, read> eB_cpmlH: array<f32>;
@group(0) @binding(4) var<storage, read_write> hA_cpmlH: array<f32>;
@group(0) @binding(5) var<storage, read_write> hB_cpmlH: array<f32>;
@group(0) @binding(6) var<storage, read> db_cpmlH: array<f32>;
@group(0) @binding(7) var<storage, read_write> psiA_cpmlH: array<f32>;
@group(0) @binding(8) var<storage, read_write> psiB_cpmlH: array<f32>;

// X-faces: eA=Ez, eB=Ey, hA=Hy (+dEz/dx), hB=Hz (-dEy/dx)
@compute @workgroup_size(8, 8, 4)
fn cpmlHX(@builtin(global_invocation_id) gid: vec3<u32>) {
  let sxIdx = gid.x; // 0 .. 2*pml - 1
  let y = gid.y;
  let z = gid.z;
  let nx = simCpmlH.nx;
  let ny = simCpmlH.ny;
  let nz = simCpmlH.nz;
  let pml = simCpmlH.pml;

  if (sxIdx >= 2u * pml || y >= ny - 1u || z >= nz - 1u) {
    return;
  }

  let x = select(nx - pml + (sxIdx - pml), sxIdx, sxIdx < pml);
  if (x >= nx - 1u) {
    return;
  }

  var vb = slabH.bH[sxIdx >> 2u];
  var vc = slabH.cH[sxIdx >> 2u];
  let b = readVec4Elem(&vb, sxIdx & 3u);
  let c = readVec4Elem(&vc, sxIdx & 3u);

  let i = idx3(x, y, z, nx, ny);
  let pIdx = (z * ny + y) * (2u * pml) + sxIdx;
  let db = db_cpmlH[i] * simCpmlH.sx;

  let psiEz = b * psiA_cpmlH[pIdx] + c * (eA_cpmlH[i + 1u] - eA_cpmlH[i]);
  psiA_cpmlH[pIdx] = psiEz;
  hA_cpmlH[i] = hA_cpmlH[i] + db * psiEz;

  let psiEy = b * psiB_cpmlH[pIdx] + c * (eB_cpmlH[i + 1u] - eB_cpmlH[i]);
  psiB_cpmlH[pIdx] = psiEy;
  hB_cpmlH[i] = hB_cpmlH[i] - db * psiEy;
}

// Y-faces: eA=Ez, eB=Ex, hA=Hx (-dEz/dy), hB=Hz (+dEx/dy)
@compute @workgroup_size(8, 8, 4)
fn cpmlHY(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = gid.x;
  let syIdx = gid.y; // 0 .. 2*pml - 1
  let z = gid.z;
  let nx = simCpmlH.nx;
  let ny = simCpmlH.ny;
  let nz = simCpmlH.nz;
  let pml = simCpmlH.pml;

  if (x >= nx - 1u || syIdx >= 2u * pml || z >= nz - 1u) {
    return;
  }

  let y = select(ny - pml + (syIdx - pml), syIdx, syIdx < pml);
  if (y >= ny - 1u) {
    return;
  }

  var vb = slabH.bH[syIdx >> 2u];
  var vc = slabH.cH[syIdx >> 2u];
  let b = readVec4Elem(&vb, syIdx & 3u);
  let c = readVec4Elem(&vc, syIdx & 3u);

  let i = idx3(x, y, z, nx, ny);
  let pIdx = (z * (2u * pml) + syIdx) * nx + x;
  let db = db_cpmlH[i] * simCpmlH.sy;

  let psiEz = b * psiA_cpmlH[pIdx] + c * (eA_cpmlH[i + nx] - eA_cpmlH[i]);
  psiA_cpmlH[pIdx] = psiEz;
  hA_cpmlH[i] = hA_cpmlH[i] - db * psiEz;

  let psiEx = b * psiB_cpmlH[pIdx] + c * (eB_cpmlH[i + nx] - eB_cpmlH[i]);
  psiB_cpmlH[pIdx] = psiEx;
  hB_cpmlH[i] = hB_cpmlH[i] + db * psiEx;
}

// Z-faces: eA=Ey, eB=Ex, hA=Hx (+dEy/dz), hB=Hy (-dEx/dz)
@compute @workgroup_size(8, 8, 4)
fn cpmlHZ(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = gid.x;
  let y = gid.y;
  let szIdx = gid.z; // 0 .. 2*pml - 1
  let nx = simCpmlH.nx;
  let ny = simCpmlH.ny;
  let nz = simCpmlH.nz;
  let pml = simCpmlH.pml;

  if (x >= nx - 1u || y >= ny - 1u || szIdx >= 2u * pml) {
    return;
  }

  let z = select(nz - pml + (szIdx - pml), szIdx, szIdx < pml);
  if (z >= nz - 1u) {
    return;
  }

  var vb = slabH.bH[szIdx >> 2u];
  var vc = slabH.cH[szIdx >> 2u];
  let b = readVec4Elem(&vb, szIdx & 3u);
  let c = readVec4Elem(&vc, szIdx & 3u);

  let i = idx3(x, y, z, nx, ny);
  let strideZ = nx * ny;
  let pIdx = (szIdx * ny + y) * nx + x;
  let db = db_cpmlH[i] * simCpmlH.sz;

  let psiEy = b * psiA_cpmlH[pIdx] + c * (eA_cpmlH[i + strideZ] - eA_cpmlH[i]);
  psiA_cpmlH[pIdx] = psiEy;
  hA_cpmlH[i] = hA_cpmlH[i] + db * psiEy;

  let psiEx = b * psiB_cpmlH[pIdx] + c * (eB_cpmlH[i + strideZ] - eB_cpmlH[i]);
  psiB_cpmlH[pIdx] = psiEx;
  hB_cpmlH[i] = hB_cpmlH[i] - db * psiEx;
}

// ============================================================================
// PASS 2: 3D Yee Leapfrog Electric Field Update (Ex, Ey, Ez) with Diagonal Anisotropy
// Storage buffers: Ex, Ey, Ez, Hx, Hy, Hz, MatE (7 total <= 8 baseline limit)
// MatE[i] = vec4(1/eps_xx, 1/eps_yy, 1/eps_zz, ca)
// ============================================================================
@group(0) @binding(0) var<uniform> simE: SimParams;
@group(0) @binding(1) var<uniform> kappaE: CpmlAxisProfiles;
@group(0) @binding(2) var<storage, read_write> Ex_e: array<f32>;
@group(0) @binding(3) var<storage, read_write> Ey_e: array<f32>;
@group(0) @binding(4) var<storage, read_write> Ez_e: array<f32>;
@group(0) @binding(5) var<storage, read> Hx_e: array<f32>;
@group(0) @binding(6) var<storage, read> Hy_e: array<f32>;
@group(0) @binding(7) var<storage, read> Hz_e: array<f32>;
@group(1) @binding(0) var<storage, read> MatE: array<vec4<f32>>;

@compute @workgroup_size(8, 8, 4)
fn updateE(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = gid.x;
  let y = gid.y;
  let z = gid.z;
  let nx = simE.nx;
  let ny = simE.ny;
  let nz = simE.nz;

  if (x == 0u || y == 0u || z == 0u || x >= nx - 1u || y >= ny - 1u || z >= nz - 1u) {
    return;
  }

  let i = idx3(x, y, z, nx, ny);
  let iXm = i - 1u;
  let iYm = i - nx;
  let iZm = i - nx * ny;

  let m = MatE[i];
  let ca = m.w;

  var vKx = kappaE.invKappaEx[x >> 2u];
  var vKy = kappaE.invKappaEy[y >> 2u];
  var vKz = kappaE.invKappaEz[z >> 2u];
  let ikx = readVec4Elem(&vKx, x & 3u);
  let iky = readVec4Elem(&vKy, y & 3u);
  let ikz = readVec4Elem(&vKz, z & 3u);

  let dHzDy = (Hz_e[i] - Hz_e[iYm]) * simE.sy * iky;
  let dHyDz = (Hy_e[i] - Hy_e[iZm]) * simE.sz * ikz;
  Ex_e[i] = ca * Ex_e[i] + m.x * (dHzDy - dHyDz);

  let dHxDz = (Hx_e[i] - Hx_e[iZm]) * simE.sz * ikz;
  let dHzDx = (Hz_e[i] - Hz_e[iXm]) * simE.sx * ikx;
  Ey_e[i] = ca * Ey_e[i] + m.y * (dHxDz - dHzDx);

  let dHyDx = (Hy_e[i] - Hy_e[iXm]) * simE.sx * ikx;
  let dHxDy = (Hx_e[i] - Hx_e[iYm]) * simE.sy * iky;
  Ez_e[i] = ca * Ez_e[i] + m.z * (dHyDx - dHxDy);
}

// ============================================================================
// PASS 2B: 12-Cell Roden-Gedney CPML Convolution Updates for E (±X, ±Y, ±Z)
// ============================================================================
@group(0) @binding(0) var<uniform> simCpmlE: SimParams;
@group(0) @binding(1) var<uniform> slabE: CpmlSlabCoeffs;
@group(0) @binding(2) var<storage, read> hA_cpmlE: array<f32>;
@group(0) @binding(3) var<storage, read> hB_cpmlE: array<f32>;
@group(0) @binding(4) var<storage, read_write> eA_cpmlE: array<f32>;
@group(0) @binding(5) var<storage, read_write> eB_cpmlE: array<f32>;
@group(0) @binding(6) var<storage, read> cb_cpmlE: array<f32>;
@group(0) @binding(7) var<storage, read_write> psiA_cpmlE: array<f32>;
@group(0) @binding(8) var<storage, read_write> psiB_cpmlE: array<f32>;

// X-faces: hA=Hy, hB=Hz, eA=Ez (+dHy/dx), eB=Ey (-dHz/dx)
@compute @workgroup_size(8, 8, 4)
fn cpmlEX(@builtin(global_invocation_id) gid: vec3<u32>) {
  let sxIdx = gid.x;
  let y = gid.y;
  let z = gid.z;
  let nx = simCpmlE.nx;
  let ny = simCpmlE.ny;
  let nz = simCpmlE.nz;
  let pml = simCpmlE.pml;

  if (sxIdx >= 2u * pml || y == 0u || y >= ny - 1u || z == 0u || z >= nz - 1u) {
    return;
  }

  let x = select(nx - pml + (sxIdx - pml), sxIdx, sxIdx < pml);
  if (x == 0u || x >= nx - 1u) {
    return;
  }

  var vb = slabE.bE[sxIdx >> 2u];
  var vc = slabE.cE[sxIdx >> 2u];
  let b = readVec4Elem(&vb, sxIdx & 3u);
  let c = readVec4Elem(&vc, sxIdx & 3u);

  let i = idx3(x, y, z, nx, ny);
  let pIdx = (z * ny + y) * (2u * pml) + sxIdx;
  let cb = cb_cpmlE[i] * simCpmlE.sx;

  let psiHy = b * psiA_cpmlE[pIdx] + c * (hA_cpmlE[i] - hA_cpmlE[i - 1u]);
  psiA_cpmlE[pIdx] = psiHy;
  eA_cpmlE[i] = eA_cpmlE[i] + cb * psiHy;

  let psiHz = b * psiB_cpmlE[pIdx] + c * (hB_cpmlE[i] - hB_cpmlE[i - 1u]);
  psiB_cpmlE[pIdx] = psiHz;
  eB_cpmlE[i] = eB_cpmlE[i] - cb * psiHz;
}

// Y-faces: hA=Hz, hB=Hx, eA=Ex (+dHz/dy), eB=Ez (-dHx/dy)
@compute @workgroup_size(8, 8, 4)
fn cpmlEY(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = gid.x;
  let syIdx = gid.y;
  let z = gid.z;
  let nx = simCpmlE.nx;
  let ny = simCpmlE.ny;
  let nz = simCpmlE.nz;
  let pml = simCpmlE.pml;

  if (x == 0u || x >= nx - 1u || syIdx >= 2u * pml || z == 0u || z >= nz - 1u) {
    return;
  }

  let y = select(ny - pml + (syIdx - pml), syIdx, syIdx < pml);
  if (y == 0u || y >= ny - 1u) {
    return;
  }

  var vb = slabE.bE[syIdx >> 2u];
  var vc = slabE.cE[syIdx >> 2u];
  let b = readVec4Elem(&vb, syIdx & 3u);
  let c = readVec4Elem(&vc, syIdx & 3u);

  let i = idx3(x, y, z, nx, ny);
  let pIdx = (z * (2u * pml) + syIdx) * nx + x;
  let cb = cb_cpmlE[i] * simCpmlE.sy;

  let psiHz = b * psiA_cpmlE[pIdx] + c * (hA_cpmlE[i] - hA_cpmlE[i - nx]);
  psiA_cpmlE[pIdx] = psiHz;
  eA_cpmlE[i] = eA_cpmlE[i] + cb * psiHz;

  let psiHx = b * psiB_cpmlE[pIdx] + c * (hB_cpmlE[i] - hB_cpmlE[i - nx]);
  psiB_cpmlE[pIdx] = psiHx;
  eB_cpmlE[i] = eB_cpmlE[i] - cb * psiHx;
}

// Z-faces: hA=Hx, hB=Hy, eA=Ey (+dHx/dz), eB=Ex (-dHy/dz)
@compute @workgroup_size(8, 8, 4)
fn cpmlEZ(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = gid.x;
  let y = gid.y;
  let szIdx = gid.z;
  let nx = simCpmlE.nx;
  let ny = simCpmlE.ny;
  let nz = simCpmlE.nz;
  let pml = simCpmlE.pml;

  if (x == 0u || x >= nx - 1u || y == 0u || y >= ny - 1u || szIdx >= 2u * pml) {
    return;
  }

  let z = select(nz - pml + (szIdx - pml), szIdx, szIdx < pml);
  if (z == 0u || z >= nz - 1u) {
    return;
  }

  var vb = slabE.bE[szIdx >> 2u];
  var vc = slabE.cE[szIdx >> 2u];
  let b = readVec4Elem(&vb, szIdx & 3u);
  let c = readVec4Elem(&vc, szIdx & 3u);

  let i = idx3(x, y, z, nx, ny);
  let strideZ = nx * ny;
  let pIdx = (szIdx * ny + y) * nx + x;
  let cb = cb_cpmlE[i] * simCpmlE.sz;

  let psiHx = b * psiA_cpmlE[pIdx] + c * (hA_cpmlE[i] - hA_cpmlE[i - strideZ]);
  psiA_cpmlE[pIdx] = psiHx;
  eA_cpmlE[i] = eA_cpmlE[i] + cb * psiHx;

  let psiHy = b * psiB_cpmlE[pIdx] + c * (hB_cpmlE[i] - hB_cpmlE[i - strideZ]);
  psiB_cpmlE[pIdx] = psiHy;
  eB_cpmlE[i] = eB_cpmlE[i] - cb * psiHy;
}

// ============================================================================
// PASS 3: Soft 2D FDE Modal Eigenmode Source Injection (x = srcX)
// ============================================================================
@group(0) @binding(0) var<uniform> simSrc: SimParams;
@group(0) @binding(1) var<storage, read> modeProfile2D: array<f32>;
@group(0) @binding(2) var<storage, read_write> Ez_src: array<f32>;
@group(0) @binding(3) var<storage, read_write> Ey_src: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn injectSource(@builtin(global_invocation_id) gid: vec3<u32>) {
  let y = gid.x;
  let z = gid.y;
  let nx = simSrc.nx;
  let ny = simSrc.ny;
  let nz = simSrc.nz;
  let pml = simSrc.pml;

  if (y < pml || y >= ny - pml || z < pml || z >= nz - pml) {
    return;
  }

  let t = f32(simSrc.step);
  var drive: f32 = 0.0;
  if (simSrc.sourceMode == 1u) {
    // Broadband Gaussian-modulated C-band wavepacket: exp(-0.5*((t-t0)/tau)^2) * sin(omega0*(t-t0))
    let dt = t - simSrc.pulseT0;
    let u = dt / max(1.0, simSrc.pulseTau);
    let u2 = u * u;
    if (u2 < 36.0) {
      drive = simSrc.sourceAmp * exp(-0.5 * u2) * sin(simSrc.omegaDt * dt);
    }
  } else {
    let u = clamp(t / max(1.0, simSrc.rampSteps), 0.0, 1.0);
    // Raised-cosine smooth turn-on ramp suppresses spurious DC / broadband ringing
    let ramp = 0.5 * (1.0 - cos(3.14159265 * u));
    drive = simSrc.sourceAmp * ramp * sin(simSrc.omegaDt * t);
  }
  let prof = modeProfile2D[z * ny + y];

  let idx = idx3(simSrc.srcX, y, z, nx, ny);
  if (simSrc.sourcePol == 0u) {
    Ez_src[idx] = Ez_src[idx] + drive * prof;
  } else {
    Ey_src[idx] = Ey_src[idx] + drive * prof;
  }
}

// ============================================================================
// PASS 4: Multi-Frequency On-GPU Complex DFT Monitor Plane Accumulators
// Each frequency bin f in 0..freqCount-1 occupies a contiguous 2D plane slice:
//   planeStride = ny * nz * 8u (for X-planes) or nx * nz * 8u (for top Y-plane)
// Each 2D cell stores 8 floats:
//   [EyRe, EyIm, EzRe, EzIm, HyRe, HyIm, HzRe, HzIm] for X-planes
//   [ExRe, ExIm, EzRe, EzIm, HxRe, HxIm, HzRe, HzIm] for Y-plane (grating top)
// ============================================================================
@group(0) @binding(0) var<uniform> simDft: SimParams;
@group(0) @binding(1) var<storage, read> e1_dft: array<f32>;
@group(0) @binding(2) var<storage, read> e2_dft: array<f32>;
@group(0) @binding(3) var<storage, read> h1_dft: array<f32>;
@group(0) @binding(4) var<storage, read> h2_dft: array<f32>;
@group(0) @binding(5) var<storage, read_write> dftPlaneIn: array<f32>;
@group(0) @binding(6) var<storage, read_write> dftPlaneRef: array<f32>;
@group(0) @binding(7) var<storage, read_write> dftPlaneOut: array<f32>;
@group(1) @binding(0) var<uniform> freqTableX: BroadbandFreqTable;

@compute @workgroup_size(8, 8, 1)
fn accumulateDftX(@builtin(global_invocation_id) gid: vec3<u32>) {
  let y = gid.x;
  let z = gid.y;
  let nx = simDft.nx;
  let ny = simDft.ny;
  let nz = simDft.nz;

  if (y >= ny || z >= nz) {
    return;
  }

  let planeStride = ny * nz * 8u;
  let cellOffset = (z * ny + y) * 8u;
  let tStep = f32(simDft.step);

  let iIn = idx3(simDft.inMonX, y, z, nx, ny);
  let iRef = idx3(simDft.refMonX, y, z, nx, ny);
  let iOut = idx3(simDft.outMonX, y, z, nx, ny);

  let e1In = e1_dft[iIn];
  let e2In = e2_dft[iIn];
  let h1In = h1_dft[iIn];
  let h2In = h2_dft[iIn];

  let e1Ref = e1_dft[iRef];
  let e2Ref = e2_dft[iRef];
  let h1Ref = h1_dft[iRef];
  let h2Ref = h2_dft[iRef];

  let e1Out = e1_dft[iOut];
  let e2Out = e2_dft[iOut];
  let h1Out = h1_dft[iOut];
  let h2Out = h2_dft[iOut];

  let fCount = max(1u, min(32u, freqTableX.freqCount));
  for (var f: u32 = 0u; f < fCount; f = f + 1u) {
    var vW = freqTableX.omegaDt[f >> 2u];
    let wDt = readVec4Elem(&vW, f & 3u);
    let phase = wDt * tStep;
    let cosW = cos(phase);
    let sinW = -sin(phase);
    let base = f * planeStride + cellOffset;

    dftPlaneIn[base + 0u] += e1In * cosW;
    dftPlaneIn[base + 1u] += e1In * sinW;
    dftPlaneIn[base + 2u] += e2In * cosW;
    dftPlaneIn[base + 3u] += e2In * sinW;
    dftPlaneIn[base + 4u] += h1In * cosW;
    dftPlaneIn[base + 5u] += h1In * sinW;
    dftPlaneIn[base + 6u] += h2In * cosW;
    dftPlaneIn[base + 7u] += h2In * sinW;

    dftPlaneRef[base + 0u] += e1Ref * cosW;
    dftPlaneRef[base + 1u] += e1Ref * sinW;
    dftPlaneRef[base + 2u] += e2Ref * cosW;
    dftPlaneRef[base + 3u] += e2Ref * sinW;
    dftPlaneRef[base + 4u] += h1Ref * cosW;
    dftPlaneRef[base + 5u] += h1Ref * sinW;
    dftPlaneRef[base + 6u] += h2Ref * cosW;
    dftPlaneRef[base + 7u] += h2Ref * sinW;

    dftPlaneOut[base + 0u] += e1Out * cosW;
    dftPlaneOut[base + 1u] += e1Out * sinW;
    dftPlaneOut[base + 2u] += e2Out * cosW;
    dftPlaneOut[base + 3u] += e2Out * sinW;
    dftPlaneOut[base + 4u] += h1Out * cosW;
    dftPlaneOut[base + 5u] += h1Out * sinW;
    dftPlaneOut[base + 6u] += h2Out * cosW;
    dftPlaneOut[base + 7u] += h2Out * sinW;
  }
}

@group(0) @binding(0) var<uniform> simDftY: SimParams;
@group(0) @binding(1) var<storage, read> Ex_dfty: array<f32>;
@group(0) @binding(2) var<storage, read> Ez_dfty: array<f32>;
@group(0) @binding(3) var<storage, read> Hx_dfty: array<f32>;
@group(0) @binding(4) var<storage, read> Hz_dfty: array<f32>;
@group(0) @binding(5) var<storage, read_write> dftPlaneTop: array<f32>;
@group(1) @binding(0) var<uniform> freqTableY: BroadbandFreqTable;

@compute @workgroup_size(8, 8, 1)
fn accumulateDftTopY(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = gid.x;
  let z = gid.y;
  let nx = simDftY.nx;
  let ny = simDftY.ny;
  let nz = simDftY.nz;

  if (x >= nx || z >= nz) {
    return;
  }

  let planeStride = nx * nz * 8u;
  let cellOffset = (z * nx + x) * 8u;
  let tStep = f32(simDftY.step);
  let iTop = idx3(x, simDftY.topMonY, z, nx, ny);

  let exTop = Ex_dfty[iTop];
  let ezTop = Ez_dfty[iTop];
  let hxTop = Hx_dfty[iTop];
  let hzTop = Hz_dfty[iTop];

  let fCount = max(1u, min(32u, freqTableY.freqCount));
  for (var f: u32 = 0u; f < fCount; f = f + 1u) {
    var vW = freqTableY.omegaDt[f >> 2u];
    let wDt = readVec4Elem(&vW, f & 3u);
    let phase = wDt * tStep;
    let cosW = cos(phase);
    let sinW = -sin(phase);
    let base = f * planeStride + cellOffset;

    dftPlaneTop[base + 0u] += exTop * cosW;
    dftPlaneTop[base + 1u] += exTop * sinW;
    dftPlaneTop[base + 2u] += ezTop * cosW;
    dftPlaneTop[base + 3u] += ezTop * sinW;
    dftPlaneTop[base + 4u] += hxTop * cosW;
    dftPlaneTop[base + 5u] += hxTop * sinW;
    dftPlaneTop[base + 6u] += hzTop * cosW;
    dftPlaneTop[base + 7u] += hzTop * sinW;
  }
}

// ============================================================================
// PASS 5: Live 2D Cross-Section Slice Extractor (XY, XZ, YZ)
// Copies ONLY a single 2D slice back to CPU — never full 3D volumes!
// ============================================================================
@group(0) @binding(0) var<uniform> simSlice: SimParams;
@group(0) @binding(1) var<storage, read> Ex_sl: array<f32>;
@group(0) @binding(2) var<storage, read> Ey_sl: array<f32>;
@group(0) @binding(3) var<storage, read> Ez_sl: array<f32>;
@group(0) @binding(4) var<storage, read_write> sliceOut: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn extractSlice(@builtin(global_invocation_id) gid: vec3<u32>) {
  let u = gid.x;
  let v = gid.y;
  let nx = simSlice.nx;
  let ny = simSlice.ny;
  let nz = simSlice.nz;

  var x: u32 = 0u;
  var y: u32 = 0u;
  var z: u32 = 0u;
  var outW: u32 = nx;

  if (simSlice.sliceAxis == 0u) {
    // XY plane at fixed z
    if (u >= nx || v >= ny) { return; }
    x = u;
    y = v;
    z = min(simSlice.sliceIndex, nz - 1u);
    outW = nx;
  } else if (simSlice.sliceAxis == 1u) {
    // XZ plane at fixed y
    if (u >= nx || v >= nz) { return; }
    x = u;
    y = min(simSlice.sliceIndex, ny - 1u);
    z = v;
    outW = nx;
  } else {
    // YZ plane at fixed x
    if (u >= ny || v >= nz) { return; }
    x = min(simSlice.sliceIndex, nx - 1u);
    y = u;
    z = v;
    outW = ny;
  }

  let idx = idx3(x, y, z, nx, ny);
  let ex = Ex_sl[idx];
  let ey = Ey_sl[idx];
  let ez = Ez_sl[idx];

  let outVal = select(ex * ex + ey * ey + ez * ez, ez, simSlice.sliceMode == 0u);
  sliceOut[v * outW + u] = outVal;
}

// ============================================================================
// PASS 6: On-GPU Field-Energy Stability Guard (sum |E|^2 sampled every 200 steps)
// Reduces energy into 256 buckets without copying 3D volumes back to CPU.
// ============================================================================
@group(0) @binding(0) var<uniform> simGuard: SimParams;
@group(0) @binding(1) var<storage, read> Ex_g: array<f32>;
@group(0) @binding(2) var<storage, read> Ey_g: array<f32>;
@group(0) @binding(3) var<storage, read> Ez_g: array<f32>;
@group(0) @binding(4) var<storage, read_write> energyBuckets: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn computeEnergyGuard(@builtin(global_invocation_id) gid: vec3<u32>) {
  let tid = gid.x;
  if (tid >= 256u) {
    return;
  }
  let total = simGuard.nx * simGuard.ny * simGuard.nz;
  var acc: f32 = 0.0;
  var i: u32 = tid;
  loop {
    if (i >= total) {
      break;
    }
    let ex = Ex_g[i];
    let ey = Ey_g[i];
    let ez = Ez_g[i];
    acc = acc + (ex * ex + ey * ey + ez * ez);
    i = i + 256u;
  }
  energyBuckets[tid] = acc;
}

// ============================================================================
// PASS 7A: Sparse ADE Drude-Lorentz Pre-Pass (Saves E^n for TiN & Au Voxels)
// Storage buffers: Ex, Ey, Ez, metalMeta, adeEold (5 total <= 8 limit)
// ============================================================================
@group(0) @binding(0) var<uniform> simAdePre: SimParams;
@group(0) @binding(1) var<storage, read> Ex_adep: array<f32>;
@group(0) @binding(2) var<storage, read> Ey_adep: array<f32>;
@group(0) @binding(3) var<storage, read> Ez_adep: array<f32>;
@group(0) @binding(4) var<storage, read> metalMetaPre: array<MetalVoxelMeta>;
@group(0) @binding(5) var<storage, read_write> adeEoldPre: array<vec4<f32>>;

@compute @workgroup_size(128, 1, 1)
fn adeSaveOldE(@builtin(global_invocation_id) gid: vec3<u32>) {
  let m = gid.x;
  if (m >= simAdePre.metalVoxelCount) {
    return;
  }
  let idx = metalMetaPre[m].voxelIdx;
  adeEoldPre[m] = vec4<f32>(Ex_adep[idx], Ey_adep[idx], Ez_adep[idx], 0.0);
}

// ============================================================================
// PASS 7B: Sparse ADE Drude-Lorentz Post-Pass (Finalize E^{n+1} & Advance JD/JL/PL)
// Storage buffers: Ex, Ey, Ez, Cb, metalMeta, adeEold, adeState (7 total <= 8 limit)
// ============================================================================
@group(0) @binding(0) var<uniform> simAdePost: SimParams;
@group(0) @binding(1) var<uniform> adeTable: AdeMaterialTable;
@group(0) @binding(2) var<storage, read_write> Ex_ade: array<f32>;
@group(0) @binding(3) var<storage, read_write> Ey_ade: array<f32>;
@group(0) @binding(4) var<storage, read_write> Ez_ade: array<f32>;
@group(0) @binding(5) var<storage, read> Cb_ade: array<f32>;
@group(0) @binding(6) var<storage, read> metalMetaPost: array<MetalVoxelMeta>;
@group(0) @binding(7) var<storage, read> adeEoldPost: array<vec4<f32>>;
@group(1) @binding(0) var<storage, read_write> adeState: array<vec4<f32>>;

@compute @workgroup_size(128, 1, 1)
fn adeFinalizeAndAdvance(@builtin(global_invocation_id) gid: vec3<u32>) {
  let m = gid.x;
  if (m >= simAdePost.metalVoxelCount) {
    return;
  }

  let meta = metalMetaPost[m];
  let idx = meta.voxelIdx;
  let matIdx = select(1u, 0u, meta.matId == 1u);
  let coeff = adeTable.mats[matIdx];
  let f = meta.fillFraction;
  let cb = Cb_ade[idx];
  let eOld = adeEoldPost[m];

  let sBase = m * 3u;

  // Component X: [JD, JL, PL, _]
  let stX = adeState[sBase + 0u];
  let exNew = Ex_ade[idx] + cb * (-coeff.kD * stX.x - coeff.aL * stX.y + coeff.cL * stX.z);
  Ex_ade[idx] = exNew;
  let jdX = coeff.kD * stX.x + (f * coeff.betaD) * (exNew + eOld.x);
  let jlX = coeff.aL * stX.y - coeff.cL * stX.z + (f * coeff.betaL) * (exNew + eOld.x);
  adeState[sBase + 0u] = vec4<f32>(jdX, jlX, stX.z + jlX, 0.0);

  // Component Y
  let stY = adeState[sBase + 1u];
  let eyNew = Ey_ade[idx] + cb * (-coeff.kD * stY.x - coeff.aL * stY.y + coeff.cL * stY.z);
  Ey_ade[idx] = eyNew;
  let jdY = coeff.kD * stY.x + (f * coeff.betaD) * (eyNew + eOld.y);
  let jlY = coeff.aL * stY.y - coeff.cL * stY.z + (f * coeff.betaL) * (eyNew + eOld.y);
  adeState[sBase + 1u] = vec4<f32>(jdY, jlY, stY.z + jlY, 0.0);

  // Component Z
  let stZ = adeState[sBase + 2u];
  let ezNew = Ez_ade[idx] + cb * (-coeff.kD * stZ.x - coeff.aL * stZ.y + coeff.cL * stZ.z);
  Ez_ade[idx] = ezNew;
  let jdZ = coeff.kD * stZ.x + (f * coeff.betaD) * (ezNew + eOld.z);
  let jlZ = coeff.aL * stZ.y - coeff.cL * stZ.z + (f * coeff.betaL) * (ezNew + eOld.z);
  adeState[sBase + 2u] = vec4<f32>(jdZ, jlZ, stZ.z + jlZ, 0.0);
}

// ============================================================================
// PASS 8: Per-Face Non-PML Boundary Conditions (PEC / PMC / Periodic / Sym / Anti-Sym)
// Storage buffers: Ex, Ey, Ez (3 total <= 8 limit) + SimParams uniform
// ============================================================================
@group(0) @binding(0) var<uniform> simBc: SimParams;
@group(0) @binding(1) var<storage, read_write> Ex_bc: array<f32>;
@group(0) @binding(2) var<storage, read_write> Ey_bc: array<f32>;
@group(0) @binding(3) var<storage, read_write> Ez_bc: array<f32>;

@compute @workgroup_size(8, 8, 4)
fn applyFaceBoundaries(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = gid.x;
  let y = gid.y;
  let z = gid.z;
  let nx = simBc.nx;
  let ny = simBc.ny;
  let nz = simBc.nz;
  if (x >= nx || y >= ny || z >= nz) {
    return;
  }

  let bc = simBc.bcBitfield;
  if (bc == 0u) {
    return;
  }

  let i = idx3(x, y, z, nx, ny);

  // X-min face (x == 0)
  if (x == 0u) {
    let code = (bc >> 0u) & 7u;
    if (code == 1u) {
      Ey_bc[i] = 0.0;
      Ez_bc[i] = 0.0;
    } else if (code == 2u || code == 4u) {
      let src = idx3(1u, y, z, nx, ny);
      Ey_bc[i] = Ey_bc[src];
      Ez_bc[i] = Ez_bc[src];
    } else if (code == 3u) {
      let src = idx3(nx - 2u, y, z, nx, ny);
      Ey_bc[i] = Ey_bc[src];
      Ez_bc[i] = Ez_bc[src];
    } else if (code == 5u) {
      let src = idx3(1u, y, z, nx, ny);
      Ey_bc[i] = -Ey_bc[src];
      Ez_bc[i] = -Ez_bc[src];
    }
  }

  // X-max face (x == nx - 1)
  if (x == nx - 1u) {
    let code = (bc >> 3u) & 7u;
    if (code == 1u) {
      Ey_bc[i] = 0.0;
      Ez_bc[i] = 0.0;
    } else if (code == 2u || code == 4u) {
      let src = idx3(nx - 2u, y, z, nx, ny);
      Ey_bc[i] = Ey_bc[src];
      Ez_bc[i] = Ez_bc[src];
    } else if (code == 3u) {
      let src = idx3(1u, y, z, nx, ny);
      Ey_bc[i] = Ey_bc[src];
      Ez_bc[i] = Ez_bc[src];
    } else if (code == 5u) {
      let src = idx3(nx - 2u, y, z, nx, ny);
      Ey_bc[i] = -Ey_bc[src];
      Ez_bc[i] = -Ez_bc[src];
    }
  }

  // Y-min face (y == 0)
  if (y == 0u) {
    let code = (bc >> 6u) & 7u;
    if (code == 1u) {
      Ex_bc[i] = 0.0;
      Ez_bc[i] = 0.0;
    } else if (code == 2u || code == 4u) {
      let src = idx3(x, 1u, z, nx, ny);
      Ex_bc[i] = Ex_bc[src];
      Ez_bc[i] = Ez_bc[src];
    } else if (code == 3u) {
      let src = idx3(x, ny - 2u, z, nx, ny);
      Ex_bc[i] = Ex_bc[src];
      Ez_bc[i] = Ez_bc[src];
    } else if (code == 5u) {
      let src = idx3(x, 1u, z, nx, ny);
      Ex_bc[i] = -Ex_bc[src];
      Ez_bc[i] = -Ez_bc[src];
    }
  }

  // Y-max face (y == ny - 1)
  if (y == ny - 1u) {
    let code = (bc >> 9u) & 7u;
    if (code == 1u) {
      Ex_bc[i] = 0.0;
      Ez_bc[i] = 0.0;
    } else if (code == 2u || code == 4u) {
      let src = idx3(x, ny - 2u, z, nx, ny);
      Ex_bc[i] = Ex_bc[src];
      Ez_bc[i] = Ez_bc[src];
    } else if (code == 3u) {
      let src = idx3(x, 1u, z, nx, ny);
      Ex_bc[i] = Ex_bc[src];
      Ez_bc[i] = Ez_bc[src];
    } else if (code == 5u) {
      let src = idx3(x, ny - 2u, z, nx, ny);
      Ex_bc[i] = -Ex_bc[src];
      Ez_bc[i] = -Ez_bc[src];
    }
  }

  // Z-min face (z == 0)
  if (z == 0u) {
    let code = (bc >> 12u) & 7u;
    if (code == 1u) {
      Ex_bc[i] = 0.0;
      Ey_bc[i] = 0.0;
    } else if (code == 2u || code == 4u) {
      let src = idx3(x, y, 1u, nx, ny);
      Ex_bc[i] = Ex_bc[src];
      Ey_bc[i] = Ey_bc[src];
    } else if (code == 3u) {
      let src = idx3(x, y, nz - 2u, nx, ny);
      Ex_bc[i] = Ex_bc[src];
      Ey_bc[i] = Ey_bc[src];
    } else if (code == 5u) {
      let src = idx3(x, y, 1u, nx, ny);
      Ex_bc[i] = -Ex_bc[src];
      Ey_bc[i] = -Ey_bc[src];
    }
  }

  // Z-max face (z == nz - 1)
  if (z == nz - 1u) {
    let code = (bc >> 15u) & 7u;
    if (code == 1u) {
      Ex_bc[i] = 0.0;
      Ey_bc[i] = 0.0;
    } else if (code == 2u || code == 4u) {
      let src = idx3(x, y, nz - 2u, nx, ny);
      Ex_bc[i] = Ex_bc[src];
      Ey_bc[i] = Ey_bc[src];
    } else if (code == 3u) {
      let src = idx3(x, y, 1u, nx, ny);
      Ex_bc[i] = Ex_bc[src];
      Ey_bc[i] = Ey_bc[src];
    } else if (code == 5u) {
      let src = idx3(x, y, nz - 2u, nx, ny);
      Ex_bc[i] = -Ex_bc[src];
      Ey_bc[i] = -Ey_bc[src];
    }
  }
}
