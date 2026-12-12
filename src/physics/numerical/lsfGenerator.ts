import type { CircuitNode } from '../../circuit/circuitSchema';
import type { PhysicsPrimitiveType } from '../primitives';

function paramNum(
  node: CircuitNode | undefined,
  keys: string[],
  fallback: number,
): number {
  const bag = { ...(node?.physics ?? {}), ...(node?.params ?? {}) };
  for (const k of keys) {
    const v = bag[k];
    if (typeof v === 'number' && Number.isFinite(v)) return v;
  }
  return fallback;
}

export function generateLsfScript(
  primitiveType: PhysicsPrimitiveType,
  node?: CircuitNode
): { filename: string; content: string } {
  const label = (node?.label ?? node?.partNumber ?? primitiveType).replace(/[^a-zA-Z0-9_-]/g, '_');
  const targetComment = node ? `# simuview_target_id=node:${node.id}` : `# simuview_target_id=primitive:${primitiveType}`;

  if (node?.partNumber === 'GEN-FIBER') {
    const coreDiamUm = paramNum(node, ['coreDiameterUm'], 8.2);
    const cladDiamUm = paramNum(node, ['claddingDiameterUm'], 125.0);
    const nCore = paramNum(node, ['nCore'], 1.45);
    const nClad = paramNum(node, ['nClad'], 1.444);
    const spanUm = Math.max(20, coreDiamUm * 3.5);
    const content = `# SimuView v2.0 Generated Lumerical MODE FDE Script: Custom Optical Fiber
${targetComment}
# Strictly follows Lumerical .lsf rules (SI units, singleton "FDE", semicolons)
if (layoutmode() == 0) { switchtolayout; }
deleteall;

wl_m = 1550e-9;
r_core = ${(coreDiamUm * 0.5).toFixed(3)}e-6;
r_clad = ${(cladDiamUm * 0.5).toFixed(3)}e-6;

addcircle;
set("name", "Fiber_Cladding");
set("x", 0);
set("y", 0);
set("radius", r_clad);
set("z span", 10e-6);
set("index", ${nClad.toFixed(4)});

addcircle;
set("name", "Fiber_Core");
set("x", 0);
set("y", 0);
set("radius", r_core);
set("z span", 10e-6);
set("index", ${nCore.toFixed(4)});

addfde;
setnamed("FDE", "solver type", "2D Z normal");
setnamed("FDE", "x span", ${spanUm.toFixed(2)}e-6);
setnamed("FDE", "y span", ${spanUm.toFixed(2)}e-6);
setnamed("FDE", "wavelength", wl_m);
setnamed("FDE", "min mesh step", 20e-9);

errMsg = "";
try {
    n_modes = findmodes;
    ?"Found fiber modes: " + num2str(n_modes);
} catch(errMsg);
if (length(errMsg) > 0) {
    ?"FDE error: " + errMsg;
}
`;
    return { filename: `${label}_fiber_fde.lsf`, content };
  }

  if (primitiveType === 'opa-array') {
    const pitchUm = paramNum(node, ['emitterPitchUm', 'pitchUm'], 2.0);
    const countZ = Math.round(paramNum(node, ['emitterCount', 'emitterCountZ'], 16));
    const coreWUm = paramNum(node, ['coreWidthUm', 'emitterWidthUm'], 1.2);
    const coreHUm = paramNum(node, ['coreThicknessUm', 'heightUm'], 0.3);
    const nCore = paramNum(node, ['nCore'], 1.996);
    const content = `# SimuView v2.0 Generated Lumerical FDTD Script: OPA Emitter Array
${targetComment}
# Strictly follows Lumerical .lsf rules (SI units, singleton "FDTD", semicolons)
if (layoutmode() == 0) { switchtolayout; }
deleteall;

wl_m = 1550e-9;
pitch_m = ${pitchUm}e-6;
n_emit = ${countZ};
core_w = ${coreWUm}e-6;
core_h = ${coreHUm}e-6;

addfdtd;
setnamed("FDTD", "dimension", "2D");
setnamed("FDTD", "x span", 12e-6);
setnamed("FDTD", "y span", (n_emit + 4) * pitch_m);
setnamed("FDTD", "mesh accuracy", 2);
setnamed("FDTD", "min mesh step", 10e-9);

for (i = 1:n_emit) {
    y_pos = (i - (n_emit + 1) / 2) * pitch_m;
    addrect;
    set("name", "Emitter_" + num2str(i));
    set("x", -3e-6);
    set("x span", 6e-6);
    set("y", y_pos);
    set("y span", core_w);
    set("z span", core_h);
    set("index", ${nCore.toFixed(4)});
}

addpower;
set("name", "FarField_Mon");
set("monitor type", "Linear Y");
set("x", 4e-6);
set("y span", (n_emit + 2) * pitch_m);

errMsg = "";
try {
    run;
    E_far = farfield2d("FarField_Mon", 1, 501);
    ?"SimuView OPA FDTD complete. Peak E2 = " + num2str(max(E_far));
} catch(errMsg);
if (length(errMsg) > 0) {
    ?"FDTD error: " + errMsg;
}
`;
    return { filename: `${label}_opa_fdtd.lsf`, content };
  }

  if (primitiveType === 'waveguide' || primitiveType === 'stage-alignment' || primitiveType === 'eo-phase-shifter') {
    const widthUm = paramNum(node, ['coreWidthUm', 'widthUm'], 1.0);
    const heightUm = paramNum(node, ['coreThicknessUm', 'heightUm'], 0.3);
    const nCore = paramNum(node, ['nCore', 'nExtraordinary'], 1.996);
    const nClad = paramNum(node, ['nClad'], 1.444);
    const content = `# SimuView v2.0 Generated Lumerical MODE FDE Script: Waveguide / Coupler
${targetComment}
# Strictly follows Lumerical .lsf rules (SI units, singleton "FDE", semicolons)
if (layoutmode() == 0) { switchtolayout; }
deleteall;

wl_m = 1550e-9;
wg_w = ${widthUm}e-6;
wg_h = ${heightUm}e-6;

addrect;
set("name", "Cladding");
set("x", 0);
set("x span", 14e-6);
set("y", 0);
set("y span", 10e-6);
set("z span", 10e-6);
set("index", ${nClad.toFixed(4)});

addrect;
set("name", "Waveguide_Core");
set("x", 0);
set("x span", wg_w);
set("y", 0);
set("y span", wg_h);
set("z span", 10e-6);
set("index", ${nCore.toFixed(4)});

addfde;
setnamed("FDE", "solver type", "2D Z normal");
setnamed("FDE", "x span", 12e-6);
setnamed("FDE", "y span", 8e-6);
setnamed("FDE", "wavelength", wl_m);
setnamed("FDE", "min mesh step", 10e-9);

errMsg = "";
try {
    n_modes = findmodes;
    ?"Found modes: " + num2str(n_modes);
} catch(errMsg);
if (length(errMsg) > 0) {
    ?"FDE error: " + errMsg;
}
`;
    return { filename: `${label}_edge_coupler_fde.lsf`, content };
  }

  const mmiWUm = paramNum(node, ['mmiWidthUm', 'coreWidthUm'], 6.0);
  const mmiLUm = paramNum(node, ['mmiLengthUm', 'branchLengthUm'], 22.8);
  const coreHUm = paramNum(node, ['coreThicknessUm', 'heightUm'], 0.3);
  const nCore = paramNum(node, ['nCore'], 1.996);
  const content = `# SimuView v2.0 Generated Lumerical EME S-Parameter Export
${targetComment}
if (layoutmode() == 0) { switchtolayout; }
deleteall;

addrect;
set("name", "Device_Core");
set("x", 0);
set("x span", ${mmiLUm}e-6);
set("y", 0);
set("y span", ${mmiWUm}e-6);
set("z", 0);
set("z span", ${coreHUm}e-6);
set("index", ${nCore.toFixed(4)});

addeme;
setnamed("EME", "wavelength", 1550e-9);
setnamed("EME", "min mesh step", 10e-9);

errMsg = "";
try {
    run;
    emepropagate;
    S = getresult("EME", "user s matrix");
    ?"EME S-matrix exported for ${label}.";
} catch(errMsg);
if (length(errMsg) > 0) {
    ?"EME error: " + errMsg;
}
`;
  return { filename: `${label}_eme_sparam.lsf`, content };
}
