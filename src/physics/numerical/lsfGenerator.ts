import type { CircuitNode } from '../../circuit/circuitSchema';
import type { PhysicsPrimitiveType } from '../primitives';

export function generateLsfScript(
  primitiveType: PhysicsPrimitiveType,
  node?: CircuitNode
): { filename: string; content: string } {
  const label = (node?.label ?? node?.partNumber ?? primitiveType).replace(/[^a-zA-Z0-9_-]/g, '_');

  if (primitiveType === 'opa-array') {
    const pitchUm = Number(node?.params?.emitterPitchUm ?? 1.55);
    const countZ = Number(node?.params?.emitterCountZ ?? 16);
    const content = `# SimuView v2.0 Generated Lumerical FDTD Script: OPA Emitter Array
# Strictly follows Lumerical .lsf rules (SI units, singleton "FDTD", semicolons)
if (layoutmode() == 0) { switchtolayout; }
deleteall;

wl_m = 1550e-9;
pitch_m = ${pitchUm}e-6;
n_emit = ${countZ};
core_w = 0.45e-6;
core_h = 0.22e-6;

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
    set("material", "Si (Silicon) - Palik");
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

  if (primitiveType === 'waveguide' || primitiveType === 'stage-alignment') {
    const widthUm = Number(node?.params?.widthUm ?? 3.5);
    const content = `# SimuView v2.0 Generated Lumerical MODE FDE Script: UHNA3 Edge Coupler
# Strictly follows Lumerical .lsf rules (SI units, singleton "FDE", semicolons)
if (layoutmode() == 0) { switchtolayout; }
deleteall;

wl_m = 1550e-9;
wg_w = ${widthUm}e-6;
wg_h = 0.22e-6;

addrect;
set("name", "SiN_Core");
set("x", 0);
set("x span", wg_w);
set("y", 0);
set("y span", wg_h);
set("z span", 10e-6);
set("index", 1.985);

addfde;
setnamed("FDE", "solver type", "2D Z normal");
setnamed("FDE", "x span", 14e-6);
setnamed("FDE", "y span", 14e-6);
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

  const content = `# SimuView v2.0 Generated Lumerical EME S-Parameter Export
if (layoutmode() == 0) { switchtolayout; }
deleteall;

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
