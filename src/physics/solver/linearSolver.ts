import { cAbs2, cDiv, cMul, cSub, type Complex } from './complex';

/**
 * Solve A * x = b over C using Gaussian elimination with partial pivoting.
 * Includes a tiny diagonal regularization guard for singular resonant cavities.
 */
export function solveComplexLinearSystem(A: Complex[][], b: Complex[]): Complex[] {
  const n = b.length;
  if (n === 0) return [];

  const M: Complex[][] = A.map((row, i) => [
    ...row.map((v) => ({ re: v.re, im: v.im })),
    { re: b[i].re, im: b[i].im },
  ]);

  for (let col = 0; col < n; col += 1) {
    let pivotRow = col;
    let maxMag2 = cAbs2(M[col][col]);
    for (let row = col + 1; row < n; row += 1) {
      const mag2 = cAbs2(M[row][col]);
      if (mag2 > maxMag2) {
        maxMag2 = mag2;
        pivotRow = row;
      }
    }

    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }

    if (maxMag2 < 1e-24) {
      M[col][col] = { re: M[col][col].re + 1e-12, im: M[col][col].im };
    }

    const pivot = M[col][col];
    for (let row = col + 1; row < n; row += 1) {
      const factor = cDiv(M[row][col], pivot);
      if (factor.re === 0 && factor.im === 0) continue;
      M[row][col] = { re: 0, im: 0 };
      for (let j = col + 1; j <= n; j += 1) {
        M[row][j] = cSub(M[row][j], cMul(factor, M[col][j]));
      }
    }
  }

  const x: Complex[] = new Array(n);
  for (let i = n - 1; i >= 0; i -= 1) {
    let sum = M[i][n];
    for (let j = i + 1; j < n; j += 1) {
      sum = cSub(sum, cMul(M[i][j], x[j]));
    }
    x[i] = cDiv(sum, M[i][i]);
  }
  return x;
}
