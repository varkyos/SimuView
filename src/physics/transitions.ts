import type { ThorlabsCatalogItem } from '../catalog';
import type { ConnectionMedium } from '../circuit/circuitSchema';

export type TransitionModelMode = 'analytic' | 'numerical-table' | 'manual';

export interface AnalyticTransitionParams {
  dxUm: number;
  dyUm: number;
  gapZUm: number;
  tiltMrad: number;
  sourceMfdUm?: number;
  targetMfdUm?: number;
  nMedium: number;
  nFacet: number;
  arCoated: boolean;
}

export interface NumericalTransitionParams {
  tableId: string;
  waveguideWidthUm: number;
  dxUm: number;
  dyUm: number;
  gapZUm: number;
  indexMedium: 'air' | 'gel';
  fpBound: 'avg' | 'min' | 'max';
}

export interface ManualTransitionParams {
  insertionLossDb: number;
  returnLossDb: number;
}

export interface OpticalTransitionModel {
  mode: TransitionModelMode;
  analytic?: AnalyticTransitionParams;
  numerical?: NumericalTransitionParams;
  manual?: ManualTransitionParams;
}

export const BUILTIN_UHNA3_TABLE_ID = 'builtin-uhna3-sin-edge';

export function createDefaultAnalyticTransition(
  nFacet = 1.46,
  arCoated = true
): OpticalTransitionModel {
  return {
    mode: 'analytic',
    analytic: {
      dxUm: 0,
      dyUm: 0,
      gapZUm: 0,
      tiltMrad: 0,
      nMedium: 1.0,
      nFacet,
      arCoated,
    },
  };
}

export function createDefaultUhna3Transition(
  waveguideWidthUm = 3.5
): OpticalTransitionModel {
  return {
    mode: 'numerical-table',
    numerical: {
      tableId: BUILTIN_UHNA3_TABLE_ID,
      waveguideWidthUm,
      dxUm: 0,
      dyUm: 0,
      gapZUm: 0,
      indexMedium: 'air',
      fpBound: 'avg',
    },
    analytic: {
      dxUm: 0,
      dyUm: 0,
      gapZUm: 0,
      tiltMrad: 0,
      sourceMfdUm: 4.1,
      targetMfdUm: 3.2,
      nMedium: 1.0,
      nFacet: 1.98,
      arCoated: false,
    },
    manual: {
      insertionLossDb: 1.37,
      returnLossDb: 14.7,
    },
  };
}

function isPicItem(item: ThorlabsCatalogItem | undefined): boolean {
  if (!item) return false;
  return (
    item.category === 'chips' ||
    item.opticalBehavior === 'waveguide' ||
    item.opticalBehavior === 'opa-emitter'
  );
}

/**
 * Create a smart default OpticalTransitionModel for the receiving end of a connection.
 * UHNA3 fiber -> PIC chip automatically defaults to the built-in Lumerical FDE UHNA3 table.
 */
export function createDefaultTransitionForConnection(
  fromItem: ThorlabsCatalogItem | undefined,
  toItem: ThorlabsCatalogItem | undefined,
  medium: ConnectionMedium
): { transitionStart?: OpticalTransitionModel; transitionEnd?: OpticalTransitionModel } {
  const fromIsPic = isPicItem(fromItem);
  const toIsPic = isPicItem(toItem);

  const transitionStart =
    fromIsPic && medium === 'fiber-uhna3'
      ? createDefaultUhna3Transition(
          typeof fromItem?.defaultParams?.widthUm === 'number'
            ? fromItem.defaultParams.widthUm
            : 3.5
        )
      : undefined;

  const transitionEnd =
    toIsPic && medium === 'fiber-uhna3'
      ? createDefaultUhna3Transition(
          typeof toItem?.defaultParams?.widthUm === 'number'
            ? toItem.defaultParams.widthUm
            : 3.5
        )
      : toItem?.symbol2D === 'fiberport' || toItem?.symbol2D === 'fiber-collimator'
        ? createDefaultAnalyticTransition(1.46, true)
        : undefined;

  return { transitionStart, transitionEnd };
}
