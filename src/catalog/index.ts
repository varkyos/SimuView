export {
  CATALOG_CATEGORY_ORDER,
  CATEGORY_METADATA,
  STANDARD_OPTICAL_AXIS_MM,
  thorlabsModelPath,
  thorlabsProductUrl,
  type CatalogCategory,
  type CategoryMetadata,
  type OpticalBehavior,
  type OpticalPortDirection,
  type OpticalPortSpec,
  type OpticalPortType,
  type Procedural3DKind,
  type Symbol2DKind,
  type ThorlabsCatalogItem,
} from './schema';

export {
  THORLABS_CATALOG,
  getCatalogByCategory,
  getCatalogItem,
  getSwappableParts,
  searchCatalog,
} from './catalogRegistry';

export { BREADBOARD_ITEMS } from './items/breadboards';
export { CHIP_ITEMS } from './items/chips';
export { DETECTOR_ITEMS } from './items/detectors';
export { FIBER_ITEMS } from './items/fiber';
export { OPTICS_ITEMS } from './items/optics';
export { OPTOMECHANICS_ITEMS } from './items/optomechanics';
export { SOURCE_ITEMS } from './items/sources';
export { STAGE_ITEMS } from './items/stages';
