/**
 * Tests for LuxarLayer — Luxar rendered inside a host-owned Three.js pipeline.
 *
 * Runs in the `node` environment with `window`/`document` stubbed, rather than
 * under jsdom: the layer owns no DOM (that is the whole point of it), and the
 * only thing it asks of the browser is that those globals exist. Avoiding jsdom
 * also keeps this file runnable below the repo's Node 22.16 test floor.
 *
 * The layer is almost entirely wiring, so these tests target the contract a
 * host depends on rather than re-testing the subsystems it wires:
 *   - ordering constraints that are easy to regress and silent when broken
 *     (capabilities before any node; dims resolved after attach, before the
 *     first slice),
 *   - the nD update coalescing, which exists because a scrubbing host outruns
 *     the loader by ~30x,
 *   - teardown actually reaching what the layer owns (its loader manager,
 *     materials, dimensions) and releasing its data-worker pool lease (a leak
 *     here strands the whole pool on every host remount),
 *   - the no-op guarantees a host relies on when calling `update()` every
 *     frame from before load until after dispose.
 */

import { describe, it, expect, beforeEach, vi } from 'vitest';
import * as THREE from 'three';
import type { DimensionMetadata, SimpleDims } from '../../../types/dims';
import { PointMaterial } from '../../../rendering/materials/point/material-glsl';
import { LineMaterial } from '../../../rendering/materials/line/material-glsl';
import { GSplatMaterial } from '../../../rendering/materials/gsplat/material-glsl';
import { MeshMaterial } from '../../../rendering/materials/mesh/material-glsl';
import { GSplatTSLMaterial } from '../../../rendering/materials/gsplat/material-tsl';
import { PointTSLMaterial } from '../../../rendering/materials/point/material-tsl';
import { LineTSLMaterial } from '../../../rendering/materials/line/material-tsl';
import { MeshTSLMaterial } from '../../../rendering/materials/mesh/material-tsl';
import { applyLodFade } from '../../../scene/lod-fade';
import { stampLadderComplete } from '../../../data/scene-loader/commit/stamp-view-version';

// The layer's only browser requirement: these must exist.
vi.stubGlobal('window', globalThis.window ?? {});
vi.stubGlobal('document', globalThis.document ?? {});

const loadSceneMock = vi.fn();
const updateSceneForDimensionsMock = vi.fn();
const prefetchSceneForDimensionsMock = vi.fn();

vi.mock('../../../data/zarr-loader', () => ({
  loadScene: (...args: unknown[]) => loadSceneMock(...args),
  updateSceneForDimensions: (...args: unknown[]) => updateSceneForDimensionsMock(...args),
  prefetchSceneForDimensions: (...args: unknown[]) => prefetchSceneForDimensionsMock(...args),
}));

const setLODGroupRegistryFactory = vi.fn();
const setRequestRender = vi.fn();
const setKTX2TextureDecoder = vi.fn();
const setRefinementDensityProvider = vi.fn();
const disposeInstance = vi.fn();
const getProfiler = vi.fn();
function makeSceneLoaderStub() {
  let archiveFault: Error | null = null;
  const archiveFaultListeners = new Set<(error: Error) => void>();
  return {
    lodGroupRegistry: {
      evaluatePerFrame: vi.fn(() => ({ levelChanged: false, cullChanged: false })),
      takeDrawnStateChanged: vi.fn(() => false),
    },
    nodeFactory: { rebuildAfterContextRestore: vi.fn() },
    isUpdateInProgress: vi.fn(() => false),
    resumeDensityDeferredRefinement: vi.fn(() => 0),
    updateView: vi.fn(),
    get archiveFault() {
      return archiveFault;
    },
    onArchiveFault: vi.fn(
      (listener: (error: Error) => void, options: { replayCurrent?: boolean } = {}) => {
        archiveFaultListeners.add(listener);
        if (options.replayCurrent && archiveFault) listener(archiveFault);
        return () => archiveFaultListeners.delete(listener);
      }
    ),
    emitArchiveFault(error: Error) {
      archiveFault = error;
      for (const listener of [...archiveFaultListeners]) listener(error);
    },
    resetArchiveFault() {
      archiveFault = null;
      archiveFaultListeners.clear();
    },
  };
}

const sceneLoaderStub = makeSceneLoaderStub();
let currentSceneLoaderStub = sceneLoaderStub;

const destroyAllAsync = vi.fn(async () => {});
const destroyLoaderAsync = vi.fn(async (_id: string) => {});

// The layer's OWN manager (it never reaches `SceneLoaderManager.getInstance()`).
const sceneLoaderManagerOptions: unknown[] = [];
const setManagerDepthSort = vi.fn();
vi.mock('../../../data/scene-loader-manager', () => ({
  SceneLoaderManager: class {
    constructor(options: unknown) {
      sceneLoaderManagerOptions.push(options);
    }
    static getInstance(): never {
      throw new Error('a LuxarLayer must not reach the LuxarApp loader manager');
    }
    setLODGroupRegistryFactory = setLODGroupRegistryFactory;
    setRequestRender = setRequestRender;
    setKTX2TextureDecoder = setKTX2TextureDecoder;
    setRefinementDensityProvider = setRefinementDensityProvider;
    setDepthSortCoordinator = setManagerDepthSort;
    getProfiler = getProfiler;
    getLoader = () => currentSceneLoaderStub;
    destroyAllAsync = () => destroyAllAsync();
    destroyLoaderAsync = (id: string) => destroyLoaderAsync(id);
    dispose = () => disposeInstance();
  },
}));

vi.mock('../../../scene/lod-group-registry', () => ({
  LODGroupRegistry: class {
    constructor(public deps: unknown) {}
  },
}));

const dimsState: SimpleDims = {
  ndim: 4,
  displayed: [0, 1, 2],
  currentStep: [0, 0, 0, 0],
  metadata: [],
};
const initFromScene = vi.fn();
const setDimensionValueMock = vi.fn();
const resetDims = vi.fn();
const getDimsMock = vi.fn((): SimpleDims | null => dimsState);
const getDimensionMetadataMock = vi.fn((): DimensionMetadata[] => dimsState.metadata ?? []);
const getDimensionRangesMock = vi.fn((): Array<[number, number]> => []);

vi.mock('../../../scene/scene-dims-manager', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../../scene/scene-dims-manager')>();
  return {
    ...actual,
    // The layer's OWN dimension state.
    SceneDimsManager: class {
      initFromScene = (...a: unknown[]) => initFromScene(...a);
      getDims = () => getDimsMock();
      getDimensionNames = () => ['x', 'y', 'z', 'time'];
      getDimensionMetadata = () => getDimensionMetadataMock();
      getDimensionRanges = () => getDimensionRangesMock();
      setDimensionValue = (...a: unknown[]) => setDimensionValueMock(...a);
      reset = () => resetDims();
    },
  };
});

const setCaps = vi.fn();
const updateCameraParams = vi.fn();
const disposeMaterials = vi.fn();
const rebuildMaterials = vi.fn();
const onPhysicalMaterialCreated = vi.fn();
const registerLayerMaterial = vi.fn();
// The layer's OWN material manager.
vi.mock('../../../rendering/material-manager', () => ({
  MaterialManager: class {
    setCaps = (...a: unknown[]) => setCaps(...a);
    updateCameraParams = (...a: unknown[]) => updateCameraParams(...a);
    register = (material: THREE.Material) => registerLayerMaterial(material);
    onPhysicalMaterialCreated = (...a: unknown[]) => onPhysicalMaterialCreated(...a);
    dispose = () => disposeMaterials();
    rebuildAfterContextRestore = () => rebuildMaterials();
  },
}));

const ensureEnvironment = vi.fn();
const isEnvironmentReady = vi.fn(() => false);
const rebuildEnvironment = vi.fn();
const disposeEnvironment = vi.fn();
const createSceneEnvironment = vi.fn((_renderer: unknown, _backend: unknown, _scene: unknown) => ({
  ensure: () => ensureEnvironment(),
  isReady: () => isEnvironmentReady(),
  rebuild: () => rebuildEnvironment(),
  dispose: () => disposeEnvironment(),
}));
vi.mock('../../../rendering/environment/scene-environment', () => ({
  createSceneEnvironment: (renderer: unknown, backend: unknown, scene: unknown) =>
    createSceneEnvironment(renderer, backend, scene),
}));

vi.mock('../../../rendering/renderer-capabilities', () => ({
  createRendererCapabilities: (renderer: { isWebGLRenderer?: boolean }) =>
    renderer.isWebGLRenderer === true
      ? { backend: 'webgl', apiSurface: 'webgl2', backendKind: 'webgl', maxTextureSize: 4096 }
      : {
          backend: 'webgpu',
          apiSurface: 'webgpu',
          backendKind: 'webgpu-native',
          maxTextureSize: 8192,
        },
  isWebGLRenderer: (renderer: { isWebGLRenderer?: boolean }) => renderer.isWebGLRenderer === true,
}));

// The per-backend switches renderer-setup flips for the app's own renderer.
// Spied rather than stubbed: the real modules hold the state materials read.
const backendConfig = vi.hoisted(() => ({
  policy: vi.fn(),
  textureLayout: vi.fn(),
  rowUploads: vi.fn(),
}));
vi.mock('../../../rendering/renderer-backend-policy', async (importOriginal) => {
  const actual =
    await importOriginal<typeof import('../../../rendering/renderer-backend-policy')>();
  return {
    ...actual,
    configureRendererBackendPolicy: (
      kind: Parameters<typeof actual.configureRendererBackendPolicy>[0]
    ) => {
      backendConfig.policy(kind);
      actual.configureRendererBackendPolicy(kind);
    },
  };
});
vi.mock('../../../rendering/element-texture-layout', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../../rendering/element-texture-layout')>();
  return {
    ...actual,
    configureElementTextureLayout: (maxTextureSize: number) => {
      backendConfig.textureLayout(maxTextureSize);
      actual.configureElementTextureLayout(maxTextureSize);
    },
  };
});
vi.mock('../../../rendering/element-texture-row-upload', async (importOriginal) => {
  const actual =
    await importOriginal<typeof import('../../../rendering/element-texture-row-upload')>();
  return {
    ...actual,
    installElementTextureRowUploads: (renderer: unknown) => {
      backendConfig.rowUploads(renderer);
      return actual.installElementTextureRowUploads(renderer);
    },
  };
});
const reduceGpuByteBudgetForContextLoss = vi.fn();
const initializeGpuByteBudget = vi.fn();
vi.mock('../../../rendering/gpu-byte-budget', () => ({
  getGpuByteBudget: () => 1024,
  initializeGpuByteBudget: (...args: unknown[]) => initializeGpuByteBudget(...args),
  reduceGpuByteBudgetForContextLoss: () => reduceGpuByteBudgetForContextLoss(),
}));

const configureBlendModeProgramWarmup = vi.fn();
const warmSceneBlendModePrograms = vi.fn(async (_root: THREE.Object3D) => {});
const clearBlendModeProgramWarmup = vi.fn();
// The layer's OWN warm-up manager (registered for commit routing).
const registerBlendWarmupManager = vi.fn();
const unregisterBlendWarmupManager = vi.fn();
vi.mock('../../../rendering/blend-warmup', () => ({
  BlendWarmupManager: class {
    configure = (...a: unknown[]) => configureBlendModeProgramWarmup(...a);
    warmScene = (root: THREE.Object3D) => warmSceneBlendModePrograms(root);
    clear = () => clearBlendModeProgramWarmup();
  },
  registerBlendWarmupManager: (m: unknown) => registerBlendWarmupManager(m),
  unregisterBlendWarmupManager: (m: unknown) => unregisterBlendWarmupManager(m),
}));

const inputProfile = vi.hoisted(() => ({
  deviceClass: 'laptop' as 'mobile' | 'laptop' | 'desktop',
}));
vi.mock('../../../utils/input-capabilities', () => ({
  getInputProfile: () => inputProfile,
}));

const configureDepthSort = vi.fn();
const setDepthSortEnabled = vi.fn();
const evaluateDepthSortPerFrame = vi.fn((): boolean => false);
const warmUpDepthSortWorker = vi.fn();
const releaseDepthSortNode = vi.fn();
const disposeDepthSort = vi.fn();
// The layer's OWN coordinator instance; every instance forwards to the spies
// above (one layer per test).
vi.mock('../../../rendering/depth-sort-coordinator', () => ({
  DepthSortCoordinator: class {
    configure = (...a: unknown[]) => configureDepthSort(...a);
    setEnabled = (...a: unknown[]) => setDepthSortEnabled(...a);
    evaluatePerFrame = () => evaluateDepthSortPerFrame();
    warmUp = () => warmUpDepthSortWorker();
    dispose = () => disposeDepthSort();
  },
  releaseDepthSortNode: (mesh: THREE.Mesh) => releaseDepthSortNode(mesh),
}));

// The shared pool: the layer holds a lease, and its dispose releases it.
const disposeWorkerPool = vi.fn();
const retainWorkerPool = vi.fn();
vi.mock('../../../workers/worker-pool', () => ({
  retainWorkerPool: (host: unknown) => retainWorkerPool(host),
  releaseWorkerPool: (host: unknown) => disposeWorkerPool(host),
}));

const applyModuleOverrides = vi.fn();
vi.mock('../../../core/app/init/module-overrides', () => ({
  applyModuleOverrides: (...a: unknown[]) => applyModuleOverrides(...a),
}));

import { LuxarLayer, type LuxarLayerOptions } from '../../../core/layer/luxar-layer';
import { DensityGuard, getDensityGuard } from '../../../scene/density-guard';
import { attachSceneGraphIndex, sceneGraphIndexOf } from '../../../utils/scene-graph-index';
import {
  getProjectedDensityTracker,
  ProjectedDensityTracker,
} from '../../../scene/projected-density';

function makeOptions(overrides: Partial<LuxarLayerOptions> = {}): LuxarLayerOptions {
  const renderer = {
    isWebGLRenderer: true,
    getDrawingBufferSize: (v: THREE.Vector2) => v.set(1600, 1200),
    getPixelRatio: () => 2,
  } as unknown as LuxarLayerOptions['renderer'];
  return {
    renderer,
    getCamera: () => new THREE.PerspectiveCamera(50, 1, 0.1, 100),
    getViewportSize: () => ({ width: 800, height: 600 }),
    scene: new THREE.Scene(),
    ...overrides,
  };
}

describe('LuxarLayer', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    inputProfile.deviceClass = 'laptop';
    onPhysicalMaterialCreated.mockReturnValue(() => {});
    isEnvironmentReady.mockReturnValue(false);
    sceneLoaderStub.resetArchiveFault();
    currentSceneLoaderStub = sceneLoaderStub;
    loadSceneMock.mockImplementation(async () => new THREE.Group());
    updateSceneForDimensionsMock.mockResolvedValue(undefined);
    getDimsMock.mockReturnValue(dimsState);
    getDimensionMetadataMock.mockReturnValue(dimsState.metadata ?? []);
    getDimensionRangesMock.mockReturnValue([]);
  });

  describe('construction', () => {
    it('uses the configured default when gpuPoolMaxBytes is omitted', () => {
      new LuxarLayer(makeOptions());

      expect(initializeGpuByteBudget).toHaveBeenCalledWith(undefined);
    });

    it.each([0, 640_000_000])(
      'configures GPU byte budget %s before installing the LOD registry',
      (gpuPoolMaxBytes) => {
        new LuxarLayer(makeOptions({ gpuPoolMaxBytes }));

        expect(initializeGpuByteBudget).toHaveBeenCalledWith(gpuPoolMaxBytes);
        expect(initializeGpuByteBudget.mock.invocationCallOrder[0]).toBeLessThan(
          setLODGroupRegistryFactory.mock.invocationCallOrder[0]
        );
      }
    );

    it('pushes renderer capabilities into materials before any node can be built', () => {
      new LuxarLayer(makeOptions());
      expect(setCaps).toHaveBeenCalledTimes(1);
      // The GLSL/TSL dispatch branches on caps, so a node built before this
      // would silently get the wrong backend.
      expect(setCaps.mock.invocationCallOrder[0]).toBeLessThan(
        setLODGroupRegistryFactory.mock.invocationCallOrder[0]
      );
    });

    it('seeds camera params from the host camera', () => {
      new LuxarLayer(makeOptions());
      expect(updateCameraParams).toHaveBeenCalledWith(expect.any(THREE.Vector2), undefined, 2);
    });

    it('forwards wasm/worker path overrides', () => {
      new LuxarLayer(makeOptions({ wasmPath: '/w.js', workerPath: '/dw.js' }));
      expect(applyModuleOverrides).toHaveBeenCalledWith({
        wasmPath: '/w.js',
        workerPath: '/dw.js',
      });
    });

    it('warms the depth-sort worker while the page is still idle', () => {
      new LuxarLayer(makeOptions());
      expect(warmUpDepthSortWorker).toHaveBeenCalled();
    });

    it('installs the renderer-owned KTX2 decoder on the loader manager', () => {
      new LuxarLayer(makeOptions());
      expect(setKTX2TextureDecoder).toHaveBeenCalledWith(expect.any(Function));
    });

    it('configures blend-program warm-up against the host WebGL pipeline', async () => {
      const options = makeOptions();
      const layer = new LuxarLayer(options);
      await layer.load('http://example.test/scene.zarr');
      expect(configureBlendModeProgramWarmup).toHaveBeenCalledWith({
        enabled: true,
        renderer: options.renderer,
        camera: expect.any(THREE.Camera),
        targetScene: options.scene,
        pipelineVariants: false,
      });
    });

    it('disables blend-program warm-up on mobile', async () => {
      inputProfile.deviceClass = 'mobile';
      const options = makeOptions();
      const layer = new LuxarLayer(options);
      await layer.load('http://example.test/scene.zarr');

      expect(configureBlendModeProgramWarmup).toHaveBeenCalledWith({
        enabled: false,
        renderer: options.renderer,
        camera: expect.any(THREE.Camera),
        targetScene: options.scene,
        pipelineVariants: false,
      });
    });

    it('honours blendWarmup: false like the app does', async () => {
      const options = makeOptions({ blendWarmup: false });
      const layer = new LuxarLayer(options);
      await layer.load('http://example.test/scene.zarr');

      expect(configureBlendModeProgramWarmup).toHaveBeenCalledWith({
        enabled: false,
        renderer: options.renderer,
        camera: expect.any(THREE.Camera),
        targetScene: options.scene,
        pipelineVariants: false,
      });
    });

    it('warms pipeline variants (one per blend mode) for a WebGPU renderer', async () => {
      const target = new THREE.WebGLRenderTarget(1, 1);
      const getWarmupRenderTarget = vi.fn(() => target);
      const options = makeOptions({
        getWarmupRenderTarget,
        renderer: {
          getDrawingBufferSize: (v: THREE.Vector2) => v.set(800, 600),
          getPixelRatio: () => 2,
        } as unknown as LuxarLayerOptions['renderer'],
      });
      const layer = new LuxarLayer(options);
      await layer.load('http://example.test/scene.zarr');

      expect(configureBlendModeProgramWarmup).toHaveBeenCalledWith({
        enabled: true,
        renderer: options.renderer,
        camera: expect.any(THREE.Camera),
        targetScene: options.scene,
        pipelineVariants: true,
        getRenderTarget: getWarmupRenderTarget,
      });
    });

    it('configures the backend switches for a host WebGPU renderer', () => {
      // Without these a host WebGPU renderer keeps the classic-WebGL defaults:
      // chunked ordering applies that wait on an upload callback WebGPU never
      // fires (a >1M sort stalls after its first slice), no RenderObject
      // eviction after a pool grow, and full element-texture uploads.
      const renderer = {
        getDrawingBufferSize: (v: THREE.Vector2) => v.set(800, 600),
        getPixelRatio: () => 2,
      } as unknown as LuxarLayerOptions['renderer'];
      new LuxarLayer(makeOptions({ renderer }));

      expect(backendConfig.policy).toHaveBeenCalledWith('webgpu-native');
      expect(backendConfig.textureLayout).toHaveBeenCalledWith(8192);
      expect(backendConfig.rowUploads).toHaveBeenCalledWith(renderer);
    });

    it('configures the backend switches for a host WebGL renderer', () => {
      new LuxarLayer(makeOptions());

      expect(backendConfig.policy).toHaveBeenCalledWith('webgl');
      expect(backendConfig.textureLayout).toHaveBeenCalledWith(4096);
    });

    it('skips depth-sort wiring when disabled', () => {
      new LuxarLayer(makeOptions({ depthSort: false }));
      expect(configureDepthSort).not.toHaveBeenCalled();
      expect(warmUpDepthSortWorker).not.toHaveBeenCalled();
      // Not wiring is not the same as disabling: the module-level flag gates
      // registration, the per-frame renderOrder pass, and worker spawn, so
      // returning early without clearing it leaves the option doing nothing.
      expect(setDepthSortEnabled).toHaveBeenCalledWith(false);
    });

    it('enables the depth-sort module flag by default', () => {
      new LuxarLayer(makeOptions());
      expect(setDepthSortEnabled).toHaveBeenCalledWith(true);
    });

    it('supplies every LOD-registry dep', () => {
      // A dep that is merely ABSENT degrades silently: eviction bails without
      // resident-byte measurement, and archive-fault gating reads undefined as
      // no fault. Snapshotting the key set catches either wiring regression.
      new LuxarLayer(makeOptions());
      const factory = setLODGroupRegistryFactory.mock.calls[0][0] as (o: unknown) => {
        deps: Record<string, unknown>;
      };
      const requestReprocess = vi.fn();
      // The registry's `isUpdateInProgress` dep is wired to the PASS-level
      // predicate, not the lock-level one: a refinement hold must not defer a
      // partition resync.
      const isUpdateInProgress = vi.fn(() => false);
      const isLoadPassInProgress = vi.fn(() => true);
      const { deps } = factory({
        currentViewVersion: 1,
        gpuBufferPool: undefined,
        archiveFault: null,
        requestReprocess,
        isUpdateInProgress,
        isLoadPassInProgress,
      });

      expect(Object.keys(deps).sort()).toEqual(
        [
          'getCamera',
          'getCommittedViewState',
          'getCrossFadeEnabled',
          'getDisplayDims',
          'getEnergyCompEnabled',
          'getForceFinestLOD',
          'getLodBias',
          'hasArchiveFault',
          'hasNetworkFailureUnder',
          'isUpdateInProgress',
          'getResidentByteBudget',
          'getResidentBytes',
          'getViewContext',
          'getViewVersion',
          'getViewportSize',
          'registerMaterial',
          'requestRender',
          'requestReprocess',
        ].sort()
      );
      (deps.requestReprocess as (paths: readonly string[]) => void)(['/p']);
      expect(requestReprocess).toHaveBeenCalledOnce();
      // The re-entering part paths pass straight through to the owner so the
      // resync stays targeted (and bump-free) in layer mode too.
      expect(requestReprocess).toHaveBeenCalledWith(['/p']);
      expect((deps.isUpdateInProgress as () => boolean)()).toBe(true);
      expect(isLoadPassInProgress).toHaveBeenCalledOnce();
      expect(isUpdateInProgress).not.toHaveBeenCalled();
    });

    it('reports no resident bytes rather than throwing when the pool is absent', () => {
      new LuxarLayer(makeOptions());
      const factory = setLODGroupRegistryFactory.mock.calls[0][0] as (o: unknown) => {
        deps: { getResidentBytes: () => number };
      };
      const { deps } = factory({ currentViewVersion: 1, gpuBufferPool: undefined });
      expect(deps.getResidentBytes()).toBe(0);
    });

    it('reports no display dims before the scene resolves them', () => {
      // NOT [0, 1, 2]: that default projects a 2D scene onto a phantom Z. An
      // empty list trips the registry's own `length < 2` early return instead.
      getDimsMock.mockReturnValueOnce(null);
      new LuxarLayer(makeOptions());
      const factory = setLODGroupRegistryFactory.mock.calls[0][0] as (o: unknown) => {
        deps: { getDisplayDims: () => number[] };
      };
      const { deps } = factory({ currentViewVersion: 1 });
      expect(deps.getDisplayDims()).toEqual([]);
    });

    it('reads its own display dims and registers LOD fade materials with its own manager', () => {
      const displayed = [1, 2, 3];
      new LuxarLayer(makeOptions());
      const factory = setLODGroupRegistryFactory.mock.calls[0][0] as (o: unknown) => {
        deps: { getDisplayDims: () => number[]; registerMaterial: (m: THREE.Material) => void };
      };
      const { deps } = factory({ currentViewVersion: 1 });
      const material = new THREE.MeshBasicMaterial();

      getDimsMock.mockReturnValue({ ...dimsState, displayed });
      expect(deps.getDisplayDims()).toEqual(displayed);
      deps.registerMaterial(material);
      expect(registerLayerMaterial).toHaveBeenCalledExactlyOnceWith(material);
    });

    it('leaves the app density tracker configured when a layer is made and disposed', async () => {
      const tracker = getProjectedDensityTracker();
      const configure = vi.spyOn(tracker, 'configure');
      const reset = vi.spyOn(tracker, 'reset');
      const guardConfigure = vi.spyOn(getDensityGuard(), 'configure');
      const layer = new LuxarLayer(makeOptions());
      expect(configure).not.toHaveBeenCalled();
      expect(guardConfigure).not.toHaveBeenCalled();

      await layer.dispose();
      expect(reset).not.toHaveBeenCalled();
      configure.mockRestore();
      reset.mockRestore();
      guardConfigure.mockRestore();
    });

    it('wires the density guard like the app does, honouring the option', () => {
      new LuxarLayer(makeOptions());
      // On: the refinement rung gate reads the tracker's records.
      expect(setRefinementDensityProvider).toHaveBeenLastCalledWith(
        expect.any(Function),
        expect.objectContaining({ blendable: expect.any(Number) })
      );

      setRefinementDensityProvider.mockClear();
      new LuxarLayer(makeOptions({ densityGuard: false }));
      // Off: bytes-only admission.
      expect(setRefinementDensityProvider).toHaveBeenLastCalledWith(null, expect.any(Object));
    });

    it('threads densityCap into the guard like the app does', () => {
      // Same option, same wiring as LuxarAppOptions.densityCap (?densityCap=N).
      new LuxarLayer(makeOptions({ densityCap: 7 }));
      expect(setRefinementDensityProvider).toHaveBeenLastCalledWith(
        expect.any(Function),
        expect.objectContaining({ blendable: 7 })
      );
    });

    it('threads the LOD flags through to the registry', () => {
      new LuxarLayer(
        makeOptions({ lodFade: false, lodEnergyComp: false, lodFinest: true, lodBias: 4 })
      );
      const factory = setLODGroupRegistryFactory.mock.calls[0][0] as (o: unknown) => {
        deps: {
          getCrossFadeEnabled: () => boolean;
          getEnergyCompEnabled: () => boolean;
          getForceFinestLOD: () => boolean;
          getLodBias: () => number;
        };
      };
      const { deps } = factory({ currentViewVersion: 1 });
      expect(deps.getCrossFadeEnabled()).toBe(false);
      expect(deps.getEnergyCompEnabled()).toBe(false);
      expect(deps.getForceFinestLOD()).toBe(true);
      expect(deps.getLodBias()).toBe(4);
    });
  });

  describe('load', () => {
    it('builds a lazy physical-material environment in the host scene', async () => {
      let notifyPhysicalMaterial!: () => void;
      const unsubscribe = vi.fn();
      onPhysicalMaterialCreated.mockImplementationOnce((listener: () => void) => {
        notifyPhysicalMaterial = listener;
        return unsubscribe;
      });
      loadSceneMock.mockImplementationOnce(async () => {
        notifyPhysicalMaterial();
        return new THREE.Group();
      });
      const options = makeOptions();
      const layer = new LuxarLayer(options);

      await layer.load('http://example.test/scene.zarr');

      expect(createSceneEnvironment).toHaveBeenCalledWith(options.renderer, 'glsl', options.scene);
      expect(ensureEnvironment).toHaveBeenCalledTimes(1);

      await layer.dispose();
      expect(unsubscribe).toHaveBeenCalledTimes(1);
      expect(disposeEnvironment).toHaveBeenCalledTimes(1);
    });

    it('preserves a host-supplied scene environment', async () => {
      const options = makeOptions();
      options.scene.environment = new THREE.Texture();
      const layer = new LuxarLayer(options);

      await layer.load('http://example.test/scene.zarr');

      expect(createSceneEnvironment).not.toHaveBeenCalled();
      expect(onPhysicalMaterialCreated).not.toHaveBeenCalled();
    });

    it('keeps loading when the embedded environment build fails', async () => {
      let notifyPhysicalMaterial!: () => void;
      onPhysicalMaterialCreated.mockImplementationOnce((listener: () => void) => {
        notifyPhysicalMaterial = listener;
        return () => {};
      });
      ensureEnvironment.mockImplementationOnce(() => {
        throw new Error('PMREM failed');
      });
      loadSceneMock.mockImplementationOnce(async () => {
        notifyPhysicalMaterial();
        return new THREE.Group();
      });
      const layer = new LuxarLayer(makeOptions());

      await expect(layer.load('http://example.test/scene.zarr')).resolves.toBeInstanceOf(
        THREE.Group
      );
    });

    it('delivers terminal dataset faults and replays them to late subscribers', async () => {
      const layer = new LuxarLayer(makeOptions());
      const earlyListener = vi.fn();
      layer.onDatasetFault(earlyListener);
      await layer.load('http://example.test/scene.zarr');

      const fault = new Error('archive unavailable');
      sceneLoaderStub.emitArchiveFault(fault);

      expect(earlyListener).toHaveBeenCalledOnce();
      expect(earlyListener).toHaveBeenCalledWith({
        src: 'http://example.test/scene.zarr',
        error: fault,
      });
      expect(layer.getDatasetFault()).toEqual({
        src: 'http://example.test/scene.zarr',
        error: fault,
      });

      const lateListener = vi.fn();
      layer.onDatasetFault(lateListener);
      expect(lateListener).toHaveBeenCalledOnce();
      expect(lateListener).toHaveBeenCalledWith({
        src: 'http://example.test/scene.zarr',
        error: fault,
      });
    });

    it('replays a fault latched during load and replaces the loader subscription on switch', async () => {
      const firstLoader = makeSceneLoaderStub();
      const secondLoader = makeSceneLoaderStub();
      const firstFault = new Error('first archive unavailable');
      const secondFault = new Error('second archive unavailable');
      currentSceneLoaderStub = firstLoader;
      loadSceneMock.mockImplementationOnce(async () => {
        firstLoader.emitArchiveFault(firstFault);
        return new THREE.Group();
      });
      const listener = vi.fn();
      const layer = new LuxarLayer(makeOptions());
      layer.onDatasetFault(listener);

      await layer.load('http://example.test/a.zarr');
      expect(listener).toHaveBeenCalledWith({
        src: 'http://example.test/a.zarr',
        error: firstFault,
      });
      expect(layer.getDatasetFault()).toEqual({
        src: 'http://example.test/a.zarr',
        error: firstFault,
      });

      loadSceneMock.mockImplementationOnce(async () => {
        currentSceneLoaderStub = secondLoader;
        return new THREE.Group();
      });
      await layer.load('http://example.test/b.zarr');
      firstLoader.emitArchiveFault(new Error('stale archive unavailable'));
      secondLoader.emitArchiveFault(secondFault);

      expect(listener).toHaveBeenCalledTimes(2);
      expect(listener).toHaveBeenLastCalledWith({
        src: 'http://example.test/b.zarr',
        error: secondFault,
      });
      expect(layer.getDatasetFault()).toEqual({
        src: 'http://example.test/b.zarr',
        error: secondFault,
      });

      loadSceneMock.mockRejectedValueOnce(new Error('dataset unavailable'));
      await expect(layer.load('http://example.test/c.zarr')).rejects.toThrow('dataset unavailable');
      secondLoader.emitArchiveFault(new Error('stale second archive unavailable'));
      expect(listener).toHaveBeenCalledTimes(2);
      expect(layer.getDatasetFault()).toBeNull();

      const thirdLoader = makeSceneLoaderStub();
      currentSceneLoaderStub = thirdLoader;
      await layer.load('http://example.test/d.zarr');
      const thirdFault = new Error('third archive unavailable');
      thirdLoader.emitArchiveFault(thirdFault);

      expect(listener).toHaveBeenCalledTimes(3);
      expect(listener).toHaveBeenLastCalledWith({
        src: 'http://example.test/d.zarr',
        error: thirdFault,
      });
    });

    it('isolates a throwing dataset fault listener during replay', async () => {
      const fault = new Error('archive unavailable');
      loadSceneMock.mockImplementationOnce(async () => {
        sceneLoaderStub.emitArchiveFault(fault);
        return new THREE.Group();
      });
      const layer = new LuxarLayer(makeOptions());
      layer.onDatasetFault(() => {
        throw new Error('listener boom');
      });
      const healthyListener = vi.fn();
      layer.onDatasetFault(healthyListener);

      await expect(layer.load('http://example.test/scene.zarr')).resolves.toBeInstanceOf(
        THREE.Group
      );
      expect(healthyListener).toHaveBeenCalledWith({
        src: 'http://example.test/scene.zarr',
        error: fault,
      });
    });

    it('attaches the root, then resolves dims, then requests the first slice', async () => {
      const layer = new LuxarLayer(makeOptions());
      const root = await layer.load('http://example.test/scene.zarr');

      expect(layer.root).toBe(root);
      expect(root.parent).not.toBeNull();
      // Dims are read off the scene, so attach must precede initFromScene, and
      // the first slice query reads the displayed-dims set it produces.
      expect(initFromScene.mock.invocationCallOrder[0]).toBeGreaterThan(0);
      expect(updateSceneForDimensionsMock.mock.invocationCallOrder[0]).toBeGreaterThan(
        initFromScene.mock.invocationCallOrder[0]
      );
    });

    it('detaches the previous root on a second load', async () => {
      // `loadScene` disposes the previous SceneLoader, so a stale group left
      // attached keeps the host drawing over disposed backing stores.
      const options = makeOptions();
      const first = new THREE.Group();
      const nested = new THREE.Group();
      const oldMesh = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial());
      const disposeGeometry = vi.spyOn(oldMesh.geometry, 'dispose');
      const disposeMaterial = vi.spyOn(oldMesh.material, 'dispose');
      nested.add(oldMesh);
      first.add(nested);
      const second = new THREE.Group();
      const liveMesh = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial());
      second.add(liveMesh);
      loadSceneMock.mockImplementationOnce(async () => first);
      loadSceneMock.mockImplementationOnce(async () => second);

      const layer = new LuxarLayer(options);
      await layer.load('http://example.test/a.zarr');
      await layer.load('http://example.test/b.zarr');

      expect(options.scene.children).toContain(second);
      expect(options.scene.children).not.toContain(first);
      expect(layer.root).toBe(second);
      expect(releaseDepthSortNode).toHaveBeenCalledWith(oldMesh);
      expect(releaseDepthSortNode).not.toHaveBeenCalledWith(liveMesh);
      expect(disposeGeometry).toHaveBeenCalledTimes(1);
      expect(disposeMaterial).not.toHaveBeenCalled();
    });

    it("stops maintaining a detached root's path index, on a switch and on dispose", async () => {
      // The real loader attaches a path index to its root; every member node
      // then holds the index's add/remove listeners until it is detached.
      const first = new THREE.Group();
      const second = new THREE.Group();
      loadSceneMock.mockImplementationOnce(async () => (attachSceneGraphIndex(first), first));
      loadSceneMock.mockImplementationOnce(async () => (attachSceneGraphIndex(second), second));

      const layer = new LuxarLayer(makeOptions());
      await layer.load('http://example.test/a.zarr');
      await layer.load('http://example.test/b.zarr');
      expect(sceneGraphIndexOf(first)).toBeUndefined();
      expect(sceneGraphIndexOf(second)).toBeDefined();

      await layer.dispose();
      expect(sceneGraphIndexOf(second)).toBeUndefined();
    });

    it('detaches the previous root when a dataset switch fails', async () => {
      // The failed switch has already disposed the previous SceneLoader, so
      // retaining its root would expose geometry backed by dead resources.
      const options = makeOptions();
      const first = new THREE.Group();
      const oldMesh = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial());
      const disposeGeometry = vi.spyOn(oldMesh.geometry, 'dispose');
      first.add(oldMesh);
      loadSceneMock.mockImplementationOnce(async () => first);
      loadSceneMock.mockRejectedValueOnce(new Error('dataset unavailable'));

      const layer = new LuxarLayer(options);
      await layer.load('http://example.test/a.zarr');
      await expect(layer.load('http://example.test/b.zarr')).rejects.toThrow('dataset unavailable');

      expect(options.scene.children).not.toContain(first);
      expect(layer.root).toBeNull();
      expect(layer.getBounds()).toBeNull();
      expect(releaseDepthSortNode).toHaveBeenCalledWith(oldMesh);
      expect(disposeGeometry).toHaveBeenCalledTimes(1);
    });

    it('detaches the new root when its first slice fails', async () => {
      const options = makeOptions();
      const first = new THREE.Group();
      const second = new THREE.Group();
      const newMesh = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial());
      const disposeGeometry = vi.spyOn(newMesh.geometry, 'dispose');
      second.add(newMesh);
      loadSceneMock.mockResolvedValueOnce(first).mockResolvedValueOnce(second);
      updateSceneForDimensionsMock
        .mockResolvedValueOnce(undefined)
        .mockRejectedValueOnce(new Error('slice unavailable'));

      const layer = new LuxarLayer(options);
      await layer.load('http://example.test/a.zarr');
      await expect(layer.load('http://example.test/b.zarr')).rejects.toThrow('slice unavailable');

      expect(options.scene.children).not.toContain(first);
      expect(options.scene.children).not.toContain(second);
      expect(layer.root).toBeNull();
      expect(layer.getBounds()).toBeNull();
      expect(releaseDepthSortNode).toHaveBeenCalledWith(newMesh);
      expect(disposeGeometry).toHaveBeenCalledTimes(1);
      expect(warmSceneBlendModePrograms).not.toHaveBeenCalledWith(second);
    });

    it('refuses a concurrent load rather than racing two loaders', async () => {
      // The second load's createLoaderAsync disposes the first's loader
      // mid-flight, and whichever resolves LAST wins the root slot — so the
      // loser can leave a group backed by a disposed loader in the host scene.
      let release!: (g: THREE.Group) => void;
      loadSceneMock.mockImplementationOnce(() => new Promise<THREE.Group>((r) => (release = r)));
      const layer = new LuxarLayer(makeOptions());

      const first = layer.load('http://example.test/a.zarr');
      await expect(layer.load('http://example.test/b.zarr')).rejects.toThrow(/already in progress/);

      release(new THREE.Group());
      await first;
      // The guard clears, so a sequential switch still works.
      await expect(layer.load('http://example.test/b.zarr')).resolves.toBeInstanceOf(THREE.Group);
    });

    it('forwards loaderConfig, and its own depth-sort coordinator, to the loader', async () => {
      const loaderConfig = { noCache: true } as LuxarLayerOptions['loaderConfig'];
      const layer = new LuxarLayer(makeOptions({ loaderConfig }));
      await layer.load('http://example.test/scene.zarr');
      const own = layer as unknown as { sceneLoaders: unknown; depthSort: unknown };
      // Into the layer's OWN loader manager, never the LuxarApp's…
      expect(loadSceneMock).toHaveBeenCalledWith(
        own.sceneLoaders,
        'http://example.test/scene.zarr',
        loaderConfig,
        expect.any(String)
      );
      // …whose loaders' commits report to the layer's coordinator.
      expect(setManagerDepthSort).toHaveBeenCalledWith(own.depthSort);
    });

    it('applies the configured renderOrder through nested and lazy groups', async () => {
      const root = new THREE.Group();
      const sceneGroup = new THREE.Group();
      const lodGroup = new THREE.Group();
      const mesh = new THREE.Mesh();
      mesh.renderOrder = 7;
      lodGroup.add(mesh);
      sceneGroup.add(lodGroup);
      root.add(sceneGroup);
      loadSceneMock.mockResolvedValueOnce(root);
      const layer = new LuxarLayer(makeOptions({ renderOrder: 42 }));
      await layer.load('http://example.test/scene.zarr');

      expect(root.renderOrder).toBe(42);
      expect(sceneGroup.renderOrder).toBe(42);
      expect(lodGroup.renderOrder).toBe(42);
      expect(mesh.renderOrder).toBe(7);

      const lazyPartition = new THREE.Group();
      lodGroup.add(lazyPartition);
      const commit = setRequestRender.mock.calls[0][0] as () => void;
      commit();
      layer.update();
      expect(lazyPartition.renderOrder).toBe(42);
    });

    it('warms reachable blend programs after the first slice commits', async () => {
      const root = new THREE.Group();
      loadSceneMock.mockResolvedValueOnce(root);
      const layer = new LuxarLayer(makeOptions());

      await layer.load('http://example.test/scene.zarr');

      expect(warmSceneBlendModePrograms).toHaveBeenCalledWith(root);
      expect(updateSceneForDimensionsMock.mock.invocationCallOrder[0]).toBeLessThan(
        warmSceneBlendModePrograms.mock.invocationCallOrder[0]
      );
    });

    it('does not arm blend warm-up when disposal starts during the first slice', async () => {
      const root = new THREE.Group();
      loadSceneMock.mockResolvedValueOnce(root);
      let releaseSlice!: () => void;
      updateSceneForDimensionsMock.mockImplementationOnce(
        () => new Promise<void>((resolve) => (releaseSlice = resolve))
      );
      const layer = new LuxarLayer(makeOptions());

      const loading = layer.load('http://example.test/scene.zarr');
      while (!releaseSlice) await Promise.resolve();
      const disposing = layer.dispose();
      releaseSlice();
      await Promise.all([loading, disposing]);

      expect(configureBlendModeProgramWarmup).toHaveBeenCalledTimes(1);
      expect(configureBlendModeProgramWarmup).toHaveBeenCalledWith({
        enabled: false,
        renderer: null,
        camera: null,
        targetScene: null,
      });
      expect(warmSceneBlendModePrograms).not.toHaveBeenCalled();
    });

    it('waits for and cleans up a load before tearing down globals', async () => {
      const options = makeOptions();
      let release: (g: THREE.Group) => void = () => {};
      let finishLoaderCleanup: () => void = () => {};
      loadSceneMock.mockImplementation(() => new Promise((r) => (release = r as typeof release)));
      destroyLoaderAsync.mockImplementationOnce(
        () => new Promise<void>((resolve) => (finishLoaderCleanup = resolve))
      );

      const layer = new LuxarLayer(options);
      const pending = layer.load('http://example.test/scene.zarr');
      const disposing = layer.dispose();
      await Promise.resolve();
      expect(destroyAllAsync).not.toHaveBeenCalled();
      expect(disposeMaterials).not.toHaveBeenCalled();

      const abandonedRoot = new THREE.Group();
      const abandonedMesh = new THREE.Mesh(
        new THREE.BufferGeometry(),
        new THREE.MeshBasicMaterial()
      );
      const disposeGeometry = vi.spyOn(abandonedMesh.geometry, 'dispose');
      abandonedRoot.add(abandonedMesh);
      release(abandonedRoot);
      await Promise.resolve();
      await Promise.resolve();
      expect(destroyLoaderAsync).toHaveBeenCalledWith('default');
      expect(disposeMaterials).not.toHaveBeenCalled();

      finishLoaderCleanup();
      await Promise.all([pending, disposing]);

      expect(options.scene.children).toHaveLength(0);
      expect(releaseDepthSortNode).toHaveBeenCalledWith(abandonedMesh);
      expect(disposeGeometry).toHaveBeenCalledTimes(1);
      expect(destroyLoaderAsync.mock.invocationCallOrder[0]).toBeLessThan(
        disposeMaterials.mock.invocationCallOrder[0]
      );
    });
  });

  describe('update', () => {
    it('is a no-op before load', () => {
      new LuxarLayer(makeOptions()).update();
      expect(evaluateDepthSortPerFrame).not.toHaveBeenCalled();
    });

    it('sorts before evaluating LOD once loaded', async () => {
      const layer = new LuxarLayer(makeOptions());
      await layer.load('http://example.test/scene.zarr');
      layer.update();

      // A LOD swap can invalidate the cross-node order sorting just assigned,
      // so sorting has to run first.
      expect(evaluateDepthSortPerFrame.mock.invocationCallOrder[0]).toBeLessThan(
        (sceneLoaderStub.lodGroupRegistry.evaluatePerFrame as ReturnType<typeof vi.fn>).mock
          .invocationCallOrder[0]
      );
    });

    it('measures projected density after the LOD selector, on the layer root', async () => {
      const evaluate = vi.spyOn(ProjectedDensityTracker.prototype, 'evaluate');
      const root = new THREE.Group();
      loadSceneMock.mockResolvedValueOnce(root);
      const layer = new LuxarLayer(makeOptions());
      await layer.load('http://example.test/scene.zarr');
      evaluate.mockClear();

      layer.update();

      expect(evaluate).toHaveBeenCalledTimes(1);
      // The guard measures the levels this frame shows, so it runs after the
      // selector has swapped them.
      expect(evaluate.mock.invocationCallOrder[0]).toBeGreaterThan(
        (
          sceneLoaderStub.lodGroupRegistry.evaluatePerFrame as ReturnType<typeof vi.fn>
        ).mock.invocationCallOrder.at(-1)!
      );
      evaluate.mockRestore();
    });

    it('only re-stamps render order after a geometry commit', async () => {
      const root = new THREE.Group();
      const traverse = vi.spyOn(root, 'traverse');
      loadSceneMock.mockResolvedValueOnce(root);
      // The density tracker walks the root every frame by design; this test is
      // about the render-order stamp, so the guard stays out of it.
      const layer = new LuxarLayer(makeOptions({ densityGuard: false }));
      await layer.load('http://example.test/scene.zarr');
      traverse.mockClear();

      layer.update();
      expect(traverse).not.toHaveBeenCalled();

      const lazyGroup = new THREE.Group();
      root.add(lazyGroup);
      const commit = setRequestRender.mock.calls[0][0] as () => void;
      commit();
      layer.update();
      expect(traverse).toHaveBeenCalledTimes(1);
      expect(lazyGroup.renderOrder).toBe(10);

      traverse.mockClear();
      layer.update();
      expect(traverse).not.toHaveBeenCalled();
    });

    it('is a no-op after dispose', async () => {
      const layer = new LuxarLayer(makeOptions());
      await layer.load('http://example.test/scene.zarr');
      await layer.dispose();
      vi.clearAllMocks();

      layer.update();
      expect(evaluateDepthSortPerFrame).not.toHaveBeenCalled();
    });

    it('asks an on-demand host for the next frame while a fade or cull flip is in motion', async () => {
      // A LOD fade steps one opacity increment per evaluation and reports it
      // only through takeDrawnStateChanged(); a host that renders on demand
      // never runs the next step unless the layer asks for another frame.
      const requestRender = vi.fn();
      const registry = sceneLoaderStub.lodGroupRegistry;
      const layer = new LuxarLayer(makeOptions({ requestRender }));
      await layer.load('http://example.test/scene.zarr');
      requestRender.mockClear();

      registry.takeDrawnStateChanged.mockReturnValueOnce(true);
      expect(layer.update()).toBe(true);
      expect(registry.takeDrawnStateChanged).toHaveBeenCalledTimes(1);
      expect(requestRender).toHaveBeenCalledTimes(1);

      registry.evaluatePerFrame.mockReturnValueOnce({ levelChanged: false, cullChanged: true });
      expect(layer.update()).toBe(true);
      expect(requestRender).toHaveBeenCalledTimes(2);

      evaluateDepthSortPerFrame.mockReturnValueOnce(true);
      expect(layer.update()).toBe(true);
      expect(requestRender).toHaveBeenCalledTimes(3);
    });

    it('requests nothing on a settled frame', async () => {
      const requestRender = vi.fn();
      const layer = new LuxarLayer(makeOptions({ requestRender }));
      await layer.load('http://example.test/scene.zarr');
      requestRender.mockClear();

      expect(layer.update()).toBe(false);
      expect(requestRender).not.toHaveBeenCalled();
    });

    it('applies standalone prefix energy after a commit and requests the changed frame', async () => {
      let opacity = 1;
      const material = Object.assign(new THREE.MeshBasicMaterial(), {
        getOpacity(): number {
          return opacity;
        },
        updateOpacity(value: number) {
          opacity = value;
        },
      });
      material.userData.blendingMode = 'additive';
      const mesh = new THREE.Mesh(new THREE.BufferGeometry(), material);
      const loader = { committedEnergyFraction: 0.5 };
      mesh.userData.loader = loader;
      stampLadderComplete(mesh.userData);
      mesh.userData._layerMaterialCloned = true;
      const root = new THREE.Group();
      root.add(mesh);
      loadSceneMock.mockResolvedValueOnce(root);
      const requestRender = vi.fn();
      const layer = new LuxarLayer(makeOptions({ densityGuard: false, requestRender }));
      await layer.load('http://example.test/scene.zarr');
      requestRender.mockClear();

      expect(layer.update()).toBe(true);
      expect(opacity).toBe(2);
      expect(requestRender).toHaveBeenCalledTimes(1);
      expect(layer.update()).toBe(false);
      loader.committedEnergyFraction = 1;
      stampLadderComplete(mesh.userData);
      expect(layer.update()).toBe(true);
      expect(opacity).toBe(1);
    });
  });

  describe('nD navigation', () => {
    it('finds a dimension by name, case-insensitively', () => {
      const layer = new LuxarLayer(makeOptions());
      expect(layer.findDimension('TIME')).toBe(3);
      expect(layer.findDimension('nope')).toBeNull();
    });

    it('coalesces updates issued while one is in flight', async () => {
      // Every call to the loader parks a resolver here, so the test can
      // release passes one at a time regardless of when the drain loop issues
      // the next one.
      const passes: Array<() => void> = [];
      updateSceneForDimensionsMock.mockImplementation(
        () => new Promise<void>((resolve) => passes.push(resolve))
      );
      const releaseNextPass = async () => {
        // Wait for the pass to have been issued, then let it commit.
        while (passes.length === 0) await Promise.resolve();
        passes.shift()!();
        await Promise.resolve();
      };

      const layer = new LuxarLayer(makeOptions());
      const loaded = layer.load('http://example.test/scene.zarr');
      await releaseNextPass();
      await loaded;
      updateSceneForDimensionsMock.mockClear();

      // Three scrub steps, the latter two landing while the first is still in
      // flight.
      const first = layer.setDimensionValue(3, 1);
      const second = layer.setDimensionValue(3, 2);
      const third = layer.setDimensionValue(3, 3);
      expect(updateSceneForDimensionsMock).toHaveBeenCalledTimes(1);

      await releaseNextPass();
      await first;

      await releaseNextPass();
      await Promise.all([second, third]);

      // One pass for the in-flight value, one for the coalesced latest —
      // NOT one per call.
      expect(updateSceneForDimensionsMock).toHaveBeenCalledTimes(2);
      // Every requested value still reached the dims manager, so the final
      // position is correct even though intermediate slices were skipped.
      expect(setDimensionValueMock).toHaveBeenCalledWith(3, 3);
    });

    it('prefetches a predicted value without moving the view', async () => {
      const layer = new LuxarLayer(makeOptions());
      await layer.load('http://example.test/scene.zarr');
      updateSceneForDimensionsMock.mockClear();

      layer.prefetchDimensionValue(3, 7, 12);

      expect(prefetchSceneForDimensionsMock).toHaveBeenCalledWith(
        expect.anything(),
        expect.objectContaining({ currentStep: [0, 0, 0, 7] }),
        expect.anything(),
        'default',
        { budgetMs: 12 }
      );
      expect(updateSceneForDimensionsMock).not.toHaveBeenCalled();
    });

    it('clamps and snaps prefetches to the same discrete value as foreground updates', async () => {
      const metadata: DimensionMetadata[] = [
        { name: 'x', unit: '', scale: 1 },
        { name: 'y', unit: '', scale: 1 },
        { name: 'z', unit: '', scale: 1 },
        {
          name: 'time',
          unit: 'frame',
          scale: 1,
          discrete: true,
          step: 5,
          range: [1, 12],
        },
      ];
      getDimsMock.mockReturnValue({ ...dimsState, metadata });
      getDimensionRangesMock.mockReturnValue([
        [0, 0],
        [0, 0],
        [0, 0],
        [1, 12],
      ]);
      const layer = new LuxarLayer(makeOptions());
      await layer.load('http://example.test/scene.zarr');

      layer.prefetchDimensionValue(3, 16);

      expect(prefetchSceneForDimensionsMock).toHaveBeenCalledWith(
        expect.anything(),
        expect.objectContaining({ currentStep: [0, 0, 0, 11] }),
        expect.anything(),
        'default',
        { budgetMs: 16 }
      );
    });

    it('does not strand a later update when dimension metadata is absent', async () => {
      const layer = new LuxarLayer(makeOptions());
      await layer.load('http://example.test/scene.zarr');
      getDimsMock.mockReturnValue(null);

      await layer.setDimensionValue(3, 1);
      await expect(layer.setDimensionValue(3, 2)).resolves.toBeUndefined();
    });

    it('settles callers and the drain when a slice update rejects', async () => {
      const layer = new LuxarLayer(makeOptions());
      await layer.load('http://example.test/scene.zarr');
      updateSceneForDimensionsMock.mockRejectedValueOnce(new Error('slice fetch failed'));

      const update = layer.setDimensionValue(3, 1);

      await expect(update).resolves.toBeUndefined();
      await expect(layer.awaitDimensionUpdate()).resolves.toBeUndefined();
      await expect(layer.setDimensionValue(3, 2)).resolves.toBeUndefined();
    });

    it('deep-clones metadata and ranges returned to the host', async () => {
      const categories = ['a', 'b'];
      const range: [number, number] = [1, 12];
      const metadata: DimensionMetadata[] = [
        { name: 'time', unit: 'frame', scale: 1, range, categories },
      ];
      const ranges: Array<[number, number]> = [[1, 12]];
      getDimensionMetadataMock.mockReturnValue(metadata);
      getDimensionRangesMock.mockReturnValue(ranges);
      const layer = new LuxarLayer(makeOptions());

      const exposed = layer.getDimensions()!;
      exposed.metadata[0].range![0] = 99;
      exposed.metadata[0].categories![0] = 'changed';
      exposed.ranges[0][0] = 99;

      expect(range).toEqual([1, 12]);
      expect(categories).toEqual(['a', 'b']);
      expect(ranges).toEqual([[1, 12]]);
    });
  });

  describe('context restoration', () => {
    it('backs off the GPU budget and clears stale warm-up programs on context loss', () => {
      const requestRender = vi.fn();
      const layer = new LuxarLayer(makeOptions({ requestRender }));

      layer.handleContextLost();

      expect(clearBlendModeProgramWarmup).toHaveBeenCalledTimes(1);
      expect(reduceGpuByteBudgetForContextLoss).toHaveBeenCalledTimes(1);
      expect(requestRender).not.toHaveBeenCalled();
    });

    it('rebuilds layer-owned materials, geometry, registrations, and camera uniforms', async () => {
      const requestRender = vi.fn();
      const attribute = new THREE.BufferAttribute(new Float32Array([0, 0, 0]), 3);
      const mesh = new THREE.Mesh(new THREE.BufferGeometry().setAttribute('position', attribute));
      const root = new THREE.Group();
      root.add(mesh);
      loadSceneMock.mockResolvedValueOnce(root);
      const layer = new LuxarLayer(makeOptions({ requestRender }));
      await layer.load('http://example.test/scene.zarr');
      updateCameraParams.mockClear();
      configureBlendModeProgramWarmup.mockClear();
      warmSceneBlendModePrograms.mockClear();
      isEnvironmentReady.mockReturnValue(true);

      const versionBefore = attribute.version;
      layer.handleContextRestored();

      expect(rebuildMaterials).toHaveBeenCalledTimes(1);
      expect(rebuildEnvironment).toHaveBeenCalledTimes(1);
      expect(attribute.version).toBeGreaterThan(versionBefore);
      expect(sceneLoaderStub.nodeFactory.rebuildAfterContextRestore).toHaveBeenCalledWith(root);
      expect(rebuildMaterials.mock.invocationCallOrder[0]).toBeLessThan(
        sceneLoaderStub.nodeFactory.rebuildAfterContextRestore.mock.invocationCallOrder[0]
      );
      expect(updateCameraParams).toHaveBeenCalledTimes(1);
      expect(configureBlendModeProgramWarmup).toHaveBeenCalledTimes(1);
      expect(warmSceneBlendModePrograms).toHaveBeenCalledWith(root);
      expect(requestRender).toHaveBeenCalled();
    });
  });

  describe('alignTo', () => {
    it('places the root without disturbing the host scene', async () => {
      const layer = new LuxarLayer(makeOptions());
      const root = await layer.load('http://example.test/scene.zarr');

      const m = new THREE.Matrix4().makeTranslation(1, 2, 3);
      layer.alignTo(m);

      expect(root.matrixAutoUpdate).toBe(false);
      expect(root.matrix.elements).toEqual(m.elements);
    });

    it('applies a placement declared before the scene finished loading', async () => {
      // A host derives its matrix from its own metadata, which resolves on a
      // schedule unrelated to the scene fetch. Dropping the earlier of the two
      // would leave the layer in the wrong place with nothing thrown.
      const layer = new LuxarLayer(makeOptions());
      const m = new THREE.Matrix4().makeTranslation(1, 2, 3);

      layer.alignTo(m);
      const root = await layer.load('http://example.test/scene.zarr');

      expect(root.matrixAutoUpdate).toBe(false);
      expect(root.matrix.elements).toEqual(m.elements);
    });

    it('does not alias the caller’s matrix', async () => {
      const layer = new LuxarLayer(makeOptions());
      const m = new THREE.Matrix4().makeTranslation(1, 2, 3);

      layer.alignTo(m);
      m.makeTranslation(9, 9, 9); // caller reuses its scratch matrix

      const root = await layer.load('http://example.test/scene.zarr');
      expect(root.matrix.elements).toEqual(new THREE.Matrix4().makeTranslation(1, 2, 3).elements);
    });
  });

  describe('resize', () => {
    it('reports the ortho flag, and no frustum height', () => {
      // The ortho path used to feed a frustum height in place of a FOV; both
      // are now read in shader from the projection matrix, so only the flag
      // (lines branch on it in their fragment stages) is pushed.
      const camera = new THREE.OrthographicCamera(-2, 2, 1.5, -1.5, 0.1, 100);
      const layer = new LuxarLayer(makeOptions({ getCamera: () => camera }));
      updateCameraParams.mockClear();

      layer.resize();

      expect(updateCameraParams).toHaveBeenCalledWith(
        expect.objectContaining({ x: 1600, y: 1200 }),
        undefined,
        2
      );
      // No camera kind: the ortho test is read in shader from the matrix.
      expect(updateCameraParams.mock.calls[0]).toHaveLength(3);
    });

    it('pushes only finite state for a camera that is neither perspective nor ortho', () => {
      // A host may draw with a plain THREE.Camera carrying its own projection
      // matrix (an XR eye, a custom off-axis frustum). The fov-based push used
      // to fall back to a default FOV for it, and a degenerate fallback
      // (tan(0)) made point sizes infinite. Now nothing projection-shaped is
      // pushed: feed the real push into every geometry material and require
      // every numeric uniform to stay finite.
      const camera = new THREE.Camera();
      camera.projectionMatrix.makePerspective(-0.1, 0.1, 0.075, -0.075, 0.1, 100);
      camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
      const layer = new LuxarLayer(makeOptions({ getCamera: () => camera }));
      updateCameraParams.mockClear();

      layer.resize();

      expect(updateCameraParams).toHaveBeenCalledTimes(1);
      const [resolution, nearCull, pixelRatio] = updateCameraParams.mock.calls[0] as [
        THREE.Vector2,
        number | undefined,
        number,
      ];
      expect(Number.isFinite(resolution.x) && Number.isFinite(resolution.y)).toBe(true);
      expect(resolution.y).toBeGreaterThan(0);
      expect(Number.isFinite(pixelRatio)).toBe(true);

      const materials = [
        new PointMaterial(),
        new LineMaterial({ primitive: 'screen-space' }),
        new LineMaterial({ primitive: 'capsule' }),
        new GSplatMaterial(),
        new MeshMaterial(),
      ];
      for (const material of materials) {
        material.updateCameraParams(resolution, nearCull, pixelRatio);
        for (const [name, u] of Object.entries(material.uniforms)) {
          const v: unknown = u.value;
          const values =
            typeof v === 'number'
              ? [v]
              : v instanceof THREE.Vector2 ||
                  v instanceof THREE.Vector3 ||
                  v instanceof THREE.Vector4
                ? v.toArray()
                : [];
          for (const x of values) {
            expect(Number.isFinite(x), `${material.constructor.name}.${name}`).toBe(true);
          }
        }
        material.dispose();
      }
    });

    it('includes host supersampling in the framebuffer scale', () => {
      const layer = new LuxarLayer(
        makeOptions({
          renderer: {
            isWebGLRenderer: true,
            getDrawingBufferSize: (v: THREE.Vector2) => v.set(2400, 1800),
            getPixelRatio: () => 2,
          } as unknown as LuxarLayerOptions['renderer'],
          getViewportSize: () => ({ width: 800, height: 600 }),
        })
      );
      updateCameraParams.mockClear();

      layer.resize();

      expect(updateCameraParams).toHaveBeenCalledWith(expect.any(THREE.Vector2), undefined, 3);
    });

    it('is a no-op after dispose', async () => {
      const layer = new LuxarLayer(makeOptions());
      await layer.dispose();
      updateCameraParams.mockClear();
      layer.resize();
      expect(updateCameraParams).not.toHaveBeenCalled();
    });
  });

  describe('visibility and bounds', () => {
    it('hides via the root flag rather than detaching', async () => {
      // Detaching would drop caches and in-flight streams; keeping the root
      // attached lets lazy LOD loading resume after re-showing.
      const options = makeOptions();
      const layer = new LuxarLayer(options);
      const root = await layer.load('http://example.test/scene.zarr');

      layer.setVisible(false);
      expect(root.visible).toBe(false);
      expect(layer.isVisible()).toBe(false);
      expect(options.scene.children).toContain(root);

      layer.setVisible(true);
      expect(layer.isVisible()).toBe(true);
    });

    it('reports not-visible and null bounds before load', () => {
      const layer = new LuxarLayer(makeOptions());
      expect(layer.isVisible()).toBe(false);
      expect(layer.getBounds()).toBeNull();
    });

    it('preserves a hidden state across initial load and dataset switches', async () => {
      const first = new THREE.Group();
      const second = new THREE.Group();
      loadSceneMock.mockResolvedValueOnce(first).mockResolvedValueOnce(second);
      const layer = new LuxarLayer(makeOptions());

      layer.setVisible(false);
      await layer.load('http://example.test/a.zarr');
      await layer.load('http://example.test/b.zarr');

      expect(first.visible).toBe(false);
      expect(second.visible).toBe(false);
      expect(layer.isVisible()).toBe(false);
    });

    it('measures world bounds from the loaded root', async () => {
      const mesh = new THREE.Mesh(new THREE.BoxGeometry(2, 2, 2));
      loadSceneMock.mockImplementation(async () => {
        const g = new THREE.Group();
        g.add(mesh);
        return g;
      });
      const layer = new LuxarLayer(makeOptions());
      await layer.load('http://example.test/scene.zarr');

      const box = layer.getBounds();
      expect(box).not.toBeNull();
      expect(box!.min.x).toBeCloseTo(-1);
      expect(box!.max.x).toBeCloseTo(1);
    });
  });

  describe('requestRender wiring', () => {
    it('reaches the loader manager and the registry', () => {
      const requestRender = vi.fn();
      new LuxarLayer(makeOptions({ requestRender }));

      const loaderCommit = setRequestRender.mock.calls[0][0] as () => void;
      loaderCommit();
      expect(requestRender).toHaveBeenCalledTimes(1);

      // A commit that repaints goes through the registry's own callback, so it
      // has to be threaded too — not just handed to the manager.
      const factory = setLODGroupRegistryFactory.mock.calls[0][0] as (o: unknown) => {
        deps: { requestRender: () => void };
      };
      factory({ currentViewVersion: 1 }).deps.requestRender();
      expect(requestRender).toHaveBeenCalledTimes(2);
    });

    it('still tracks geometry commits when the host renders continuously', () => {
      new LuxarLayer(makeOptions());
      expect(setRequestRender).toHaveBeenCalledWith(expect.any(Function));
    });
  });

  describe('awaitDimensionUpdate', () => {
    it('resolves immediately when nothing is in flight', async () => {
      const layer = new LuxarLayer(makeOptions());
      await expect(layer.awaitDimensionUpdate()).resolves.toBeUndefined();
    });

    it('waits for an in-flight slice update to settle', async () => {
      const layer = new LuxarLayer(makeOptions());
      await layer.load('http://example.test/scene.zarr'); // resolves via the default mock

      // Only now make the next slice update block, so the load itself is not
      // the thing being awaited.
      let release!: () => void;
      updateSceneForDimensionsMock.mockImplementation(
        () => new Promise<void>((r) => (release = r))
      );
      void layer.setDimensionValue(3, 5);

      let settled = false;
      const waiter = layer.awaitDimensionUpdate().then(() => {
        settled = true;
      });
      await Promise.resolve();
      expect(settled).toBe(false);

      release();
      await waiter;
      expect(settled).toBe(true);
    });
  });

  describe('setExposure', () => {
    /** A stand-in for a Luxar geometry material: `uOpacity` plus the updaters. */
    function splatMesh(authored: number): THREE.Mesh {
      const mat = Object.assign(new THREE.Material(), {
        uniforms: { uOpacity: { value: authored } },
        updateOpacity(v: number) {
          this.uniforms.uOpacity.value = v;
        },
        getOpacity() {
          return this.uniforms.uOpacity.value;
        },
        updateIntensity() {},
        updateOffset() {},
        updateGamma() {},
      });
      return new THREE.Mesh(new THREE.BufferGeometry(), mat as unknown as THREE.Material);
    }
    const opacityOf = (m: THREE.Mesh) =>
      (m.material as unknown as { uniforms: { uOpacity: { value: number } } }).uniforms.uOpacity
        .value;

    it('scales the authored opacity', async () => {
      const mesh = splatMesh(0.2);
      loadSceneMock.mockImplementation(async () => {
        const g = new THREE.Group();
        g.add(mesh);
        return g;
      });
      const layer = new LuxarLayer(makeOptions());
      await layer.load('http://example.test/scene.zarr');

      layer.setExposure(2);
      expect(opacityOf(mesh)).toBeCloseTo(0.4);
      expect(layer.getExposure()).toBe(2);
    });

    it('applies exposure to an opaque mesh through its opacity uniform', async () => {
      const mesh = splatMesh(1);
      const material = mesh.material as unknown as {
        getBlendingMode: () => string;
        updateOpacity: (value: number) => void;
      };
      material.getBlendingMode = () => 'opaque';
      const updateOpacity = vi.spyOn(material, 'updateOpacity');
      loadSceneMock.mockImplementation(async () => {
        const root = new THREE.Group();
        root.add(mesh);
        return root;
      });
      const layer = new LuxarLayer(makeOptions());
      await layer.load('http://example.test/scene.zarr');

      layer.setExposure(0.4);

      expect(updateOpacity).toHaveBeenCalledOnce();
      expect(updateOpacity).toHaveBeenCalledWith(0.4);
      expect(opacityOf(mesh)).toBeCloseTo(0.4);
    });

    it('composes against the authored value rather than compounding', async () => {
      // A slider emits a stream of values; scaling the LIVE opacity each time
      // would make the result depend on the drag path, not the final position.
      const mesh = splatMesh(0.2);
      loadSceneMock.mockImplementation(async () => {
        const g = new THREE.Group();
        g.add(mesh);
        return g;
      });
      const layer = new LuxarLayer(makeOptions());
      await layer.load('http://example.test/scene.zarr');

      layer.setExposure(2);
      layer.setExposure(3);
      layer.setExposure(0.5);
      expect(opacityOf(mesh)).toBeCloseTo(0.1);

      layer.setExposure(1);
      expect(opacityOf(mesh)).toBeCloseTo(0.2); // back to authored
    });

    it('applies the exposure to geometry that streams in later', async () => {
      // LOD swaps and chunk commits mint materials after the slider moved; those
      // would otherwise render at the authored exposure next to adjusted ones.
      const present = splatMesh(0.2);
      const root = new THREE.Group();
      root.add(present);
      loadSceneMock.mockImplementation(async () => root);
      const layer = new LuxarLayer(makeOptions());
      await layer.load('http://example.test/scene.zarr');

      layer.setExposure(0.5);
      const late = splatMesh(0.2);
      root.add(late);
      expect(opacityOf(late)).toBeCloseTo(0.2); // not yet seen

      layer.update();
      expect(opacityOf(late)).toBeCloseTo(0.1);
      expect(opacityOf(present)).toBeCloseTo(0.1);
    });

    it('takes the authored base from the fade snapshot, not a mid-fade uniform', async () => {
      // During a cross-fade `uOpacity` is `_lodFadeBase * product`. A material
      // first seen mid-fade would cache that fraction as its authored value —
      // permanently — and every later exposure would compound the dimming.
      // Likely rather than exotic: update() re-asserts exposure on nodes the
      // moment they commit, which is exactly when they begin fading in.
      const mesh = splatMesh(0.05); // live uniform: mid-fade
      mesh.userData._lodFadeBase = 0.2; // what it was authored with
      loadSceneMock.mockImplementation(async () => {
        const g = new THREE.Group();
        g.add(mesh);
        return g;
      });
      const layer = new LuxarLayer(makeOptions());
      await layer.load('http://example.test/scene.zarr');

      layer.setExposure(2);
      expect(mesh.userData._lodFadeBase).toBeCloseTo(0.4); // 2 x authored 0.2
    });

    it('rebases an in-flight LOD fade instead of writing the uniform', async () => {
      // lod-fade.ts recomputes `_lodFadeBase x product` every frame, so a direct
      // write here is clobbered on the next fade frame and the edit lost.
      const mesh = splatMesh(0.2);
      mesh.userData._lodFadeBase = 0.2;
      loadSceneMock.mockImplementation(async () => {
        const g = new THREE.Group();
        g.add(mesh);
        return g;
      });
      const layer = new LuxarLayer(makeOptions());
      await layer.load('http://example.test/scene.zarr');

      layer.setExposure(0.5);
      expect(mesh.userData._lodFadeBase).toBeCloseTo(0.1);
      expect(opacityOf(mesh)).toBeCloseTo(0.2); // uniform left to the fade
    });

    it('reaches the drawn opacity of a density-thinned node that is no LOD child', async () => {
      // A thinned sum-projected node holds `_lodFadeBase` (its compensation
      // is `base / keep`), but nothing recomposes it per frame the way the LOD
      // registry does for its children: the guard re-applies only when keep
      // steps. A rebase that left the uniform alone was therefore invisible.
      const mesh = splatMesh(0.2);
      const mat = mesh.material as unknown as { uniforms: Record<string, { value: number }> };
      mat.uniforms.uDensityDrop = { value: 0 };
      mat.uniforms.uDensityAlphaExp = { value: 1 };
      (mesh.material as THREE.Material).userData.blendingMode = 'additive';
      mesh.userData._layerMaterialCloned = true;
      const guard = new DensityGuard();
      guard.configure({
        config: () => ({
          capElementsPerPixel: 4,
          minKeepFraction: 1 / 64,
          enterRatio: 1.5,
          leaveRatio: 0.75,
        }),
        energyComp: () => false,
      });
      const rec = {
        path: 'n',
        areaPx: 1000,
        elements: 8000,
        elementsPerPixel: 8,
        onScreen: true,
        frame: 1,
        keep: 1,
        blendable: true,
      };
      guard.observe(mesh, rec);
      expect(opacityOf(mesh)).toBeCloseTo(0.4); // 0.2 / keep 1/2
      loadSceneMock.mockImplementation(async () => {
        const g = new THREE.Group();
        g.add(mesh);
        return g;
      });
      const layer = new LuxarLayer(makeOptions());
      await layer.load('http://example.test/scene.zarr');

      layer.setExposure(0.5);
      guard.observe(mesh, { ...rec, frame: 2 }); // same density: keep holds
      expect(opacityOf(mesh)).toBeCloseTo(0.2); // 0.1 / keep 1/2
    });

    it('preserves authored opacity when an LOD fade clones an exposed material', async () => {
      const mesh = new THREE.Mesh(new THREE.BufferGeometry(), new GSplatMaterial({ opacity: 0.2 }));
      loadSceneMock.mockImplementation(async () => new THREE.Group().add(mesh));
      const layer = new LuxarLayer(makeOptions());
      await layer.load('http://example.test/scene.zarr');

      layer.setExposure(2);
      applyLodFade(mesh, 0.5, false);
      expect(mesh.userData._lodFadeBase).toBeCloseTo(0.4);
      expect(opacityOf(mesh)).toBeCloseTo(0.2);

      layer.setExposure(3);
      expect(mesh.userData._lodFadeBase).toBeCloseTo(0.6);
      expect(opacityOf(mesh)).toBeCloseTo(0.3);

      layer.setExposure(1);
      expect(mesh.userData._lodFadeBase).toBeCloseTo(0.2);
      expect(opacityOf(mesh)).toBeCloseTo(0.1);
    });

    it('is a no-op before load', () => {
      const layer = new LuxarLayer(makeOptions());
      expect(() => layer.setExposure(0.5)).not.toThrow();
      expect(layer.getExposure()).toBe(0.5);
    });
  });

  describe('setGain', () => {
    type Uniforms = Record<string, { value: number }>;
    /** A stand-in Luxar material with the colour gain/offset pair and opacity. */
    function colorMesh(intensity: number, offset: number, opacity = 0.2): THREE.Mesh {
      const mat = new THREE.ShaderMaterial({
        uniforms: {
          uOpacity: { value: opacity },
          uIntensity: { value: intensity },
          uOffset: { value: offset },
        },
      });
      Object.assign(mat, {
        updateOpacity: (v: number) => (mat.uniforms.uOpacity.value = v),
        getOpacity: () => mat.uniforms.uOpacity.value as number,
        updateIntensity: (v: number) => (mat.uniforms.uIntensity.value = v),
        updateOffset: (v: number) => (mat.uniforms.uOffset.value = v),
        updateGamma: () => {},
      });
      return new THREE.Mesh(new THREE.BufferGeometry(), mat);
    }
    const u = (m: THREE.Mesh) => (m.material as unknown as { uniforms: Uniforms }).uniforms;
    async function loaded(root: THREE.Group): Promise<LuxarLayer> {
      loadSceneMock.mockImplementation(async () => root);
      const layer = new LuxarLayer(makeOptions());
      await layer.load('http://example.test/scene.zarr');
      return layer;
    }

    it('scales intensity and offset but never opacity', async () => {
      const mesh = new THREE.Mesh(
        new THREE.BufferGeometry(),
        new GSplatMaterial({ intensity: 0.8, offset: -0.2, opacity: 0.2 })
      );
      const layer = await loaded(new THREE.Group().add(mesh));

      layer.setGain(3);
      expect(u(mesh).uIntensity.value).toBeCloseTo(2.4);
      expect(u(mesh).uOffset.value).toBeCloseTo(-0.6);
      expect(u(mesh).uOpacity.value).toBeCloseTo(0.2); // optical depth untouched
      expect(layer.getGain()).toBe(3);
    });

    it('enables the colour gain path for a default-authored material', async () => {
      const material = new GSplatMaterial();
      const layer = await loaded(
        new THREE.Group().add(new THREE.Mesh(new THREE.BufferGeometry(), material))
      );
      expect(material.defines.LUXAR_NO_GOG).toBeDefined();

      layer.setGain(2);
      expect(material.uniforms.uIntensity.value).toBe(2);
      expect(material.defines.LUXAR_NO_GOG).toBeUndefined();

      layer.setGain(1);
      expect(material.uniforms.uIntensity.value).toBe(1);
      expect(material.defines.LUXAR_NO_GOG).toBeDefined();
    });

    it('composes against the authored values rather than compounding', async () => {
      const mesh = colorMesh(0.8, -0.2);
      const layer = await loaded(new THREE.Group().add(mesh));

      layer.setGain(2);
      layer.setGain(4);
      layer.setGain(0.5);
      expect(u(mesh).uIntensity.value).toBeCloseTo(0.4);

      layer.setGain(1);
      expect(u(mesh).uIntensity.value).toBeCloseTo(0.8);
      expect(u(mesh).uOffset.value).toBeCloseTo(-0.2);
    });

    it('applies the gain to geometry that streams in later', async () => {
      const root = new THREE.Group().add(colorMesh(1, 0));
      const layer = await loaded(root);

      layer.setGain(2);
      const late = colorMesh(1, 0);
      root.add(late);
      expect(u(late).uIntensity.value).toBeCloseTo(1); // not yet seen

      layer.update();
      expect(u(late).uIntensity.value).toBeCloseTo(2);
    });

    it('does not double-apply to a material cloned after the gain', async () => {
      for (const Material of [
        GSplatMaterial,
        PointMaterial,
        LineMaterial,
        MeshMaterial,
        GSplatTSLMaterial,
        PointTSLMaterial,
        LineTSLMaterial,
        MeshTSLMaterial,
      ]) {
        const mesh = new THREE.Mesh(
          new THREE.BufferGeometry(),
          new Material({ intensity: 0.5, offset: -0.1, opacity: 0.2 })
        );
        const layer = await loaded(new THREE.Group().add(mesh));
        layer.setGain(2);
        applyLodFade(mesh, 0.5, false);
        const clone = mesh.material as InstanceType<typeof Material>;
        layer.update();
        expect(clone.uniforms.uIntensity.value).toBeCloseTo(1);
        expect(clone.uniforms.uOffset.value).toBeCloseTo(-0.2);
        layer.setGain(1);
        expect(clone.uniforms.uIntensity.value).toBeCloseTo(0.5);
        expect(clone.uniforms.uOffset.value).toBeCloseTo(-0.1);
      }
    });

    it('leaves a material without a uIntensity uniform alone', async () => {
      const updateIntensity = vi.fn();
      const mat = Object.assign(new THREE.Material(), {
        updateIntensity,
        updateOffset: vi.fn(),
        updateGamma() {},
        updateOpacity() {},
      });
      const mesh = new THREE.Mesh(new THREE.BufferGeometry(), mat as unknown as THREE.Material);
      const layer = await loaded(new THREE.Group().add(mesh));

      layer.setGain(2);
      expect(updateIntensity).not.toHaveBeenCalled();
    });

    it('is a no-op before load', () => {
      const layer = new LuxarLayer(makeOptions());
      expect(() => layer.setGain(2)).not.toThrow();
      expect(layer.getGain()).toBe(2);
    });
  });

  describe('dispose', () => {
    it('clears the current fault and unsubscribes host listeners', async () => {
      const listener = vi.fn();
      const layer = new LuxarLayer(makeOptions());
      layer.onDatasetFault(listener);
      await layer.load('http://example.test/scene.zarr');
      const fault = new Error('archive unavailable');
      sceneLoaderStub.emitArchiveFault(fault);
      expect(listener).toHaveBeenCalledOnce();

      await layer.dispose();
      sceneLoaderStub.emitArchiveFault(new Error('post-dispose archive unavailable'));

      expect(layer.getDatasetFault()).toBeNull();
      expect(listener).toHaveBeenCalledOnce();
    });

    it('does not install or replay a fault subscription after disposal begins mid-load', async () => {
      const fault = new Error('archive unavailable');
      sceneLoaderStub.emitArchiveFault(fault);
      let releaseWarmup!: () => void;
      warmSceneBlendModePrograms.mockImplementationOnce(
        () => new Promise<void>((resolve) => (releaseWarmup = resolve))
      );
      const listener = vi.fn();
      const layer = new LuxarLayer(makeOptions());
      layer.onDatasetFault(listener);

      const loading = layer.load('http://example.test/scene.zarr');
      await vi.waitFor(() => expect(warmSceneBlendModePrograms).toHaveBeenCalled());
      const disposing = layer.dispose();
      releaseWarmup();
      await Promise.all([loading, disposing]);

      expect(sceneLoaderStub.onArchiveFault).not.toHaveBeenCalled();
      expect(listener).not.toHaveBeenCalled();
      expect(layer.getDatasetFault()).toBeNull();
    });

    it('detaches the root and tears down what the layer owns, releasing its pool lease', async () => {
      const options = makeOptions();
      const mesh = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial());
      const disposeGeometry = vi.spyOn(mesh.geometry, 'dispose');
      loadSceneMock.mockImplementationOnce(async () => {
        const root = new THREE.Group();
        root.add(mesh);
        return root;
      });
      const layer = new LuxarLayer(options);
      await layer.load('http://example.test/scene.zarr');

      await layer.dispose();

      expect(options.scene.children).toHaveLength(0);
      expect(layer.root).toBeNull();
      // A host that remounts would otherwise strand the whole worker pool.
      expect(resetDims).toHaveBeenCalled();
      expect(disposeInstance).toHaveBeenCalled();
      expect(disposeMaterials).toHaveBeenCalled();
      expect(disposeWorkerPool).toHaveBeenCalled();
      expect(disposeDepthSort).toHaveBeenCalled();
      expect(releaseDepthSortNode).toHaveBeenCalledWith(mesh);
      expect(disposeGeometry).toHaveBeenCalledTimes(1);
    });

    it('releases the host pipeline from blend warm-up on teardown', async () => {
      const layer = new LuxarLayer(makeOptions());
      await layer.load('http://example.test/scene.zarr');

      await layer.dispose();

      expect(configureBlendModeProgramWarmup).toHaveBeenLastCalledWith({
        enabled: false,
        renderer: null,
        camera: null,
        targetScene: null,
      });
    });

    it('tears down the loader before the pools that serve it', async () => {
      const layer = new LuxarLayer(makeOptions());
      await layer.load('http://example.test/scene.zarr');
      await layer.dispose();

      expect(disposeInstance.mock.invocationCallOrder[0]).toBeLessThan(
        disposeWorkerPool.mock.invocationCallOrder[0]
      );
    });

    it('awaits the loader drain before dropping the singleton', async () => {
      // `disposeInstance()` alone fires disposes without awaiting them, so a
      // host awaiting dispose() would get a promise guaranteeing nothing and a
      // following load() could race the drain.
      const layer = new LuxarLayer(makeOptions());
      await layer.load('http://example.test/scene.zarr');
      await layer.dispose();

      expect(destroyAllAsync).toHaveBeenCalled();
      expect(destroyAllAsync.mock.invocationCallOrder[0]).toBeLessThan(
        disposeInstance.mock.invocationCallOrder[0]
      );
    });

    it('awaits an in-flight dimension update before destroying its loader', async () => {
      const layer = new LuxarLayer(makeOptions());
      await layer.load('http://example.test/scene.zarr');
      let release!: () => void;
      updateSceneForDimensionsMock.mockImplementationOnce(
        () => new Promise<void>((resolve) => (release = resolve))
      );
      const update = layer.setDimensionValue(3, 1);

      const disposing = layer.dispose();
      await Promise.resolve();
      expect(destroyAllAsync).not.toHaveBeenCalled();

      release();
      await Promise.all([update, disposing]);
      expect(destroyAllAsync).toHaveBeenCalledTimes(1);
    });

    it('is idempotent', async () => {
      const layer = new LuxarLayer(makeOptions());
      await layer.load('http://example.test/scene.zarr');
      await layer.dispose();
      await layer.dispose();
      expect(disposeWorkerPool).toHaveBeenCalledTimes(1);
      expect(
        configureBlendModeProgramWarmup.mock.calls.filter(([config]) => !config.enabled)
      ).toHaveLength(1);
    });

    it('keeps tearing down after a step throws', async () => {
      disposeInstance.mockImplementationOnce(() => {
        throw new Error('boom');
      });
      const layer = new LuxarLayer(makeOptions());
      await layer.load('http://example.test/scene.zarr');

      await expect(layer.dispose()).resolves.toBeUndefined();
      expect(disposeWorkerPool).toHaveBeenCalled();
    });

    it('rejects further loads', async () => {
      const layer = new LuxarLayer(makeOptions());
      await layer.dispose();
      await expect(layer.load('http://example.test/scene.zarr')).rejects.toThrow('disposed');
    });
  });
});
