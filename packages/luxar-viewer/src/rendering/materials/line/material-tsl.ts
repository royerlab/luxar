/**
 * TSL / NodeMaterial counterpart to `LineMaterial`.
 *
 * Mirrors the GLSL `LineMaterial` wrapper one-for-one — same
 * constructor signature (`LineMaterialConfig`), same update methods,
 * same `applyBlendingMode` + `clone` semantics, same
 * `CameraAwareMaterial` / `ColormapAwareMaterial` interfaces. The
 * host dispatch in `MaterialManager.getLineMaterial` picks one or
 * the other based on `caps.apiSurface`, so call sites never see the
 * divergence.
 *
 * **Uniform plumbing.** This class owns one persistent `UniformNode`
 * per shader input via the `tslNodes` table. The public `uniforms`
 * record exposes each node as an `IUniform`-shaped getter/setter
 * proxy (see `proxyIUniform` in `tsl-helpers.ts`), so mutations to
 * `material.uniforms.uX.value` land directly on `node.value` — no
 * per-render `.onUpdate('render')` callback bridge. Matches the
 * pattern already in use by `LinePickingTSLMaterial`,
 * `GSplatTSLMaterial`, and `PointPickingTSLMaterial`.
 *
 * @module rendering/materials/line/material-tsl
 */

import * as THREE from 'three';
import { uniform, texture } from 'three/tsl';
import { NodeMaterial } from 'three/webgpu';
import {
  applyLineMaterialState,
  lineWebGPUFactory,
  type LineTSLConfig,
  type LineTSLNodes,
} from './shader-tsl';
import {
  copyLayerAuthoredValues,
  copyRuntimeUniforms,
  LINE_RUNTIME_UNIFORMS,
} from '../_shared/runtime-uniforms';
import { applySharedVisualTSLGraph } from '../_shared/shared-graph-tsl';
import { copyTSLNodeOverride } from '../_shared/tsl-node-override';
import {
  isOrthographicProjection,
  type ProjectionVariantMaterial,
} from '../_shared/projection-variant';
import { capsuleLineWebGPUFactory } from './shader-tsl-capsule';
import { isGammaOne, isNoGOG, type LineMaterialConfig } from './material-glsl';
import { resolveLinePrimitive, type LinePrimitive } from '../../../types/line-primitive';
import { resolveLineJoin, type LineJoinStyle } from '../../../types/line-join';
import type { CameraAwareMaterial } from '../_shared/camera-aware-material';
import type { ColormapAwareMaterial } from '../_shared/colormap-aware-material';
import { clampGamma } from '../_shared/uniform-helpers';
import {
  applyColormapTextureToMaterial,
  applyScalarRangeToMaterial,
} from '../../material-colormap-helpers';
import {
  getPlaceholderElementTexture,
  LINE_TEXTURE_LAYOUT,
  resolveElementTextureWidth,
} from '../../element-texture-layout';
import {
  applyBlendingStateToMaterial,
  getCompleteBlendingState,
  isVolumetricMode,
  type CompleteBlendingState,
} from '../../blending-state';
import type { BlendingMode } from '../../../types/blending';
import { proxyIUniform, type TSLNode } from '../_shared/tsl-helpers';
import { glassPartitionNodes } from '../_shared/glass-partition-tsl';
import { computeScalarRangeUniforms } from '../_shared/scalar-range';

/**
 * Persistent TSL node table owned by the wrapper. Colormap nodes are
 * (re)created lazily inside `rebuildGraph()` when colormap mode
 * toggles — the `LineTSLNodes` factory contract treats them as
 * optional.
 */
interface LineMaterialTSLNodeTable {
  uLineTex: TSLNode;
  uResolution: TSLNode;
  uPixelRatio: TSLNode;
  uSortedIndexSlot: TSLNode;
  uDensityDrop: TSLNode;
  uDensityAlphaExp: TSLNode;
  uGlassPartition: TSLNode;
  uGlassDepth: TSLNode;
  uNearCull: TSLNode;
  uMaxLinePixelWidth: TSLNode;
  uOpacity: TSLNode;
  uInvGamma: TSLNode;
  uIntensity: TSLNode;
  uOffset: TSLNode;
  uAbsorption: TSLNode;
  uHasElementAlpha: TSLNode;
  uColormapTex?: TSLNode;
  uScalarMin?: TSLNode;
  uScalarScale?: TSLNode;
}

/** A camera whose projection reads orthographic (for `clone()`'s variant carry-over). */
const ORTHO_PROBE = new THREE.OrthographicCamera();
const PERSPECTIVE_PROBE = new THREE.PerspectiveCamera();

export class LineTSLMaterial
  extends NodeMaterial
  implements CameraAwareMaterial, ColormapAwareMaterial, ProjectionVariantMaterial
{
  /** Public uniforms table, same shape as `LineMaterial.uniforms`. */
  uniforms: Record<string, THREE.IUniform>;

  private tslNodes: LineMaterialTSLNodeTable;

  /**
   * Explicit `depthTest` / `transparent` overrides from the constructor
   * config. Every `rebuildGraph()` re-applies the factory tail's
   * MODE-DERIVED blending state (depthTest/transparent included), so an
   * override honored only once in the constructor tail would silently
   * revert on the first later rebuild (e.g. the guaranteed
   * placeholder→real `updateLineTexture` rebuild at first commit). The
   * GLSL twin never rebuilds, so its constructor-tail overrides stick;
   * persisting them here and re-applying at the end of `rebuildGraph`
   * keeps the two backends contract-identical. An explicit later
   * `applyBlendingMode()` call CLEARS both (a runtime mode switch takes
   * full ownership of the blending state — matching the GLSL twin,
   * where `applyBlendingStateToMaterial` overwrites both fields
   * unconditionally). Mirrors `PointTSLMaterial`.
   */
  private _explicitDepthTest?: boolean;
  private _explicitTransparent?: boolean;

  /** The projection kind of the camera last drawn with (quad variant only). */
  private _orthoVariant = false;

  constructor(materialConfig: LineMaterialConfig = {}) {
    super();

    const gammaValue = clampGamma(materialConfig.gamma);

    this.tslNodes = {
      // Line data texture node. Starts on the shared placeholder; the
      // commit's material sync rebinds the acquired pool entry's
      // texture via `updateLineTexture` (node identity change ->
      // graph rebuild, same lifecycle as the colormap texture).
      uLineTex: texture(getPlaceholderElementTexture()),
      uResolution: uniform(new THREE.Vector2(1, 1)),
      uPixelRatio: uniform(1),
      uSortedIndexSlot: uniform(0),
      uDensityDrop: uniform(0),
      uDensityAlphaExp: uniform(1),
      // Refraction split: mode 0 outside the split; the shared glass depth texture.
      ...glassPartitionNodes(),
      // 0.1 matches the point/gsplat ctor default (pre-first-broadcast only).
      uNearCull: uniform(0.1),
      uMaxLinePixelWidth: uniform(540),
      uOpacity: uniform(materialConfig.opacity ?? 1.0),
      uInvGamma: uniform(1.0 / gammaValue),
      uIntensity: uniform(materialConfig.intensity ?? 1.0),
      uOffset: uniform(materialConfig.offset ?? 0.0),
      // Volumetric κ + RGBA-alpha presence — read only when the
      // graph was built in volumetric mode; plain runtime uniforms
      // otherwise (mirrors PointTSLMaterial).
      uAbsorption: uniform(materialConfig.absorption ?? 1.0),
      uHasElementAlpha: uniform(materialConfig.hasElementAlpha ? 1 : 0),
    };

    // Build the public IUniform-proxy table. Mutations to
    // `material.uniforms.X.value` land directly on the TSL node's
    // value via `proxyIUniform`, so the GPU sees the new value on the
    // next frame without any `.onUpdate('render')` callback.
    this.uniforms = {
      // WARNING: a direct `uniforms.uLineTex.value = tex` write does
      // NOT rebind the sampled texture — TSL `texture()` nodes capture
      // the Texture at build time. `updateLineTexture()` is the only
      // rebind chokepoint (fresh node + graph rebuild).
      uLineTex: proxyIUniform(this.tslNodes.uLineTex),
      uResolution: proxyIUniform(this.tslNodes.uResolution),
      uPixelRatio: proxyIUniform(this.tslNodes.uPixelRatio),
      uSortedIndexSlot: proxyIUniform(this.tslNodes.uSortedIndexSlot),
      uDensityDrop: proxyIUniform(this.tslNodes.uDensityDrop),
      uDensityAlphaExp: proxyIUniform(this.tslNodes.uDensityAlphaExp),
      uGlassPartition: proxyIUniform(this.tslNodes.uGlassPartition),
      uGlassDepth: proxyIUniform(this.tslNodes.uGlassDepth),
      uNearCull: proxyIUniform(this.tslNodes.uNearCull),
      uMaxLinePixelWidth: proxyIUniform(this.tslNodes.uMaxLinePixelWidth),
      uOpacity: proxyIUniform(this.tslNodes.uOpacity),
      uInvGamma: proxyIUniform(this.tslNodes.uInvGamma),
      uIntensity: proxyIUniform(this.tslNodes.uIntensity),
      uOffset: proxyIUniform(this.tslNodes.uOffset),
      uAbsorption: proxyIUniform(this.tslNodes.uAbsorption),
      uHasElementAlpha: proxyIUniform(this.tslNodes.uHasElementAlpha),
    };

    // Colormap uniforms are added lazily — see `rebuildColormapNodes`.
    if (materialConfig.colormapTexture) {
      this.uniforms.uColormapTex = { value: materialConfig.colormapTexture };
      // Midpoint identity for degenerate ranges — see scalar-range.ts.
      const sr = computeScalarRangeUniforms(
        materialConfig.scalarRange?.[0] ?? 0.0,
        materialConfig.scalarRange?.[1] ?? 1.0
      );
      this.uniforms.uScalarMin = { value: sr.scalarMin };
      this.uniforms.uScalarScale = { value: sr.scalarScale };
    }

    // Variant `defines` — same shape as the GLSL wrapper. Reading
    // these in `rebuildGraph()` selects fragment-stage fast paths in
    // the TSL factory (gamma==1 here; more flags arrive in subsequent
    // commits).
    this.defines = {
      ...(materialConfig.colormapTexture ? { USE_COLORMAP: '' } : {}),
      ...(isGammaOne(gammaValue) ? { LUXAR_GAMMA_ONE: '' } : {}),
      ...(isNoGOG(materialConfig.intensity ?? 1.0, materialConfig.offset ?? 0.0)
        ? { LUXAR_NO_GOG: '' }
        : {}),
    };
    this.toneMapped = false;
    this.side = THREE.DoubleSide;
    // Line quads are screen-space billboards, not physically two-sided
    // surfaces. The renderer's two-pass guard
    // (`renderers/common/Renderer.js:3452`) trips only when
    // `transparent && side===DoubleSide && forceSinglePass===false`,
    // so forcing single-pass skips a redundant back-face render pass
    // per line layer.
    this.forceSinglePass = true;

    // depthTest is stamped after `rebuildGraph` below, from the
    // mode-derived state the factory tail applies.
    this.userData.gamma = gammaValue;
    this.userData.scalarRange = materialConfig.scalarRange;

    // Stamp the requested mode on userData BEFORE rebuildGraph so the
    // factory reads the correct value through
    // `userData.blendingMode` — otherwise the factory defaults to
    // 'additive', wires `premultiplyRGB=false`, and `max` mode
    // rendering is wrong. Mirrors the GLSL `LineMaterial`
    // constructor body where `this.applyBlendingMode(blendingMode)`
    // runs after `super()`.
    this.userData.blendingMode = materialConfig.blendingMode ?? 'additive';

    // Same reason: the join style is a BUILD-time graph variant here (unlike
    // the GLSL twin's uLineJoin uniform), so the factory must see it on the
    // very first rebuild or the graph ships without join geometry. Stored
    // unresolved — `resolveLineJoin` applies the ?lineJoin= override at build
    // time, so the session override still wins.
    this.userData.lineJoin = materialConfig.join;

    // The rendering primitive (#1352) picks WHICH factory rebuildGraph
    // runs. Unlike lineJoin above this is stamped RESOLVED, not
    // as passed: `rebuildGraph` re-reads this on every texture / define
    // rebuild and clone() re-passes it, so an unresolved (undefined) stamp would
    // re-run the session/policy resolution later — a policy that sized
    // the node at first build must stay frozen for the material's life.
    this.userData.linePrimitive = resolveLinePrimitive(materialConfig.primitive);

    // Build-time output branches seed their rebuild-boundary trackers
    // before the first graph build. Mirrors PointTSLMaterial.
    if (this.userData.blendingMode === 'max') {
      this.defines.LUXAR_MAX_RGB_CONTRIBUTION = '';
    }
    if (this.userData.blendingMode === 'opaque') {
      this.defines.LUXAR_OPAQUE_RGB_CONTRIBUTION = '';
    }
    if (isVolumetricMode(this.userData.blendingMode as BlendingMode)) {
      this.defines.LUXAR_VOLUMETRIC = '';
    }

    // Capture explicit overrides BEFORE the first rebuild —
    // `rebuildGraph`'s tail re-applies them over the factory's
    // mode-derived blending state on EVERY rebuild (see the
    // `_explicitDepthTest` field doc; the GLSL twin applies them once
    // in its constructor tail and never rebuilds).
    this._explicitTransparent = materialConfig.transparent;
    this._explicitDepthTest = materialConfig.depthTest;

    this.rebuildGraph();

    // Stamp the depthTest the rebuild just settled on — mode-derived
    // from the factory tail, or the explicit override re-applied over
    // it (GLSL twin: applyBlendingMode stamps userData.depthTest) — so
    // clone() round-trips the real state.
    this.userData.depthTest = this.depthTest;
  }

  /**
   * Refresh the colormap TSL nodes so they bind to the current
   * `this.uniforms.uColormap*.value`. `TextureNode` is bound to a
   * specific `Texture` instance at construction; a texture swap
   * requires a fresh node, hence this lives in `rebuildGraph()`.
   */
  private rebuildColormapNodes(useColormap: boolean): void {
    if (useColormap) {
      const tex =
        (this.uniforms.uColormapTex?.value as THREE.Texture | null | undefined) ??
        new THREE.Texture();
      this.tslNodes.uColormapTex = texture(tex);
      this.tslNodes.uScalarMin = uniform((this.uniforms.uScalarMin?.value as number) ?? 0.0);
      this.tslNodes.uScalarScale = uniform((this.uniforms.uScalarScale?.value as number) ?? 1.0);
      // Re-point the IUniform proxies at the new nodes so updates
      // flow through. (For the texture, we keep the plain IUniform
      // because TextureNode value mutations don't propagate without a
      // rebuild — `setColormapTexture` triggers rebuild explicitly.)
      this.uniforms.uScalarMin = proxyIUniform(this.tslNodes.uScalarMin);
      this.uniforms.uScalarScale = proxyIUniform(this.tslNodes.uScalarScale);
      // Restore uColormapTex.value pointer to the texture we just bound.
      this.uniforms.uColormapTex = { value: tex };
    } else {
      this.tslNodes.uColormapTex = undefined;
      this.tslNodes.uScalarMin = undefined;
      this.tslNodes.uScalarScale = undefined;
    }
  }

  /**
   * Re-run the TSL factory and attach the resulting nodes + blending
   * state to ourselves. `useColormap` reads `defines.USE_COLORMAP`,
   * not the IUniform presence (mirrors GSplatTSLMaterial /
   * PointTSLMaterial).
   */
  private rebuildGraph(): void {
    this.rebuildColormapNodes(!!this.defines && 'USE_COLORMAP' in this.defines);
    this.applyGraph();
  }

  /**
   * Point the material at the shared graph of its current configuration
   * (defines, primitive, join, texture width and — for the quad — the
   * projection variant) and re-apply the per-material blending state. No leaf
   * is recreated, so a projection-variant switch costs a cache lookup.
   */
  private applyGraph(): void {
    const useColormap = !!this.defines && 'USE_COLORMAP' in this.defines;
    const gammaOne = !!this.defines && 'LUXAR_GAMMA_ONE' in this.defines;
    const noGOG = !!this.defines && 'LUXAR_NO_GOG' in this.defines;
    // The primitive picks the factory (#1352) — the TSL counterpart of the
    // GLSL twin's shader-source pair selection.
    const primitive = resolveLinePrimitive(
      this.userData.linePrimitive as LinePrimitive | undefined
    );
    const isCapsule = primitive === 'capsule';
    const factory = isCapsule ? capsuleLineWebGPUFactory : lineWebGPUFactory;
    const config: LineTSLConfig = {
      useColormap,
      gammaOne,
      noGOG,
      join: this.userData.lineJoin as LineJoinStyle | undefined,
      ...this.projectionConfig(isCapsule),
      blendingMode: (this.userData.blendingMode as BlendingMode | undefined) ?? 'additive',
      elementTextureWidth: resolveElementTextureWidth(
        LINE_TEXTURE_LAYOUT,
        this.tslNodes.uLineTex.value as { image?: { width?: number } } | null
      ),
    };
    // ONE graph per configuration, shared by every line material of it
    // (see shared-graph-tsl.ts). The key carries the primitive and the
    // RESOLVED join (the factory resolves the session `?lineJoin=` override
    // at build time, so it selects code too).
    const key = { ...config, primitive, resolvedJoin: resolveLineJoin(config.join) };
    applySharedVisualTSLGraph(this, 'line', key, this.tslNodes, (inputs, scratch) => {
      factory(inputs as LineTSLNodes, config, scratch);
    });
    applyLineMaterialState(
      this,
      config.blendingMode ?? 'additive',
      (this.tslNodes.uOpacity.value as number | undefined) ?? 1.0
    );
    this.applyExplicitOverrides();
    this.needsUpdate = true;
  }

  /** Take over a source material's last-drawn projection variant (clone). */
  private adoptProjectionVariant(ortho: boolean): void {
    this.selectProjectionVariant(ortho ? ORTHO_PROBE : PERSPECTIVE_PROBE);
  }

  /** The quad's compile-time projection variant; the capsule has none. */
  private projectionConfig(isCapsule: boolean): Pick<LineTSLConfig, 'projection'> {
    if (isCapsule) return {};
    return { projection: this._orthoVariant ? 'ortho' : 'perspective' };
  }

  /**
   * Re-apply the explicit constructor overrides over the factory tail's
   * mode-derived blending state — on EVERY rebuild, not just the
   * constructor's, so a texture/gamma/colormap rebuild can't silently revert
   * them (see the `_explicitDepthTest` field doc).
   */
  private applyExplicitOverrides(): void {
    if (this._explicitTransparent !== undefined) {
      this.transparent = this._explicitTransparent;
    }
    if (this._explicitDepthTest !== undefined) {
      this.depthTest = this._explicitDepthTest;
      this.userData.depthTest = this._explicitDepthTest;
    }
  }

  /**
   * Rebind the line data texture. TSL `texture()` captures the
   * THREE.Texture at factory time, so an identity change needs a
   * fresh node + graph rebuild (exact mirror of
   * `PointTSLMaterial.updatePointTexture` and the colormap texture
   * lifecycle). No-op when the texture is unchanged — the common
   * per-commit case.
   */
  updateLineTexture(tex: THREE.DataTexture | null): void {
    const current = (this.uniforms.uLineTex?.value as THREE.Texture | null | undefined) ?? null;
    const next = tex ?? getPlaceholderElementTexture();
    if (current === next) return;
    this.tslNodes.uLineTex = texture(next);
    this.uniforms.uLineTex = proxyIUniform(this.tslNodes.uLineTex);
    this.rebuildGraph();
  }

  /** The currently bound line data texture. */
  getLineTexture(): THREE.DataTexture | null {
    return (this.uniforms.uLineTex?.value as THREE.DataTexture | null | undefined) ?? null;
  }

  /** Same toggle helper as `LineMaterial._refreshNoGOGDefine` — see there. */
  private _refreshNoGOGDefine(): boolean {
    if (!this.defines) this.defines = {};
    const wantNoGOG = isNoGOG(
      this.uniforms.uIntensity.value as number,
      this.uniforms.uOffset.value as number
    );
    const hadNoGOG = 'LUXAR_NO_GOG' in this.defines;
    if (wantNoGOG && !hadNoGOG) {
      this.defines.LUXAR_NO_GOG = '';
      return true;
    }
    if (!wantNoGOG && hadNoGOG) {
      delete this.defines.LUXAR_NO_GOG;
      return true;
    }
    return false;
  }

  /**
   * Camera-dependent uniforms. The pixel-width scale AND the ortho branch are
   * read in the graph from the projection matrix of the draw
   * (`projectionSizeScaleTSL()` / `isOrthoProjectionTSL()`, the GLSL twin's
   * `luxarLineScale` / `luxarLineIsOrtho`), so neither is pushed — a camera-kind
   * flip selects no graph and rebuilds nothing.
   */
  updateCameraParams(resolution: THREE.Vector2, nearCull?: number, pixelRatio: number = 1): void {
    (this.uniforms.uResolution.value as THREE.Vector2).copy(resolution);
    // Accept ANY defined value, including 0 — matching the point/gsplat
    // wrappers (the shader floors at 1e-20). The old `> 0` gate silently
    // KEPT a stale value on zero-diagonal scenes (or, with LRU-cached
    // materials, the previous dataset's nearCull), re-creating the
    // cross-geometry near-fade divergence B9c fixed.
    if (nearCull !== undefined) {
      this.uniforms.uNearCull.value = nearCull;
    }
    this.uniforms.uMaxLinePixelWidth.value = Math.max(2, resolution.y * 0.5);
    this.uniforms.uPixelRatio.value = pixelRatio;
  }

  /**
   * Select the screen-space quad's projection variant for the camera this draw
   * uses (`ProjectionVariantMaterial`; called from the line mesh's
   * `onBeforeRender`, `_shared/projection-variant.ts`). The quad's graph bakes
   * the ortho test as a constant (a runtime switch measured +4.6% on the
   * ortho quad under WebGPU), so the material re-points at the other kind's
   * SHARED graph — built once per configuration and kind, then a cache hit —
   * only when the drawn camera's kind differs from the last one. Nothing is
   * pushed from the CPU, so the environment capture's cube faces and the main
   * view each get their own variant. The capsule reads the ortho test at
   * runtime and ignores this.
   */
  selectProjectionVariant(camera: THREE.Camera): void {
    const ortho = isOrthographicProjection(camera);
    if (ortho === this._orthoVariant) return;
    this._orthoVariant = ortho;
    if (
      resolveLinePrimitive(this.userData.linePrimitive as LinePrimitive | undefined) === 'capsule'
    ) {
      return;
    }
    this.applyGraph();
  }

  updateOpacity(opacity: number): void {
    this.uniforms.uOpacity.value = opacity;
  }

  /** Current opacity multiplier (the LOD cross-fade snapshots this as its fade base). */
  getOpacity(): number {
    return this.uniforms.uOpacity.value as number;
  }

  updateGamma(gamma: number): void {
    const safeGamma = clampGamma(gamma);
    this.userData.gamma = safeGamma;
    this.uniforms.uInvGamma.value = 1.0 / safeGamma;

    // Toggle `LUXAR_GAMMA_ONE` define when crossing the threshold and
    // rebuild the TSL graph so the factory picks the new fast-path
    // branch.
    if (!this.defines) this.defines = {};
    const wantGammaOne = isGammaOne(safeGamma);
    const hadGammaOne = 'LUXAR_GAMMA_ONE' in this.defines;
    if (wantGammaOne && !hadGammaOne) {
      this.defines.LUXAR_GAMMA_ONE = '';
      this.rebuildGraph();
    } else if (!wantGammaOne && hadGammaOne) {
      delete this.defines.LUXAR_GAMMA_ONE;
      this.rebuildGraph();
    }
  }

  updateIntensity(intensity: number): void {
    this.uniforms.uIntensity.value = intensity;
    if (this._refreshNoGOGDefine()) this.rebuildGraph();
  }

  updateOffset(offset: number): void {
    this.uniforms.uOffset.value = offset;
    if (this._refreshNoGOGDefine()) this.rebuildGraph();
  }

  /**
   * Update the volumetric absorption coefficient κ (composed node
   * attr). Plain uniform write through the proxy — no rebuild needed
   * (the node identity is stable). Mirrors
   * `PointTSLMaterial.updateAbsorption`.
   */
  updateAbsorption(absorption: number): void {
    this.uniforms.uAbsorption.value = absorption;
  }

  /** Current volumetric absorption κ (mirrors GSplatMaterial.getAbsorption). */
  getAbsorption(): number {
    return this.uniforms.uAbsorption.value as number;
  }

  /**
   * Flag whether the committed colors carry a real per-endpoint alpha
   * column (RGBA). Deliberately a uniform, not a define — toggling it
   * never rebuilds the graph. Mirrors
   * `PointTSLMaterial.updateHasElementAlpha`.
   */
  updateHasElementAlpha(hasAlpha: boolean): void {
    this.uniforms.uHasElementAlpha.value = hasAlpha ? 1 : 0;
  }

  updateColormapTexture(tex: THREE.DataTexture | null): void {
    const oldTexture =
      (this.uniforms.uColormapTex?.value as THREE.Texture | null | undefined) ?? null;
    const { wasEnabled, nowEnabled } = applyColormapTextureToMaterial(this, tex);
    const textureChanged = oldTexture !== tex;
    if (wasEnabled !== nowEnabled || textureChanged) {
      this.rebuildGraph();
    }
  }

  applyBlendingMode(mode: BlendingMode): void {
    const wasNormal = this.userData.blendingMode === 'normal';
    // A runtime mode switch takes FULL ownership of the blending state:
    // clear the constructor's explicit depthTest/transparent overrides
    // so the mode-derived state below (and every later rebuild) wins.
    // Matches the GLSL twin, where applyBlendingStateToMaterial
    // overwrites both fields unconditionally on every call.
    this._explicitDepthTest = undefined;
    this._explicitTransparent = undefined;

    const opacity = (this.uniforms.uOpacity?.value as number | undefined) ?? 1.0;
    const state: CompleteBlendingState = getCompleteBlendingState(mode, opacity);

    if (!this.defines) {
      this.defines = {};
    }

    const wantsContrib = state.shaderOutputMode === 'rgb-contribution';
    const hasContrib = 'LUXAR_MAX_RGB_CONTRIBUTION' in this.defines;
    const wantsOpaqueContrib = mode === 'opaque';
    const hasOpaqueContrib = 'LUXAR_OPAQUE_RGB_CONTRIBUTION' in this.defines;
    // Volumetric is a BUILD-TIME output branch in the factory: any
    // volumetric crossing must rebuild the graph. The define is the
    // tracker (mirrors max's LUXAR_MAX_RGB_CONTRIBUTION), and every
    // non-volumetric transition clears it — a volumetric→normal switch
    // must not strand the branch.
    const wantsVolumetric = isVolumetricMode(mode);
    const hasVolumetric = 'LUXAR_VOLUMETRIC' in this.defines;
    applyBlendingStateToMaterial(this, state);
    let definesChanged = false;
    if (wantsContrib && !hasContrib) {
      this.defines.LUXAR_MAX_RGB_CONTRIBUTION = '';
      definesChanged = true;
    } else if (!wantsContrib && hasContrib) {
      delete this.defines.LUXAR_MAX_RGB_CONTRIBUTION;
      definesChanged = true;
    }
    if (wantsOpaqueContrib && !hasOpaqueContrib) {
      this.defines.LUXAR_OPAQUE_RGB_CONTRIBUTION = '';
      definesChanged = true;
    } else if (!wantsOpaqueContrib && hasOpaqueContrib) {
      delete this.defines.LUXAR_OPAQUE_RGB_CONTRIBUTION;
      definesChanged = true;
    }
    if (wantsVolumetric && !hasVolumetric) {
      this.defines.LUXAR_VOLUMETRIC = '';
      definesChanged = true;
    } else if (!wantsVolumetric && hasVolumetric) {
      delete this.defines.LUXAR_VOLUMETRIC;
      definesChanged = true;
    }
    this.userData.blendingMode = mode;
    this.userData.depthTest = state.depthTest;

    // The TSL factory reads `blendingMode` to decide the shader-output
    // shape (`max`, `opaque`, `volumetric`, and the normal-only density
    // alpha compensation are build-time branches).
    // Crossing any of them changes the graph; rebuild so the colorNode
    // reflects the new branch. userData.blendingMode
    // is already the new mode, so the rebuild's factory config picks
    // up the right branch.
    if (definesChanged || wasNormal !== (mode === 'normal')) {
      this.rebuildGraph();
    }
  }

  updateScalarRange(min: number, max: number): void {
    applyScalarRangeToMaterial(this, min, max);
  }

  clone(): this {
    const cloned = new LineTSLMaterial({
      opacity: this.uniforms.uOpacity.value,
      gamma: this.userData.gamma ?? 1.0,
      intensity: this.uniforms.uIntensity.value,
      offset: this.uniforms.uOffset.value,
      absorption: this.uniforms.uAbsorption.value,
      hasElementAlpha: (this.uniforms.uHasElementAlpha.value as number) === 1,
      blendingMode:
        (this.userData.blendingMode as LineMaterialConfig['blendingMode']) ?? 'additive',
      // The join style is a graph variant, so it must ride the CONSTRUCTOR —
      // copying it onto the clone afterwards would leave the already-built
      // graph without join geometry.
      join: this.userData.lineJoin as LineJoinStyle | undefined,
      // Same for the rendering primitive: it picked the factory.
      primitive: this.userData.linePrimitive as LinePrimitive | undefined,
      depthTest: this.userData.depthTest ?? true,
      transparent: this.transparent,
      colormapTexture: this.uniforms.uColormapTex?.value ?? undefined,
      scalarRange: this.userData.scalarRange ?? undefined,
    });

    if (this.blending === THREE.CustomBlending) {
      cloned.blendEquation = this.blendEquation;
      cloned.blendSrc = this.blendSrc;
      cloned.blendDst = this.blendDst;
    }

    // Runtime state a fresh clone would reset (LINE_RUNTIME_UNIFORMS, ../_shared/runtime-uniforms.ts).
    copyRuntimeUniforms(this, cloned, LINE_RUNTIME_UNIFORMS);
    // The last-drawn projection variant rides along so the clone's first draw
    // through the same camera kind is not a variant switch.
    cloned.adoptProjectionVariant(this._orthoVariant);
    // Rebind the line data texture (its own rebuild re-bakes the texture
    // width). No-op when still on the placeholder.
    const lineTex = this.uniforms.uLineTex?.value as THREE.DataTexture | null | undefined;
    if (lineTex) cloned.updateLineTexture(lineTex);

    copyTSLNodeOverride(this, cloned);

    copyLayerAuthoredValues(this, cloned);
    return cloned as this;
  }

  setColormapTexture(tex: THREE.DataTexture | null): void {
    if (!this.defines) this.defines = {};
    if (tex) {
      this.defines.USE_COLORMAP = '';
      if (!this.uniforms.uColormapTex) {
        this.uniforms.uColormapTex = { value: tex };
        this.uniforms.uScalarMin = { value: 0.0 };
        this.uniforms.uScalarScale = { value: 1.0 };
      } else {
        this.uniforms.uColormapTex.value = tex;
      }
    } else {
      delete this.defines.USE_COLORMAP;
      if (this.uniforms.uColormapTex) this.uniforms.uColormapTex.value = null;
      if (this.uniforms.uScalarMin) this.uniforms.uScalarMin.value = 0.0;
      if (this.uniforms.uScalarScale) this.uniforms.uScalarScale.value = 1.0;
    }
  }

  setScalarRange(min: number, max: number): void {
    // Midpoint identity for degenerate ranges — see scalar-range.ts.
    const { scalarMin, scalarScale } = computeScalarRangeUniforms(min, max);
    if (this.uniforms.uScalarMin) this.uniforms.uScalarMin.value = scalarMin;
    if (this.uniforms.uScalarScale) {
      this.uniforms.uScalarScale.value = scalarScale;
    }
  }
}
