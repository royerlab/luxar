// Main application class for the Luxar scene player

import { sendDisplayReport } from './app/display-report';
import { applyTextScale, resolveTextScale } from '../ui/overlay-text-scale';
import type { SceneManager } from '../scene/scene-manager';
import {
  captureSnapshot as captureViewerSnapshot,
  restoreSnapshot as restoreViewerSnapshot,
  restoreCamera,
  type ViewerSnapshot,
  type CameraSnapshot,
} from './app/snapshot/viewer-snapshot';
import { createEventBus, type Unsubscribe } from '../utils/cross-layer/event-bus';
import type {
  LuxarEmbedderEventMap,
  EmbedderDimensions,
  ScreenshotOptions,
  DatasetFaultPayload,
  LayerPatch,
  LayerSummary,
  ViewerState,
} from './app/embedder/events';
import { CameraFlight, type FlyToOptions, type FlightResult } from './app/camera/camera-flight';
import { installStoryWaypoints } from './app/camera/install-waypoints';
import { ControlClient, ViewerNotReadyError } from './app/control/control-client';
import { extractRenderingOverrides } from '../config/zarr-bridge/viewer-config-utils';
import { replaceBrowserDataSourceUrl } from '../config/url-params';
import { applySceneKiosk, setKioskChromeHidden } from './app/kiosk/apply-kiosk';
import { installSceneAudio } from './app/viewer-config/install-audio';
import { DatasetSession } from './app/dataset/dataset-session';
import { extractControlPanelConfig } from '../config/zarr-bridge/control-panel';
import type { AudioEngine } from '../audio/audio-engine';
import type { AudioPatch, AudioState } from '../types/audio';
import type { RenderingSettings } from '../config';
import type { ZarrWaypoint } from '../types/zarr';
import { captureScreenshot } from './app/embedder/screenshot';
import type { AnimationController } from '../scene/animation/animation-controller';
import type { ContextConfig, InputContextId, InputHandler, KeyBinding } from '../input';
import type { RenderingControls } from '../ui/rendering-controls';
import { showHelpOverlay } from '../ui/help-overlay';
import type { DatasetBrowser } from '../ui/dataset-browser';
import { log, Modules } from '../utils/log';
import { getErrorMessage } from '../utils/format-error';
import { sceneDimsManager } from '../scene/scene-dims-manager';
import type { AdaptiveDPRManager } from '../rendering/adaptive-dpr-manager';
import type { ResolutionIndicator } from '../ui/resolution-indicator';
import type { PerformanceMonitor } from '../ui/performance-monitor';
import type { ScaleBar } from '../ui/scale-bar';
import type { ColormapLegend } from '../ui/colormap-legend';
import type { RecordingPanel } from '../ui/recording-panel';
import type { LayersPanel } from '../ui/layers';
import type { ControlRail } from '../ui/control-rail';
import { ThemeManager } from '../themes/theme-manager';
import type { ZarrViewerConfig } from '../types/zarr';
import type { OverlayManager } from '../ui/overlay-manager';
import type { PickingSystem } from '../rendering/picking/picking-system';
import type { LabelLoader, ImageLabelLoader } from '../data/loaders';
import { EventGroup } from '../utils/cross-layer/event-group';
import { installCanvasGestureOwnership } from './app/interaction/canvas-gesture-ownership';
import { installContextMenuOwnership } from './app/interaction/context-menu-ownership';
import { getViewerContainer, setViewerContainer } from '../utils/viewer-container';
import { assertBrowserEnvironment, assertThreeRevision } from './app/init/environment-guards';
import { applyModuleOverrides } from './app/init/module-overrides';
import { runInitPipeline, type InitPipelineResult } from './app/init/pipeline';
import {
  buildBookmarkUrl,
  captureBookmark,
  restoreBookmark,
  type ViewBookmark,
} from './app/bookmark-state';
import { runDisposePipeline } from './app/lifecycle/dispose-pipeline';
import { shouldShowBrowser as shouldShowBrowserImpl } from './app/dataset/should-show-browser';
import { showDatasetBrowser as showDatasetBrowserImpl } from './app/dataset/show-browser';
import { loadDataset as loadDatasetImpl } from './app/dataset/load-dataset';
import { datasetLoadErrorMessage } from './app/dataset/dataset-error-message';
import { dataSourceDocumentTitle, setDocumentTitle } from './document-title';
import { installDebugInterface } from './app/debug/debug-interface';
import {
  initPicking as initPickingImpl,
  disposePickingSession as disposePickingSessionImpl,
} from './app/picking/init-picking';
import { installDoubleTapToFit } from './app/interaction/double-tap-to-fit';
import { applyViewerConfigState as applyViewerConfigStateHelper } from './app/viewer-config/apply-state';
import {
  getPanelVisibilityStates as getPanelVisibilityStatesHelper,
  restorePanelVisibilityStates as restorePanelVisibilityStatesHelper,
} from './app/viewer-config/panel-visibility';
import { installUnloadHandler } from './app/lifecycle/unload-handling';
import { installBrowserShortcut } from './app/dataset/browser-shortcut';
import { openCacheStatsView as openCacheStatsViewImpl } from './app/debug/cache-stats-view';
import { disposeOverlays as disposeOverlaysImpl } from './app/overlays/dispose-overlays';
import { initColormapLegend as initColormapLegendImpl } from './app/overlays/init-colormap-legend';
import { initOverlays as initOverlaysImpl } from './app/overlays/init-overlays';
import { installFocusHandling } from './app/lifecycle/focus-handling';
import { installOnlineRetry } from './app/lifecycle/online-retry';
import { installNotifierBackend } from './app/lifecycle/notifier-backend';
import { getSceneLoader, SceneLoaderManager } from '../data/scene-loader-manager';
import { notifier } from '../utils/cross-layer/notifier';
import { initScaleBar as initScaleBarImpl } from './app/overlays/init-scale-bar';

import type { LuxarAppOptions } from './app/options';
export type { LuxarAppOptions } from './app/options';

/** Self-sustain suspension reason while the data server is unreachable. */
const DATA_SERVER_UNREACHABLE = 'data-server-unreachable';

export class LuxarApp {
  private sceneManager!: SceneManager;
  private animationController!: AnimationController;
  private performanceMonitor!: PerformanceMonitor;
  private inputHandler!: InputHandler;
  private renderingControls!: RenderingControls;
  private adaptiveDPRManager!: AdaptiveDPRManager;
  private resolutionIndicator!: ResolutionIndicator;
  private datasetBrowser?: DatasetBrowser;
  private scaleBar?: ScaleBar;
  private colormapLegend?: ColormapLegend;
  private recordingPanel?: RecordingPanel;
  private layersPanel?: LayersPanel;
  private controlRail?: ControlRail;
  /** The sound layer; created by the init pipeline, nodes attach per scene. */
  private audioEngine?: AudioEngine;
  private overlayManager?: OverlayManager;
  private pickingSystem?: PickingSystem;
  private labelLoader?: LabelLoader;
  private imageLabelLoader?: ImageLabelLoader;
  /** Reads the per-element `keys` CSR — a LabelLoader on the 'keys' channel (#1917). */
  private keyLoader?: LabelLoader;
  /**
   * Per-init EventGroup for picking-system listeners (canvas mousemove,
   * window resize, controls/scene-manager subscriptions). Re-disposed and
   * rebuilt on each scene load.
   */
  private pickingEvents = new EventGroup();
  private isInitialized = false;
  /** True from the start of init() until routing and app-level wiring complete. */
  private isInitializing = false;
  /**
   * Re-entrance guard for {@link dispose}. Set while a dispose is in flight
   * so a `beforeunload` callback that fires mid-dispose (or any nested call)
   * is a no-op rather than running the teardown a second time.
   */
  private isDisposing = false;
  /**
   * Idempotency guard for {@link dispose}. Once teardown completes, further
   * `dispose()` calls are no-ops — fields still reference disposed instances,
   * so without this flag we would invoke `dispose()` on already-disposed
   * components (potentially double-freeing GPU resources). Reset by `init()`.
   */
  private isDisposed = false;
  /** Invalidates work from an earlier init after dispose or re-init. */
  private initGeneration = 0;
  /** A new init waits until an overtaken init has released its partial pipeline. */
  private pendingInit: Promise<void> | null = null;
  /**
   * App-level event listeners (beforeunload, focus, visibilitychange,
   * luxar-open-dataset-browser, plus the picking system's mousemove + control
   * change subscriptions). Disposed in one call from {@link dispose}.
   */
  private events = new EventGroup();

  /**
   * Snapshot of init-time options. Populated by `init()` and read by
   * setupDebugInterface, dataset-browser callbacks, and other components
   * that need URL-derived flags without re-reading `window.location`.
   *
   * Definitely-assigned: every method that reads `this.options` runs after
   * `init()`, which assigns the field as its first action.
   */
  private options!: LuxarAppOptions;
  /** Why the first dataset failed to load, for the display report; else undefined. */
  private initialLoadError: string | undefined;

  /**
   * Per-app emitter for the public embedder events ({@link on}). Deliberately
   * a per-instance bus (not the global `eventBus` singleton) so the embedder
   * surface stays decoupled from the internal frame/UI plumbing and is
   * multi-instance-ready.
   */
  private embedderEvents = createEventBus<LuxarEmbedderEventMap>();
  /**
   * Everything the current dataset installed (fault subscription, story
   * waypoints, kiosk watchdog, control-panel authoring), replaced at every
   * load start and disposed with the app. Starts as the empty "no dataset yet"
   * session so readers never branch on its absence.
   */
  private session = new DatasetSession(undefined);
  /** Held across dataset loads so a failed switch cannot unlock kiosk input. */
  private kioskInputRestore: (() => void) | null = null;
  /** Smooth camera transitions for {@link flyTo}; created in {@link setupEmbedderHooks}. */
  private cameraFlight?: CameraFlight;
  /** Remote-control channel, present only when `options.control` is set. */
  private controlClient?: ControlClient;
  /**
   * Observes the canvas box so the viewer re-fits when the host container
   * resizes (not just the window). Disconnected on dispose via {@link events}.
   */
  private resizeObserver?: ResizeObserver;

  /**
   * In-flight guard for every post-init dataset switch, whether requested by
   * the public {@link switchDataset} API or the built-in dataset browser.
   * `loadDataset` does a full teardown+reload, so overlapping switches would
   * corrupt scene state.
   */
  private switchInFlight?: Promise<void>;

  /**
   * Initialize the complete Luxar application.
   *
   * Sets up the complete visualization pipeline including:
   * - WebGL renderer and scene manager
   * - Animation loop with post-processing
   * - Input handling (keyboard/mouse)
   * - UI controls (dimension sliders, rendering settings)
   * - Data loading with spatial indexing
   *
   * The initialization sequence is carefully ordered to ensure the
   * animation loop starts BEFORE data loading, providing visual feedback
   * even during long load operations.
   *
   * @param options - Init-time options. URL parameters are not consulted
   *                  here — the standalone bootstrap (`core/bootstrap.ts`)
   *                  reads them and passes the result.
   *
   * @returns Promise that resolves once the subsystems are wired and the first
   *          dataset has loaded (its first slice committed) or failed, or the
   *          dataset browser has opened. Progressive refinement keeps
   *          streaming afterwards.
   *
   * @throws {Error} If WebGL is not supported by browser
   * @throws {Error} If a subsystem (scene manager, input, panels, …) fails to
   *                 initialize — the partial app is disposed first.
   *
   * A failed first DATASET load does not throw: the app stays initialized,
   * emits `dataset-error`, and shows a persistent error dialog whose
   * dataset-browser hint works (see {@link loadInitialDataset}).
   *
   * @example
   * ```typescript
   * const app = new LuxarApp();
   * await app.init({
   *   canvas: document.getElementById('app') as HTMLCanvasElement,
   *   src: 'https://example.com/cells.zarr',
   * });
   * ```
   *
   * @see {@link SceneManager} for rendering pipeline setup
   * @see README.md - initialization sequence section for detailed init flow
   */
  init(options: LuxarAppOptions): Promise<void> {
    const pending = this.pendingInit;
    return pending ? pending.then(() => this.init(options)) : this.startInit(options);
  }

  private async startInit(options: LuxarAppOptions): Promise<void> {
    if (this.isInitialized) {
      throw new Error('LuxarApp is already initialized. Call dispose() before initializing again.');
    }

    assertBrowserEnvironment();
    assertThreeRevision();

    // Reset the idempotency guard so a fresh init followed by dispose
    // works even if the same instance was already initialized and
    // disposed.
    this.isDisposed = false;
    // A private copy: a dataset switch replaces `src`, and the embedder's own
    // options object is not ours to write.
    this.options = { ...options };

    applyModuleOverrides(options);

    // Point all viewer overlays/panels at the host-provided container (or
    // document.body by default) before any subsystem mounts DOM. A custom
    // container is also promoted to a containing block so fixed overlays
    // scope to it; resetViewerContainer() in the dispose pipeline restores it.
    setViewerContainer(options.container ?? document.body);
    // Toasts, the error dialog, the spinner: lower layers reach the UI through
    // the notifier, for a library embed as much as the standalone page. The
    // dispose pipeline clears it, so every lifetime installs its own.
    // The data server going away (the watchdog's `unreachable` banner) stops
    // the render loop sustaining itself until it answers again; user input
    // still renders. `animationController` is assigned later in init, and a
    // banner can only appear once a dataset is loading, hence the guard.
    installNotifierBackend(
      (actionId) => this.shortcutForAction(actionId),
      (reachable) => this.applyDataServerReachability(reachable)
    );

    // Claim the input surface before any async initialization or dataset
    // loading leaves an embedder-supplied canvas browser-owned.
    if (options.canvas instanceof HTMLElement) {
      installCanvasGestureOwnership(options.canvas, this.events);
    }

    // The same claim for the secondary click, across every surface the viewer
    // mounts — WebKit resolves the context-menu target to the overlay above
    // the canvas, not to the canvas the controls listen on.
    installContextMenuOwnership(
      options.canvas instanceof HTMLCanvasElement ? options.canvas : null,
      this.events
    );

    // Mutable accumulator: pipeline writes each subsystem here as it
    // constructs it, so even if init() throws partway through, the
    // already-constructed pieces are visible to dispose().
    const partial: Partial<InitPipelineResult> = {};
    const assignFromPartial = (): void => {
      if (partial.sceneManager) this.sceneManager = partial.sceneManager;
      if (partial.animationController) this.animationController = partial.animationController;
      if (partial.performanceMonitor) this.performanceMonitor = partial.performanceMonitor;
      if (partial.adaptiveDPRManager) this.adaptiveDPRManager = partial.adaptiveDPRManager;
      if (partial.resolutionIndicator) this.resolutionIndicator = partial.resolutionIndicator;
      if (partial.inputHandler) this.inputHandler = partial.inputHandler;
      if (partial.renderingControls) this.renderingControls = partial.renderingControls;
      if (partial.recordingPanel) this.recordingPanel = partial.recordingPanel;
      if (partial.layersPanel) this.layersPanel = partial.layersPanel;
      if (partial.controlRail) this.controlRail = partial.controlRail;
      if (partial.audioEngine) this.audioEngine = partial.audioEngine;
    };

    this.isInitializing = true;
    const generation = ++this.initGeneration;
    let finishInit!: () => void;
    const completion = new Promise<void>((resolve) => (finishInit = resolve));
    this.pendingInit = completion;
    try {
      const result = await runInitPipeline(
        {
          options: this.options,
          events: this.events,
          bookmarks: this.createBookmarksContext(),
          getPanelVisibilityStates: () => this.getPanelVisibilityStates(),
          restorePanelVisibilityStates: (states) => this.restorePanelVisibilityStates(states),
          emitEmbedderEvent: (event, payload) => this.embedderEvents.emit(event, payload),
          onNarrationEvent: (event, path, durationMs) => {
            const manager = this.inputHandler?.getAnimationManager();
            if (event === 'started') manager?.narrationStarted(path, durationMs ?? 0);
            else manager?.narrationEnded(path);
          },
          // Read lazily: `this.pickingSystem` is (re)assigned per dataset load.
          invalidatePickBuffer: () => this.pickingSystem?.markDirty(),
        },
        partial
      );

      assignFromPartial();
      if (this.isTornDown(generation)) {
        // dispose() ran while the pipeline was awaiting scene-manager setup.
        // Its first pass could not see the components accumulated in partial.
        this.disposePartialInit();
        return;
      }

      // The layers panel edits a mesh's pick coverage (opacity/cutoff/blending)
      // with a stationary camera, which nothing else invalidates — give it a
      // late-bound hook to the current picking system so those edits refresh the
      // cached pick buffer. `this.pickingSystem` is (re)assigned per dataset load,
      // so read it lazily rather than capturing.
      this.layersPanel?.setPickBufferInvalidator(() => this.pickingSystem?.markDirty());
      // Slideshow playback (a slow period on a story dimension) rests for its
      // period AFTER a waypoint flight lands, like the reveal-gated captions.
      this.inputHandler.setSlideshowHold(() => this.isWaypointInTransit());

      // Dataset routing: subsystems are wired up, fields are assigned —
      // the orchestrator delegates can now safely read `this.*`.
      // Install this before routing so O / the rail control can open the
      // browser while a slow initial dataset load is still in progress.
      this.setupDatasetBrowserShortcut();
      // Install before the initial load so its first recorded transient
      // failure can arm the bounded retry backoff immediately.
      this.setupOnlineRetry();
      // The control client eagerly attaches the selection / element event
      // consumers that picking checks once, during dataset provisioning.
      this.installControlClient();
      await this.routeInitialDataset(result.sceneSrc, generation);
      // A dispose() that landed while routing awaited has already torn the app
      // down: wiring the app-level hooks below would leak them onto a disposed
      // instance and mark it initialized.
      if (this.isTornDown(generation)) return;

      this.setupDisposeOnUnload();
      this.setupFocusHandling();
      this.setupDebugInterface();
      this.setupEmbedderHooks(options.canvas);
      // Touch double-tap re-frames on EVERY scene — not only the ones the
      // picking session (and with it canvas-actions) gets provisioned for.
      // (Unit tests hand `init` a stub canvas with no event surface.)
      if (options.canvas instanceof HTMLElement) {
        installDoubleTapToFit(options.canvas, this.events, () => this.recenterCamera());
      }

      this.isInitialized = true;
      this.reportDisplay(options);
    } catch (error) {
      log.error(Modules.APP, `Failed to initialize Luxar app: ${getErrorMessage(error)}`, error);
      // Tear down whatever partial state was constructed before the throw.
      // The pipeline writes each subsystem into `partial` as it builds
      // it, so a mid-init failure still surfaces every disposable on
      // this.* before we call dispose() (which uses per-field guards).
      // The caller's error handler is expected to surface a fresh,
      // top-level error UI; any in-progress error UI from sub-loaders
      // is wiped along with everything else.
      assignFromPartial();
      this.reportDisplay(options, getErrorMessage(error));
      this.disposePartialInit();
      throw error;
    } finally {
      this.isInitializing = false;
      this.pendingInit = null;
      finishInit();
    }
  }

  private disposePartialInit(): void {
    // A prior dispose may have run before the pipeline published its components.
    this.isDisposed = false;
    this.dispose();
  }

  /**
   * Open the dataset browser, or load the initial dataset. A dispose() that
   * lands during the zarr probe wins: nothing is loaded into a disposed app.
   */
  private async routeInitialDataset(src: string, generation: number): Promise<void> {
    const showBrowser = await this.shouldShowBrowser(src);
    if (this.isTornDown(generation)) return;
    if (!showBrowser) {
      await this.loadInitialDataset(src);
      return;
    }
    try {
      this.showDatasetBrowser();
    } catch (error) {
      log.warning(
        Modules.APP,
        'Dataset browser initialization had issues, but browser is shown:',
        error
      );
    }
  }

  /**
   * Check if we should show the dataset browser
   */
  private async shouldShowBrowser(src: string): Promise<boolean> {
    return shouldShowBrowserImpl(src);
  }

  /**
   * Show the dataset browser UI
   */
  private showDatasetBrowser(): void {
    // Do not reopen the browser while a selected dataset is still switching.
    // The modal closes immediately after an accepted selection, so without this guard
    // the O shortcut / dataset rail item could open a second modal and offer
    // another overlapping full teardown+reload.
    if (this.datasetBrowser || this.switchInFlight) return;
    this.datasetBrowser = showDatasetBrowserImpl({
      currentSrc: this.options.src,
      inputHandler: this.inputHandler,
      onSrcChange: (src) => {
        this.options = { ...this.options, src };
      },
      // Lets the selection handler refuse startup-time choices before any
      // side effects or guarded switch dispatch.
      isInitializing: () => this.isInitializing,
      isSwitchInFlight: () => this.switchInFlight !== undefined,
      // Browser selections must share the same in-flight guard as the public
      // embedder API. Calling loadDataset() directly here used to allow two
      // full teardown+reload passes to interleave.
      loadDataset: (src) => this.switchDataset(src),
      shortcutForAction: (actionId) => this.shortcutForAction(actionId),
      onClose: () => {
        this.datasetBrowser = undefined;
      },
    });
  }

  /**
   * The first dataset load. A DATASET failure (a `?src` typo, a 404, a refused
   * format version) leaves the viewer running: {@link loadDataset} has already
   * emitted `dataset-error`, the persistent dialog names the failure and
   * points at the dataset browser, and that browser works because the app is
   * alive. Only a subsystem failure — anything init() throws outside this call
   * — still disposes the app.
   */
  private async loadInitialDataset(src: string): Promise<void> {
    try {
      await this.loadDataset(src);
    } catch (error) {
      this.initialLoadError = getErrorMessage(error);
      log.error(Modules.APP, `Initial dataset load failed: ${getErrorMessage(error)}`, error);
      notifier.error(datasetLoadErrorMessage(error), { persistent: true });
    }
  }

  /**
   * Load a dataset and initialize UI
   */
  private async loadDataset(src: string): Promise<void> {
    // The outgoing scene's session goes first: its waypoints must not fire on
    // the incoming scene's dims, its watchdog must not outlive it, and its
    // fault latch is not the new scene's.
    this.session.dispose();
    const session = new DatasetSession(src);
    this.session = session;
    // ...and its sounds must stop before the new store loads.
    this.audioEngine?.detachScene();
    try {
      await loadDatasetImpl(src, {
        inputHandler: this.inputHandler,
        renderingControls: this.renderingControls,
        sceneManager: this.sceneManager,
        animationController: this.animationController,
        layersPanel: this.layersPanel,
        loaderConfig: this.options.loaderConfig,
        openCacheStats: !!this.options.openCacheStats,
        disposeOverlays: () => this.disposeOverlays(),
        disposePicking: () => this.disposePicking(),
        initScaleBar: () => this.initScaleBar(),
        initColormapLegend: () => this.initColormapLegend(),
        initOverlays: () => this.initOverlays(session),
        initPicking: () => this.initPicking(),
        // THIS load's session: a load superseded mid-flight must never write
        // its scene's waypoints / kiosk / control panel into a newer session.
        applyViewerConfigState: (config) => this.applyViewerConfigState(config, session),
        openCacheStatsView: () => this.openCacheStatsView(),
        isStale: () => session.isDisposed,
      });
      // Superseded mid-flight (dispose, or dispose + init): the dataset was
      // never this lifetime's, so it announces nothing.
      if (session.isDisposed) return;
      session.markLoaded(getSceneLoader());
      // A replayed latched fault is post-load state, so preserve the public
      // ordering: the dataset becomes available before its fault is reported.
      this.embedderEvents.emit('dataset-loaded', { src });
      session.reportFaults((error) => this.embedderEvents.emit('dataset-fault', { src, error }));
    } catch (error) {
      if (session.isDisposed) throw error;
      this.embedderEvents.emit('dataset-error', {
        src,
        error: error instanceof Error ? error : new Error(String(error)),
      });
      throw error;
    }
  }

  /**
   * Wire the programmatic-embedder hooks: re-emit dimension changes as the
   * public `dimensions-changed` event, and auto-resize to the canvas box via
   * a ResizeObserver. Both are guarded by `isInitialized` so they no-op
   * outside the live window, and both are torn down through {@link events}.
   */
  private setupEmbedderHooks(canvas: HTMLCanvasElement): void {
    const dimsListener = (changed: boolean): void => {
      if (this.isInitialized && changed) {
        this.embedderEvents.emit('dimensions-changed', this.getDimensions());
      }
    };
    sceneDimsManager.addListener(dimsListener);
    this.events.add(() => sceneDimsManager.removeListener(dimsListener));

    // Camera pose feedback: the ControlsManager is created once per app and
    // forwards every active control's `change`, so one listener covers
    // orbit/fly/ortho input, setCameraPose(), flight frames and auto-rotate.
    const controls = this.sceneManager.controls;
    const cameraListener = (): void => {
      if (this.isInitialized) {
        this.embedderEvents.emit('camera-changed', captureViewerSnapshot(this.sceneManager).camera);
      }
    };
    controls.addEventListener('change', cameraListener);
    this.events.add(() => controls.removeEventListener('change', cameraListener));

    // The scene manager rebuilds the renderer after WebGPU device loss; tell
    // the embedder each stage, so a host can report it or reload on failure.
    this.events.add(
      this.onWebGPUDeviceLost((info) => this.embedderEvents.emit('webgpu-device-lost', info))
    );
    this.events.add(
      this.onWebGPUDeviceRestored(() => this.embedderEvents.emit('webgpu-device-restored', {}))
    );
    this.events.add(
      this.onWebGPUDeviceLost(
        (info) => this.embedderEvents.emit('webgpu-device-unrecoverable', info),
        'webgpu-device-unrecoverable'
      )
    );

    // flyTo() driver. The canvas is the input surface whose pointer / wheel /
    // touch events hand control back to the user mid-flight.
    this.cameraFlight = new CameraFlight({
      sceneManager: this.sceneManager,
      animationController: this.animationController,
      inputElement: canvas instanceof HTMLElement ? canvas : null,
    });
    this.events.add(() => {
      this.cameraFlight?.dispose();
      this.cameraFlight = undefined;
    });
    this.events.add(() => this.disposeWaypoints());

    // Guard on a real Element: ResizeObserver may be absent (some test
    // environments) and observing a non-Element throws.
    if (typeof ResizeObserver !== 'undefined' && canvas instanceof Element) {
      // ResizeObserver callbacks are browser-batched (~once per frame), so a
      // direct resizeToCanvas() (synchronous resizeNow) needs no extra debounce.
      this.resizeObserver = new ResizeObserver(() => {
        if (this.isInitialized) this.sceneManager.resizeToCanvas();
      });
      // Observe the canvas's PARENT, not the canvas: Three stamps inline px
      // sizes on the canvas on every setSize, so the canvas's own box stops
      // tracking host layout changes — the parent (the embedder's frame) is
      // the box that actually resizes.
      this.resizeObserver.observe(canvas.parentElement ?? canvas);
      this.events.add(() => {
        this.resizeObserver?.disconnect();
        this.resizeObserver = undefined;
      });
    }
  }

  /**
   * Open the data-loading monitor in expanded mode on the Cache tab.
   * Best-effort: silently skips when no monitor was created (e.g.
   * embedded contexts that disable the monitor).
   */
  private openCacheStatsView(): void {
    openCacheStatsViewImpl();
  }

  /**
   * Apply zarr viewer_config state that isn't handled by RenderingControls.
   *
   * RenderingControls handles rendering settings (bloom, AA, tone mapping, etc.).
   * This method handles everything else: UI panel visibility, theme,
   * dimension navigation state, and animation state.
   *
   * Only explicitly set fields (not undefined) are applied — unset fields
   * preserve the viewer's built-in defaults.
   */
  private applyViewerConfigState(
    viewerConfig: ZarrViewerConfig | undefined,
    session: DatasetSession = this.session
  ): void {
    this.applyViewerConfigStateCore(viewerConfig);
    // AFTER the core pass: `dimensions.current_step` has been applied, so the
    // load-time match sees the authored opening position and snaps to it.
    this.installWaypoints(viewerConfig?.waypoints, session);
    // AFTER the waypoints: the opening slice is final, so the first slab
    // evaluation starts exactly the sounds the opening story owns.
    this.installAudio(viewerConfig?.audio, session);
    // Kept rather than applied: nothing in THIS page reads it. The control
    // panel is a separate page and asks for it over the wire, so the display's
    // only job is to remember what the store said.
    session.controlPanelConfig = extractControlPanelConfig(viewerConfig?.control_panel);
    this.applyKiosk(viewerConfig, session);
    // Re-applied on every load, so a switch to a scene without one resets it.
    applyTextScale(resolveTextScale(this.options?.textScale, viewerConfig?.text_scale));
  }

  /**
   * Lock the display down when the scene or the URL asks for it
   * (`core/app/kiosk/apply-kiosk.ts`). Re-applied on every dataset load; the
   * session owns the watchdog, while the app keeps input restrictions
   * through the next load (including a failed one).
   */
  private applyKiosk(
    viewerConfig: ZarrViewerConfig | undefined,
    session: DatasetSession = this.session
  ): void {
    // `this.options?` because this runs inside the viewer-config pass, which a
    // partially-constructed app can reach before its options are set — and a
    // missing option means "no ?kiosk", not a crash that aborts the rest of the
    // load (theme, dimension state, the render loop after it).
    // Release the previous mode only when the next one can take its snapshot.
    this.kioskInputRestore?.();
    this.kioskInputRestore = null;
    session.setKioskTeardown(null);
    // Re-applied on every load, so a switch to an unlocked scene shows them again.
    setKioskChromeHidden(getViewerContainer(), false);
    const teardown = applySceneKiosk(viewerConfig?.ui?.kiosk, this.options?.kiosk === true, () => ({
      setKeyboardEnabled: (enabled) => this.inputHandler.setEnabled(enabled),
      getKeyboardEnabled: () => this.inputHandler.isEnabled(),
      setPointerEnabled: (enabled) => this.sceneManager.controls?.setPointerEnabled(enabled),
      getPointerEnabled: () => this.sceneManager.controls?.isPointerEnabled() ?? true,
      hidePanels: () => {
        this.renderingControls.hide();
        this.scaleBar?.hide();
        this.layersPanel?.hide();
        setKioskChromeHidden(getViewerContainer(), true);
      },
      canvas: this.sceneManager.renderer?.domElement,
      onDeviceLost: (listener) => this.onWebGPUDeviceLost(listener),
      onDeviceRestored: (listener) => this.onWebGPUDeviceRestored(listener),
    }));
    this.kioskInputRestore = teardown.restoreInput;
    session.setKioskTeardown(teardown.disposeWatchdog);
  }

  /**
   * Subscribe to the scene manager's WebGPU device loss (or, with `type`, to
   * the failure of its recovery); returns the unsubscribe.
   */
  private onWebGPUDeviceLost(
    listener: (info: { reason?: string; message?: string }) => void,
    type: 'webgpu-device-lost' | 'webgpu-device-unrecoverable' = 'webgpu-device-lost'
  ): () => void {
    const sceneManager = this.sceneManager;
    const handler = (event: { reason?: string; message?: string }): void =>
      listener({ reason: event.reason, message: event.message });
    sceneManager.addEventListener(type, handler);
    return () => sceneManager.removeEventListener(type, handler);
  }

  /** Subscribe to the scene manager's WebGPU device recovery; returns the unsubscribe. */
  private onWebGPUDeviceRestored(listener: () => void): () => void {
    const sceneManager = this.sceneManager;
    const handler = (): void => listener();
    sceneManager.addEventListener('webgpu-device-restored', handler);
    return () => sceneManager.removeEventListener('webgpu-device-restored', handler);
  }

  /** Bind the sound layer to the loaded scene (`viewer-config/install-audio.ts`). */
  private installAudio(audio: unknown, session: DatasetSession = this.session): void {
    if (!this.audioEngine) return;
    const driver = session.waypointDriver;
    const narrations = installSceneAudio(audio, {
      audioEngine: this.audioEngine,
      sceneRoot: this.sceneManager.scene?.children?.find((c) => c.name === 'LuxarScene'),
      pushAudioMutes: () => this.layersPanel?.pushAudioMutes(),
      openingWaypointWhen: driver ? driver.getWaypoint(driver.currentIndex)?.when : undefined,
    });
    const when = driver?.getWaypoint(driver.currentIndex)?.when;
    if (when) this.beginNarratedLanding(when, narrations);
  }

  /** Give each playing dimension bound by this waypoint its own landed stop. */
  private beginNarratedLanding(when: NonNullable<ZarrWaypoint['when']>, paths: string[]): void {
    const manager = this.inputHandler?.getAnimationManager();
    if (!manager) return;
    for (const [index, name] of sceneDimsManager.getDimensionNames().entries()) {
      if (Object.hasOwn(when, name)) manager.beginNarratedStop(index, paths);
    }
  }

  /**
   * Bind the scene's authored story waypoints (`camera/install-waypoints.ts`);
   * the session owns the binding.
   */
  private installWaypoints(
    waypoints: ZarrWaypoint[] | undefined,
    session: DatasetSession = this.session
  ): void {
    session.setWaypoints(null);
    session.setWaypoints(
      installStoryWaypoints(waypoints, {
        sceneManager: this.sceneManager,
        getCameraFlight: () => this.cameraFlight,
        // Snake_case keys → the same validated override path authored defaults take.
        applyRendering: (rendering) =>
          this.renderingControls.applyOverrides(
            extractRenderingOverrides(rendering as ZarrViewerConfig),
            'Applied waypoint rendering overrides'
          ),
        emit: (story) => {
          if (story.event === 'waypoint-departed') {
            this.embedderEvents.emit(story.event, { index: story.index });
          } else {
            this.embedderEvents.emit(story.event, {
              index: story.index,
              completed: story.completed,
            });
          }
        },
        notifySound: (kind, when) => {
          const narrations = this.audioEngine?.notifyWaypoint(kind, when) ?? [];
          if (kind === 'arrive') this.beginNarratedLanding(when, narrations);
        },
        updateOverlayVisibility: () => this.overlayManager?.updateVisibility(),
      })
    );
  }

  private disposeWaypoints(): void {
    this.session.setWaypoints(null);
  }

  /**
   * Attach the remote-control channel, when one was asked for.
   *
   * Built before initial dataset routing because its eager `selection` and
   * element listeners must exist when picking is provisioned. `this.events`
   * owns the teardown (see `CONTROL_FORWARDED_EVENTS`).
   *
   * `invoke` indexes the app by method name, which is safe precisely because
   * `isControlMethodAllowed` has already vetted the name against a list the
   * lock test keeps exhaustive.
   */
  private installControlClient(): void {
    const socketUrl = this.options.control;
    if (socketUrl === undefined || socketUrl === null || socketUrl.length === 0) return;
    const callable = this as unknown as Record<string, (...args: unknown[]) => unknown>;
    // `on` is generic over the event map, so its payload type is narrowed per
    // event name. The client subscribes by dynamic name and sanitizes whatever
    // arrives, so it wants the un-narrowed shape.
    const subscribeByName = this.on.bind(this) as unknown as (
      event: string,
      listener: (payload: unknown) => void
    ) => () => void;
    this.controlClient = new ControlClient({
      socketUrl,
      token: this.options.controlToken ?? null,
      invoke: (method, params) => callable[method].apply(this, params),
      subscribe: subscribeByName,
      events: this.events,
    });
    this.controlClient.connect();
    this.events.add(() => {
      this.controlClient?.dispose();
      this.controlClient = undefined;
    });
  }

  private applyViewerConfigStateCore(viewerConfig: ZarrViewerConfig | undefined): void {
    applyViewerConfigStateHelper(viewerConfig, {
      showHelp: () => showHelpOverlay(this.inputHandler.getRegisteredShortcutBindings()),
      renderingControls: this.renderingControls,
      performanceMonitor: this.performanceMonitor,
      inputHandler: this.inputHandler,
      scaleBar: this.scaleBar,
      layersPanel: this.layersPanel,
      overlayManager: this.overlayManager,
      setTheme: (id) => ThemeManager.getInstance().setTheme(id),
      setDimensionValue: (i, v) => sceneDimsManager.setDimensionValue(i, v),
      setDocumentTitle,
      playbackPeriodOverride: this.options?.playbackPeriod,
      startDimensionAnimation: (dim, options) => {
        // Resolved lazily: the animation manager is built when a scene with an
        // animatable dimension loads, which for the first dataset happens in
        // the same init pass as this call.
        const manager = this.inputHandler.getAnimationManager();
        manager?.play(dim, {
          targetFPS: options.targetFPS,
          loopMode: options.loopMode,
          direction: options.direction,
          speedView: options.speedView,
        });
        // Keep the playback options together, then apply the independent step
        // override. `setStepSize` validates the value itself and rejects a
        // non-positive one rather than animating nowhere.
        if (options.stepSize !== undefined) {
          manager?.setStepSize(dim, options.stepSize);
        }
      },
      setDefaultLadderDepth: (ladderDepth) => {
        this.inputHandler.getAnimationManager()?.setDefaultLadderDepth(ladderDepth);
      },
    });
  }

  /**
   * Initialize or recreate the scale bar overlay.
   * Creates a ScaleBar component and registers a per-frame callback
   * to update it as the camera moves.
   */
  private initScaleBar(): void {
    this.scaleBar = initScaleBarImpl({
      previous: this.scaleBar,
      sceneManager: this.sceneManager,
      animationController: this.animationController,
      inputHandler: this.inputHandler,
    });
  }

  /**
   * Initialize the colormap legend overlay.
   * Shows per-layer colormap gradients with names and data ranges.
   */
  private initColormapLegend(): void {
    this.colormapLegend = initColormapLegendImpl({
      previous: this.colormapLegend,
      layersPanel: this.layersPanel,
      inputHandler: this.inputHandler,
    });
  }

  /**
   * Tear down the current OverlayManager, removing its DOM elements.
   */
  private disposeOverlays(): void {
    disposeOverlaysImpl({
      manager: this.overlayManager,
      onDisposed: () => {
        this.overlayManager = undefined;
      },
    });
  }

  /**
   * Initialize screen-space overlays from zarr metadata.
   *
   * Always constructs an `OverlayManager` (even when the scene declares
   * no overlays) so the rest of the app — input handler, recording panel,
   * `__luxarDebug.getOverlayManager()` probe — sees a stable, non-null
   * collaborator. The manager just stays empty until `loadOverlays` (or a
   * runtime caller, e.g. a test) populates it.
   */
  private async initOverlays(session: DatasetSession): Promise<void> {
    const manager = await initOverlaysImpl({
      disposePrevious: () => this.disposeOverlays(),
      sceneManager: this.sceneManager,
      inputHandler: this.inputHandler,
      recordingPanel: this.recordingPanel,
    });
    // The overlay files load asynchronously: a manager whose load outlived
    // its session must not replace the current lifetime's.
    if (session.isDisposed) {
      manager.dispose();
      return;
    }
    this.overlayManager = manager;
    // Story captions wait for the camera when a waypoint asks for it: the gate
    // reads the LIVE driver, so it holds whichever scene's waypoints are
    // installed, before or after the overlays themselves were created.
    this.overlayManager.setTransitGate(() => this.isWaypointInTransit());
  }

  /**
   * Whether a waypoint flight that asks for an arrival reveal is in the air.
   * Reads the LIVE driver, so it follows whichever scene's waypoints are
   * installed. Gates the story captions and holds slideshow playback.
   */
  private isWaypointInTransit(): boolean {
    return this.session.waypointDriver?.inTransit === true;
  }

  /**
   * Initialize GPU picking for hover tooltips, element actions, and embedder
   * listeners. Activates for labels, image labels, keys, link/copy templates,
   * or pick consumers. Wires PickingSystem to the label/key loaders,
   * ImageLabelLoader, and OverlayManager.
   */
  private async initPicking(): Promise<void> {
    const result = await initPickingImpl({
      sceneManager: this.sceneManager,
      pickingEvents: this.pickingEvents,
      previous: {
        pickingSystem: this.pickingSystem,
        labelLoader: this.labelLoader,
        imageLabelLoader: this.imageLabelLoader,
        keyLoader: this.keyLoader,
      },
      getOverlayManager: () => this.overlayManager,
      onSelection: (sel) => this.embedderEvents.emit('selection', sel),
      hasSelectionConsumer: () => this.embedderEvents.hasListeners('selection'),
      hasElementActionConsumer: () =>
        this.embedderEvents.hasListeners('element-click') ||
        this.embedderEvents.hasListeners('element-contextmenu'),
      allowLinks: this.options.allowLinks ?? true,
      onElementClick: (p) => this.embedderEvents.emit('element-click', p),
      onElementContextMenu: (p) => this.embedderEvents.emit('element-contextmenu', p),
    });
    this.pickingSystem = result.pickingSystem;
    this.labelLoader = result.labelLoader;
    this.imageLabelLoader = result.imageLabelLoader;
    this.keyLoader = result.keyLoader;
  }

  /**
   * Tear down the current picking session (listeners, system, loaders).
   * Called by `loadDataset` UP-FRONT — alongside `disposeOverlays`, in
   * lockstep with `clearSceneContent()` — so a failing mid-load never
   * leaves a stale session firing picks against disposed geometries.
   * `initPicking` at the end of the load is the (re)creation point;
   * between the two no pick can fire (all listeners are removed here).
   */
  private disposePicking(): void {
    disposePickingSessionImpl({
      pickingEvents: this.pickingEvents,
      previous: {
        pickingSystem: this.pickingSystem,
        labelLoader: this.labelLoader,
        imageLabelLoader: this.imageLabelLoader,
        keyLoader: this.keyLoader,
      },
    });
    this.pickingSystem = undefined;
    this.labelLoader = undefined;
    this.imageLabelLoader = undefined;
    this.keyLoader = undefined;
  }

  /**
   * Register a beforeunload handler that disposes the app on page unload.
   */
  private setupDisposeOnUnload(): void {
    installUnloadHandler({ events: this.events, dispose: () => this.dispose() });
  }

  /**
   * Setup keyboard shortcut for opening dataset browser
   */
  private setupDatasetBrowserShortcut(): void {
    installBrowserShortcut({
      events: this.events,
      hasOpenBrowser: () => !!this.datasetBrowser,
      showBrowser: () => this.showDatasetBrowser(),
      closeBrowser: () => this.datasetBrowser?.close(),
    });
  }

  /**
   * Suspend (unreachable) or release (reachable) the render loop's
   * self-sustained animation — see
   * `AnimationController.suspendSelfSustainedAnimation`. Idempotent.
   */
  private applyDataServerReachability(reachable: boolean): void {
    const controller = this.animationController as AnimationController | undefined;
    if (!controller) return;
    if (reachable) controller.resumeSelfSustainedAnimation(DATA_SERVER_UNREACHABLE);
    else controller.suspendSelfSustainedAnimation(DATA_SERVER_UNREACHABLE);
  }

  /**
   * Setup window focus handling to trigger render on focus
   * This prevents stale renders when switching between windows/tabs
   */
  private setupFocusHandling(): void {
    installFocusHandling({
      events: this.events,
      animationController: this.animationController,
      getRecordingPanel: () => this.recordingPanel,
    });
  }

  /**
   * Auto-retry failed loaders when connectivity is restored — the trigger
   * for `SceneLoader.retryAllFailedLoaders` (whose doc names "after
   * connectivity is restored" as the intended use). Live accessor through
   * the manager so dataset switches keep pointing at the current loader.
   */
  private setupOnlineRetry(): void {
    const manager = SceneLoaderManager.getInstance();
    installOnlineRetry({
      events: this.events,
      getLoader: () => getSceneLoader(),
      toast: (message, durationMs) => notifier.toast(message, durationMs),
      subscribeAutoRetryableFailure: (listener) => {
        manager.setAutoRetryableFailureCallback(listener);
        return () => manager.setAutoRetryableFailureCallback(null);
      },
    });
  }

  /**
   * Setup debug interface for testing and AI-assisted development
   *
   * This extends the existing debug interface (seeded by bootstrapStandalone()
   * before init() runs) with runtime components that are only available after
   * initialization:
   * - Three.js scene, camera, renderer
   * - Controls and animation state
   * - Helper functions for testing
   *
   * Preserves existing properties (app, consoleInterceptor, version) from
   * the bootstrap-side seeding.
   *
   * Only enabled when `LuxarAppOptions.debug` is set (the standalone bootstrap
   * derives that from the `?debug` URL param or persisted `luxar.debug` flag).
   */
  private setupDebugInterface(): void {
    installDebugInterface({
      debug: !!this.options.debug,
      app: this,
      sceneManager: this.sceneManager,
      animationController: this.animationController,
      inputHandler: this.inputHandler,
      renderingControls: this.renderingControls,
      adaptiveDPRManager: this.adaptiveDPRManager,
      recordingPanel: this.recordingPanel,
      getPickingSystem: () => this.pickingSystem,
      getOverlayManager: () => this.overlayManager,
      isInitialized: () => this.isInitialized,
    });
  }

  /**
   * Get application components (for testing or advanced usage)
   */
  get components() {
    return {
      sceneManager: this.sceneManager,
      animationController: this.animationController,
      renderingControls: this.renderingControls,
      adaptiveDPRManager: this.adaptiveDPRManager,
    };
  }

  /**
   * Get initialization state
   */
  get initialized(): boolean {
    return this.isInitialized;
  }

  /**
   * Capture a JSON-serialisable snapshot of the current viewer state.
   *
   * Includes camera placement (position, target, up, projection params)
   * and per-dimension slice positions. Layer-panel state and rendering-
   * controls settings are not included in v1 — see
   * `src/core/app/snapshot/viewer-snapshot.ts` for the rationale and the schema.
   *
   * Use the returned object to share a view, write a regression fixture,
   * or hand to {@link restoreSnapshot} on another LuxarApp instance.
   *
   * @throws if the app has not been initialised yet.
   */
  captureSnapshot(): ViewerSnapshot {
    if (!this.isInitialized) {
      throw new Error('LuxarApp.captureSnapshot called before init()');
    }
    return captureViewerSnapshot(this.sceneManager);
  }

  private createBookmarksContext() {
    if (this.options.updateBrowserUrl !== true) return undefined;
    return {
      capture: () => captureBookmark(this),
      restore: (bookmark: ViewBookmark) => restoreBookmark(this, bookmark),
      baseUrl: () => window.location.href,
      buildUrl: buildBookmarkUrl,
      copy: (url: string) =>
        navigator.clipboard?.writeText(url) ?? Promise.reject(new Error('Clipboard unavailable')),
    };
  }

  /**
   * Restore viewer state from a snapshot produced by {@link captureSnapshot}.
   *
   * Returns which parts of the snapshot were applied. Camera always applies
   * if the version matches; dims apply only when the snapshot's `ndim`
   * matches the loaded dataset (otherwise skipped with a warning rather
   * than throwing — common for cross-dataset link sharing).
   *
   * @throws if the app has not been initialised yet.
   */
  restoreSnapshot(snapshot: ViewerSnapshot): { cameraApplied: boolean; dimsApplied: boolean } {
    if (!this.isInitialized) {
      throw new Error('LuxarApp.restoreSnapshot called before init()');
    }
    return restoreViewerSnapshot(this.sceneManager, snapshot);
  }

  // ==================== Programmatic embedder API ====================
  // Flat, additive methods so a host page can drive the viewer without the
  // built-in UI. Mutating methods guard on `isInitialized`; shortcut lookup
  // also supports initialization and returns undefined before input exists.

  /** Register a custom keyboard-routing context. */
  registerContext(context: InputContextId, config: ContextConfig): void {
    this.requireInputHandler('registerContext').registerContext(context, config);
  }

  /** Remove a custom keyboard-routing context and all of its bindings. */
  unregisterContext(context: InputContextId): void {
    this.requireInputHandler('unregisterContext').unregisterContext(context);
  }

  /** Register a keyboard binding in a built-in or custom context. */
  registerBinding(context: InputContextId, binding: KeyBinding): void {
    this.requireInputHandler('registerBinding').registerBinding(context, binding);
  }

  /** Remove a keyboard binding. Missing bindings are ignored. */
  unregisterBinding(
    context: InputContextId,
    key: string,
    modifiers?: KeyBinding['modifiers']
  ): void {
    this.requireInputHandler('unregisterBinding').unregisterBinding(context, key, modifiers);
  }

  /** Activate a nested keyboard-routing context. */
  pushContext(context: InputContextId): void {
    this.requireInputHandler('pushContext').pushContext(context);
  }

  /** Restore the context active before the latest {@link pushContext}. */
  popContext(): void {
    this.requireInputHandler('popContext').popContext();
  }

  /** Enable or disable all viewer keyboard shortcuts. */
  setInputEnabled(enabled: boolean): void {
    this.requireInputHandler('setInputEnabled').setEnabled(enabled);
  }

  /** Resolve the active chord label for a registered action, if available. */
  shortcutForAction(actionId: string): string | undefined {
    if (!this.isInitialized && !this.isInitializing) return undefined;
    return this.inputHandler?.getShortcutLabel(actionId);
  }

  private requireInputHandler(method: string): InputHandler {
    if (!this.isInitialized) {
      throw new Error(`LuxarApp.${method} called before init()`);
    }
    return this.inputHandler;
  }

  /**
   * Subscribe to a public embedder event. Returns an unsubscribe function.
   *
   * Every event of {@link LuxarEmbedderEventMap} — dataset, dimension,
   * camera, picking, sound, waypoint and GPU-loss events. Safe to call before
   * `init()`; the per-app emitter outlives individual init/dispose cycles.
   *
   * @example
   * ```ts
   * const off = app.on('dataset-loaded', ({ src }) => console.log('loaded', src));
   * // later: off();
   * ```
   */
  on<K extends keyof LuxarEmbedderEventMap>(
    event: K,
    listener: (payload: LuxarEmbedderEventMap[K]) => void
  ): Unsubscribe {
    // Isolate embedder callbacks at the public boundary: the event bus does
    // not catch listener errors, and some events (dataset-loaded,
    // dimensions-changed, selection) are emitted from inside the viewer's
    // own control flow. A throwing consumer listener must NOT corrupt that —
    // e.g. without this guard a throwing `dataset-loaded` handler would
    // propagate into loadDataset's catch, emit a spurious `dataset-error`,
    // and reject switchDataset() on an otherwise-successful load.
    const safe = (payload: LuxarEmbedderEventMap[K]): void => {
      try {
        listener(payload);
      } catch (err) {
        log.warning(Modules.APP, `embedder '${String(event)}' listener threw:`, err);
      }
    };
    return this.embedderEvents.on(event, safe);
  }

  /**
   * Load a different dataset into the running viewer, reusing the full
   * teardown+reload path (the same one the built-in dataset browser uses).
   * Resolves when the new scene is loaded; emits `dataset-loaded` /
   * `dataset-error`. With `updateBrowserUrl: true` the page's `?src` follows
   * the switch, so a reload reopens the new scene.
   *
   * Rejects if a switch is already in progress (the reload does a full scene
   * teardown — overlapping calls would corrupt state).
   *
   * @throws if the app has not been initialised yet.
   */
  switchDataset(src: string): Promise<void> {
    if (!this.isInitialized) {
      if (this.isInitializing) {
        throw new Error('Luxar is still starting up; try again in a moment.');
      }
      throw new Error('LuxarApp.switchDataset called before init()');
    }
    if (this.switchInFlight) {
      return Promise.reject(
        new Error('LuxarApp.switchDataset: a dataset switch is already in progress')
      );
    }
    // A flight aimed at the outgoing scene has nothing to land on.
    this.cameraFlight?.cancel();
    this.options = { ...this.options, src };
    // An app that owns the page URL keeps `?src` on the scene it shows, so a
    // reload after a kiosk / remote-control / browser switch reopens it. After
    // the in-flight guard: a refused switch must not repoint the URL.
    if (this.options.updateBrowserUrl === true) replaceBrowserDataSourceUrl(src);
    // Re-title the tab for the incoming scene BEFORE the load. Neither of the
    // two things that could be naming it survives a switch: `?title=` names
    // the dataset the server started with (and is dropped from the address bar
    // by `buildDataSourceBrowserUrl`), and an authored `viewer_config.title`
    // names the scene we are about to tear down. Leaving either in place is
    // how a tab ends up advertising a scene it no longer shows. The new
    // scene's own authored title, if it has one, wins again a moment later in
    // `applyViewerConfigState`.
    setDocumentTitle(dataSourceDocumentTitle(src));
    this.switchInFlight = this.loadDataset(src).finally(() => {
      this.switchInFlight = undefined;
    });
    return this.switchInFlight;
  }

  /**
   * Current nD dimension state (metadata + current slice positions + ranges).
   * All array fields are cloned — safe to read without mutating internals;
   * use {@link setDimensionValue} to change a slice.
   *
   * @throws if the app has not been initialised yet.
   */
  getDimensions(): EmbedderDimensions {
    if (!this.isInitialized) {
      throw new ViewerNotReadyError('LuxarApp.getDimensions called before init()');
    }
    const dims = sceneDimsManager.getDims();
    if (!dims) {
      return { ndim: 0, displayed: [], currentStep: [], metadata: [], ranges: [] };
    }
    const ranges = sceneDimsManager.getDimensionRanges() ?? [];
    return {
      ndim: dims.ndim,
      displayed: [...dims.displayed],
      currentStep: [...dims.currentStep],
      // Deep-clone metadata: a spread alone would leave the nested `range`
      // and `categories` arrays aliasing the scene-dims manager's internals,
      // so an embedder mutating them would corrupt viewer state.
      metadata: sceneDimsManager.getDimensionMetadata().map((m) => ({
        ...m,
        ...(m.range ? { range: [m.range[0], m.range[1]] as [number, number] } : {}),
        ...(m.categories ? { categories: [...m.categories] } : {}),
      })),
      ranges: ranges.map((r) => [r[0], r[1]] as [number, number]),
    };
  }

  /** Current latched fault episode, or null when no dataset is loaded or the latch is clear. */
  getDatasetFault(): DatasetFaultPayload | null {
    return this.session.fault;
  }

  /**
   * Set the slice position of a single (non-displayed) dimension. Clamped and
   * quantized by the scene-dims manager; a changed position triggers a data
   * update and emits `dimensions-changed`. Await {@link awaitDimensionUpdate} for the load.
   *
   * @throws if the app has not been initialised yet.
   */
  setDimensionValue(index: number, value: number): void {
    if (!this.isInitialized) {
      throw new Error('LuxarApp.setDimensionValue called before init()');
    }
    sceneDimsManager.setDimensionValue(index, value);
  }

  /** Resolve once any in-flight dimension data update has settled. */
  awaitDimensionUpdate(): Promise<void> {
    return sceneDimsManager.waitForUpdate();
  }

  /**
   * Recenter/fit the camera on the loaded scene (the built-in `F`-key
   * behaviour).
   *
   * @throws if the app has not been initialised yet.
   */
  recenterCamera(): void {
    if (!this.isInitialized) {
      throw new Error('LuxarApp.recenterCamera called before init()');
    }
    this.sceneManager.centerCameraOnScene();
  }

  /**
   * Current camera pose (position, target, up, projection params) — the same
   * `camera` block {@link captureSnapshot} produces.
   *
   * @throws if the app has not been initialised yet.
   */
  getCameraPose(): CameraSnapshot {
    if (!this.isInitialized) {
      throw new Error('LuxarApp.getCameraPose called before init()');
    }
    return captureViewerSnapshot(this.sceneManager).camera;
  }

  /**
   * Apply a camera pose previously obtained from {@link getCameraPose} (or a
   * snapshot's `camera`). Controls are re-initialised so orbit/fly updates
   * don't snap back.
   *
   * @throws if the app has not been initialised yet.
   */
  setCameraPose(pose: CameraSnapshot): void {
    if (!this.isInitialized) {
      throw new Error('LuxarApp.setCameraPose called before init()');
    }
    restoreCamera(this.sceneManager, pose);
  }

  /**
   * Fly the camera smoothly to `pose` (the same shape {@link getCameraPose}
   * returns). Interpolates in the orbit parameterisation — focus target,
   * viewing direction, distance, up — so the transition arcs around the
   * scene instead of cutting through it, and lands on `pose` exactly.
   *
   * Any user input on the canvas or keyboard cancels the flight where it is,
   * as does a newer `flyTo()` or a dataset switch; the promise then resolves
   * `{ completed: false }`. `durationMs: 0` is equivalent to
   * {@link setCameraPose}.
   *
   * @throws if the app has not been initialised yet.
   */
  flyTo(pose: CameraSnapshot, opts?: FlyToOptions): Promise<FlightResult> {
    if (!this.isInitialized || !this.cameraFlight) {
      throw new Error('LuxarApp.flyTo called before init()');
    }
    return this.cameraFlight.flyTo(pose, opts);
  }

  /**
   * Copy of the live rendering settings (tone mapping, exposure, bloom,
   * anti-aliasing, navigation feel, …) — the `RenderingSettings` object the
   * Rendering panel edits.
   *
   * @throws if the app has not been initialised yet.
   */
  getRenderingSettings(): RenderingSettings {
    if (!this.isInitialized) {
      throw new Error('LuxarApp.getRenderingSettings called before init()');
    }
    return this.renderingControls.getSettingsSnapshot();
  }

  /**
   * Apply a partial rendering-settings override. Takes the same path an
   * authored `viewer_config` takes at load (validation, camera FOV / planes,
   * navigation, post-processing), so anything an author can bake a
   * controller can set live. Values are validated and clamped; nothing is
   * persisted to the user's stored preferences.
   *
   * @throws if the app has not been initialised yet.
   */
  setRenderingSettings(patch: Partial<RenderingSettings>): void {
    if (!this.isInitialized) {
      throw new Error('LuxarApp.setRenderingSettings called before init()');
    }
    this.renderingControls.applyOverrides(patch);
  }

  /**
   * Per-layer appearance summaries in Layers-panel order (copies). Empty
   * before a scene has loaded.
   *
   * @throws if the app has not been initialised yet.
   */
  getLayers(): LayerSummary[] {
    if (!this.isInitialized) {
      throw new Error('LuxarApp.getLayers called before init()');
    }
    return this.layersPanel?.getLayerSummaries() ?? [];
  }

  /**
   * Patch one layer's appearance (visibility, opacity, display window, gamma,
   * colormap, blending mode, absorption, order). Each field takes the same
   * route the Layers panel's own control does. `path` is the
   * {@link LayerSummary.path} of a layer from {@link getLayers}.
   *
   * @throws if the app has not been initialised yet, or on an unknown path.
   */
  setLayer(path: string, patch: LayerPatch): void {
    if (!this.isInitialized || !this.layersPanel) {
      throw new Error('LuxarApp.setLayer called before init()');
    }
    this.layersPanel.setLayer(path, patch);
  }

  /**
   * With `?displayReport`, tell the serving folder what this page renders with
   * -- or, given ``error``, that it failed to start and why (fire-and-forget;
   * see `core/app/display-report.ts`).
   */
  private reportDisplay(options: LuxarAppOptions, error?: string): void {
    if (options.displayReport === undefined) return;
    const sceneManager = this.sceneManager as SceneManager | undefined;
    void sendDisplayReport(sceneManager?.capabilities, {
      requested: options.renderer ?? null,
      nonce: options.displayReport,
      error,
      datasetError: this.initialLoadError,
    });
  }

  /**
   * One-call mirror of everything a remote controller needs: dataset,
   * camera, slice position, rendering settings, layers. All copies.
   *
   * @throws if the app has not been initialised yet.
   */
  getViewerState(): ViewerState {
    if (!this.isInitialized) {
      throw new Error('LuxarApp.getViewerState called before init()');
    }
    return {
      src: this.session.loadedSrc ?? this.options.src ?? null,
      // Read from the document rather than kept as a field: the authored
      // title, the `?title=` parameter and the built-in default all land
      // there already, so this reports what is actually on the tab.
      title: document.title,
      camera: this.getCameraPose(),
      dimensions: this.getDimensions(),
      rendering: this.getRenderingSettings(),
      layers: this.getLayers(),
      audio: this.getAudioState(),
      controlPanel: this.session.controlPanelConfig,
      contentHash: this.sceneManager.getSceneContentHash(),
    };
  }

  /**
   * The sound layer's state: `AudioContext` state (`suspended` = the display
   * still needs its tap), mute, master gain, panning model, bus gains, the
   * names of the nodes playing, and whether the scene has sound nodes at all.
   *
   * @throws if the app has not been initialised yet.
   */
  getAudioState(): AudioState {
    if (!this.isInitialized || !this.audioEngine) {
      throw new Error('LuxarApp.getAudioState called before init()');
    }
    return this.audioEngine.getState();
  }

  /**
   * Live mixer patch: master gain and mute (both persisted like the rail's own
   * controls), per-bus gains, panning model. Fields left out are untouched.
   *
   * @throws if the app has not been initialised yet.
   */
  setAudio(patch: AudioPatch): void {
    if (!this.isInitialized || !this.audioEngine) {
      throw new Error('LuxarApp.setAudio called before init()');
    }
    this.audioEngine.setAudio(patch);
  }

  /**
   * Start one sound node by name (its last path segment, or the full path)
   * regardless of its slab audibility. Returns `false` for an unknown name or
   * a clip that has not decoded yet.
   *
   * @throws if the app has not been initialised yet.
   */
  playSound(name: string): boolean {
    if (!this.isInitialized || !this.audioEngine) {
      throw new Error('LuxarApp.playSound called before init()');
    }
    return this.audioEngine.play(name);
  }

  /**
   * Stop one sound node by name with its own fade-out. Returns `false` when
   * nothing by that name was playing.
   *
   * @throws if the app has not been initialised yet.
   */
  stopSound(name: string): boolean {
    if (!this.isInitialized || !this.audioEngine) {
      throw new Error('LuxarApp.stopSound called before init()');
    }
    return this.audioEngine.stop(name);
  }

  /**
   * Resize the viewer to its canvas's current client box. Called
   * automatically when the canvas resizes (via a ResizeObserver); expose it
   * for explicit/programmatic relayout (e.g. right after toggling a host
   * panel synchronously).
   *
   * @throws if the app has not been initialised yet.
   */
  resize(): void {
    if (!this.isInitialized) {
      throw new Error('LuxarApp.resize called before init()');
    }
    this.sceneManager.resizeToCanvas();
  }

  /**
   * Render the current frame to an encoded image Blob (PNG by default).
   * Async because the WebGPU readback path is async.
   *
   * @throws if the app has not been initialised yet, or if encoding fails.
   */
  screenshot(opts?: ScreenshotOptions): Promise<Blob> {
    if (!this.isInitialized) {
      throw new Error('LuxarApp.screenshot called before init()');
    }
    // The capture draws its own pipeline pass, outside the loop. Bring the
    // per-frame view state (clipping planes, LOD selection, depth sort) up to
    // the current camera first: after `setCameraPose()` the loop only runs
    // them at its next animation frame, so without this a screenshot taken
    // right after a camera change used the previous pose's near/far and LOD.
    this.animationController.prepareFrame();
    return captureScreenshot(this.sceneManager, this.overlayManager ?? null, opts);
  }

  /**
   * Dispose all application resources.
   *
   * Tears down the animation loop, scene, input handlers, UI panels, and
   * registered listeners. Idempotent: safe to call repeatedly. After
   * dispose(), the LuxarApp instance is in an uninitialized state — call
   * init() again to re-create resources, or discard the instance.
   */
  dispose(): void {
    // Idempotency: a second dispose() after a successful one is a no-op.
    // Component fields still reference their (already disposed) instances,
    // so without this guard we would call dispose() on disposed components.
    if (this.isDisposed) return;
    // Re-entrance guard: if a beforeunload (or any nested) call fires while
    // we are already tearing down, do nothing.
    if (this.isDisposing) return;
    this.isDisposing = true;
    this.initGeneration++;

    // Flip initialized at entry so any concurrent observer of `app.initialized`
    // sees the correct state from the first instant of teardown, even if
    // teardown throws partway through.
    this.isInitialized = false;
    this.isInitializing = false;

    // Hand the page its own <title> back. The viewer overwrites document.title
    // with the scene's name, which is a mutation of a host-page global: an
    // embedder that removes the viewer would otherwise be left titled after a
    // scene that no longer exists. Restored BEFORE the teardown pipeline so a
    // step that throws partway can't strand it.
    setDocumentTitle(null);

    // Everything the dataset installed — among it the kiosk watchdog, which
    // listens on the canvas and owns a reload timer that would otherwise
    // reload the page after the app is gone.
    this.session.dispose();
    this.kioskInputRestore?.();
    this.kioskInputRestore = null;

    runDisposePipeline({
      events: this.events,
      pickingEvents: this.pickingEvents,
      sceneManager: this.sceneManager,
      animationController: this.animationController,
      audioEngine: this.audioEngine,
      performanceMonitor: this.performanceMonitor,
      adaptiveDPRManager: this.adaptiveDPRManager,
      resolutionIndicator: this.resolutionIndicator,
      inputHandler: this.inputHandler,
      renderingControls: this.renderingControls,
      recordingPanel: this.recordingPanel,
      layersPanel: this.layersPanel,
      controlRail: this.controlRail,
      scaleBar: this.scaleBar,
      colormapLegend: this.colormapLegend,
      overlayManager: this.overlayManager,
      pickingSystem: this.pickingSystem,
      labelLoader: this.labelLoader,
      imageLabelLoader: this.imageLabelLoader,
      keyLoader: this.keyLoader,
      datasetBrowser: this.datasetBrowser,
      clearScaleBar: () => {
        this.scaleBar = undefined;
      },
      clearColormapLegend: () => {
        this.colormapLegend = undefined;
      },
      clearOverlayManager: () => {
        this.overlayManager = undefined;
      },
      clearRecordingPanel: () => {
        this.recordingPanel = undefined;
      },
      clearLayersPanel: () => {
        this.layersPanel = undefined;
      },
      clearControlRail: () => {
        this.controlRail = undefined;
      },
      clearPickingSystem: () => {
        this.pickingSystem = undefined;
      },
      clearLabelLoader: () => {
        this.labelLoader = undefined;
      },
      clearKeyLoader: () => {
        this.keyLoader = undefined;
      },
      clearImageLabelLoader: () => {
        this.imageLabelLoader = undefined;
      },
      clearDatasetBrowser: () => {
        this.datasetBrowser = undefined;
      },
    });

    this.isDisposing = false;
    this.isDisposed = true;
  }

  /** True once {@link dispose} has started — an awaiting init() must bail. */
  private isTornDown(generation: number): boolean {
    return this.isDisposing || this.isDisposed || generation !== this.initGeneration;
  }

  /** Register cleanup owned by this app's current lifetime. */
  onDispose(cleanup: () => void): void {
    this.events.add(cleanup);
  }

  /**
   * Get visibility states of all UI panels for save/restore during recording.
   * Implementation lives in `core/app/viewer-config/panel-visibility.ts`.
   */
  private getPanelVisibilityStates(): Map<string, boolean> {
    return getPanelVisibilityStatesHelper({
      renderingControls: this.renderingControls,
      recordingPanel: this.recordingPanel,
    });
  }

  /**
   * Restore UI panel visibility from a saved state map.
   */
  private restorePanelVisibilityStates(states: Map<string, boolean>): void {
    restorePanelVisibilityStatesHelper(states, {
      renderingControls: this.renderingControls,
      recordingPanel: this.recordingPanel,
    });
  }
}
