import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

const BG_COLOR = 0x050814;
const SEGMENTS_PER_CURVE = 12;
const VERTS_PER_CURVE = SEGMENTS_PER_CURVE * 2;
const MAX_PULSES = 600;
const CLICK_DRAG_THRESHOLD_PX = 5;

const COLOR_POS_SYNAPSE = new THREE.Color('#00e5ff');
const COLOR_NEG_SYNAPSE = new THREE.Color('#ff3b82');

const COLOR_NODE_DORMANT = new THREE.Color('#17254a');
const COLOR_NODE_INPUT = new THREE.Color('#38bdf8');
const COLOR_NODE_HIDDEN = new THREE.Color('#00e5ff');
const COLOR_NODE_OUTPUT = new THREE.Color('#34f5c5');
const COLOR_NODE_NEG = new THREE.Color('#ff3b82');
const COLOR_NODE_HOT = new THREE.Color('#e0faff');
const COLOR_FLARE_POS = new THREE.Color('#80f4ff');
const COLOR_FLARE_NEG = new THREE.Color('#ff80b5');

const COLOR_PULSE_POS = new THREE.Color(0.55, 1.9, 2.35);
const COLOR_PULSE_NEG = new THREE.Color(2.25, 0.55, 1.2);
const COLOR_PULSE_NEG_GOLD = new THREE.Color(2.2, 1.35, 0.5);

export class NeuralScene {
  constructor(container, callbacks = {}) {
    if (!container) {
      throw new Error('NeuralScene requires a valid DOM container element.');
    }

    this.container = container;
    this.callbacks = {
      onNodeHover: typeof callbacks.onNodeHover === 'function' ? callbacks.onNodeHover : null,
      onNodeSelect: typeof callbacks.onNodeSelect === 'function' ? callbacks.onNodeSelect : null,
    };

    this._disposed = false;
    this.network = null;
    this.bloomEnabled = true;
    this.pulseSpeed = 1.0;

    // Network visual state
    this.networkGroup = new THREE.Group();
    this.neuronMeshes = [];
    this.neuronGrid = [];
    this.nodePositions = [];
    this.synapses = [];
    this.synapsesByLayer = [];
    this.nodeSynapses = [];
    this.layerRings = [];
    this.synapseLines = null;
    this.highlightLines = null;
    this.pulseMesh = null;
    this.activePulses = [];

    // Shared network geometries created per build & disposed cleanly
    this._networkResources = {
      geometries: [],
      materials: [],
    };

    // Interaction state
    this.hoveredNode = null;
    this.selectedNode = null;
    this._raycaster = new THREE.Raycaster();
    this._pointerNDC = new THREE.Vector2(-10, -10);
    this._pointerDownPos = null;
    this._isPointerDown = false;
    this._pointerDragged = false;

    // Camera transition state
    this._cameraTransition = null;
    this._defaultCameraPos = new THREE.Vector3(0, 4.2, 20);
    this._defaultTarget = new THREE.Vector3(0, 0, 0);
    this._hasFramedOnce = false;

    // Reusable scratch objects (zero per-frame allocations)
    this._tempVec = new THREE.Vector3();
    this._tempColor = new THREE.Color();
    this._tempMatrix = new THREE.Matrix4();
    this._tempQuat = new THREE.Quaternion();
    this._tempScale = new THREE.Vector3();

    // Timing & FPS tracking
    this._rafId = null;
    this._lastTime = performance.now();
    this._elapsed = 0;
    this._fps = 60;

    const { width, height } = this._getContainerSize();

    // Scene
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(BG_COLOR);
    this.scene.fog = new THREE.FogExp2(BG_COLOR, 0.0145);
    this.scene.add(this.networkGroup);

    // Camera
    this.camera = new THREE.PerspectiveCamera(46, width / height, 0.1, 300);
    this.camera.position.copy(this._defaultCameraPos);

    // Renderer
    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance',
      alpha: false,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(width, height, false);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.1;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;

    const canvas = this.renderer.domElement;
    canvas.style.width = '100%';
    canvas.style.height = '100%';
    canvas.style.display = 'block';
    canvas.style.outline = 'none';
    canvas.style.cursor = 'grab';
    this.container.appendChild(canvas);

    // Post-processing Composer
    this.composer = new EffectComposer(this.renderer);
    this.composer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.composer.setSize(width, height);

    this.renderPass = new RenderPass(this.scene, this.camera);
    this.bloomPass = new UnrealBloomPass(
      new THREE.Vector2(width, height),
      0.62,
      0.42,
      0.24
    );
    this.outputPass = new OutputPass();

    this.composer.addPass(this.renderPass);
    this.composer.addPass(this.bloomPass);
    this.composer.addPass(this.outputPass);

    // OrbitControls
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.autoRotate = true;
    this.controls.autoRotateSpeed = 0.55;
    this.controls.minDistance = 6;
    this.controls.maxDistance = 48;
    this.controls.enablePan = true;
    this.controls.target.copy(this._defaultTarget);

    this._onControlsStart = () => {
      this._cameraTransition = null;
    };
    this.controls.addEventListener('start', this._onControlsStart);

    // Build static cosmic environment & UI reticles
    this._setupLighting();
    this._setupStarfield();
    this._setupReticles();
    this._setupPulsePool();

    // Events & Resize handling
    this._bindEvents();

    // Start animation loop
    this._animate();
  }

  _getContainerSize() {
    const rect = this.container.getBoundingClientRect
      ? this.container.getBoundingClientRect()
      : { width: 0, height: 0 };
    const w = this.container.clientWidth || rect.width || window.innerWidth || 1280;
    const h = this.container.clientHeight || rect.height || window.innerHeight || 720;
    return {
      width: Math.max(1, Math.floor(w)),
      height: Math.max(1, Math.floor(h)),
    };
  }

  _setupLighting() {
    const ambient = new THREE.AmbientLight(0x88a4ff, 0.55);
    this.scene.add(ambient);

    const hemi = new THREE.HemisphereLight(0x7dd3fc, 0x1a1540, 0.45);
    this.scene.add(hemi);

    const keyDir = new THREE.DirectionalLight(0xe0ecff, 1.45);
    keyDir.position.set(12, 18, 16);
    this.scene.add(keyDir);

    const rimCyan = new THREE.PointLight(0x00e5ff, 26, 70, 1.5);
    rimCyan.position.set(-15, 7, -12);
    this.scene.add(rimCyan);

    const rimMagenta = new THREE.PointLight(0xff3b82, 22, 70, 1.5);
    rimMagenta.position.set(15, -7, -11);
    this.scene.add(rimMagenta);

    const frontFill = new THREE.PointLight(0x6366f1, 14, 55, 1.5);
    frontFill.position.set(0, 5, 18);
    this.scene.add(frontFill);
  }

  _createStarTexture() {
    const size = 64;
    const canvas = document.createElement('canvas');
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      const half = size / 2;
      const grad = ctx.createRadialGradient(half, half, 0, half, half, half);
      grad.addColorStop(0.0, 'rgba(255, 255, 255, 1.0)');
      grad.addColorStop(0.28, 'rgba(200, 235, 255, 0.85)');
      grad.addColorStop(0.6, 'rgba(90, 160, 255, 0.25)');
      grad.addColorStop(1.0, 'rgba(0, 0, 0, 0.0)');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, size, size);
    }
    const texture = new THREE.CanvasTexture(canvas);
    texture.needsUpdate = true;
    return texture;
  }

  _setupStarfield() {
    const starCount = 950;
    const positions = new Float32Array(starCount * 3);
    const colors = new Float32Array(starCount * 3);

    const palette = [
      new THREE.Color('#8ec5ff'),
      new THREE.Color('#c4b5fd'),
      new THREE.Color('#67e8f9'),
      new THREE.Color('#f8fafc'),
      new THREE.Color('#f472b6'),
    ];

    // Deterministic LCG for clean reproducible starfield
    let seed = 42197;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };

    for (let i = 0; i < starCount; i++) {
      const r = 22 + rand() * 88;
      const theta = rand() * Math.PI * 2;
      const phi = Math.acos(2 * rand() - 1);

      positions[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      positions[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
      positions[i * 3 + 2] = r * Math.cos(phi);

      const c = palette[Math.floor(rand() * palette.length)];
      const brightness = 0.35 + rand() * 0.65;
      colors[i * 3] = c.r * brightness;
      colors[i * 3 + 1] = c.g * brightness;
      colors[i * 3 + 2] = c.b * brightness;
    }

    const starGeo = new THREE.BufferGeometry();
    starGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    starGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));

    this._starTexture = this._createStarTexture();
    const starMat = new THREE.PointsMaterial({
      size: 0.42,
      map: this._starTexture,
      vertexColors: true,
      transparent: true,
      opacity: 0.72,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      sizeAttenuation: true,
    });

    this.starfield = new THREE.Points(starGeo, starMat);
    this.starfield.frustumCulled = false;
    this.scene.add(this.starfield);
  }

  _setupReticles() {
    // Selection double gyroscopic ring
    this.selectionRing = new THREE.Group();
    this.selectionRing.visible = false;

    const innerGeo = new THREE.TorusGeometry(0.56, 0.022, 12, 48);
    const innerMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(0.45, 1.85, 2.2),
      toneMapped: false,
      transparent: true,
      opacity: 0.95,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this._selectionInnerRing = new THREE.Mesh(innerGeo, innerMat);

    const outerGeo = new THREE.TorusGeometry(0.69, 0.014, 12, 48);
    const outerMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(1.45, 0.75, 2.1),
      toneMapped: false,
      transparent: true,
      opacity: 0.85,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this._selectionOuterRing = new THREE.Mesh(outerGeo, outerMat);
    this._selectionOuterRing.rotation.x = Math.PI / 3;
    this._selectionOuterRing.rotation.y = Math.PI / 5;

    this.selectionRing.add(this._selectionInnerRing, this._selectionOuterRing);
    this.scene.add(this.selectionRing);

    // Subtle hover reticle ring
    const hoverGeo = new THREE.TorusGeometry(0.49, 0.015, 10, 44);
    const hoverMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(0.85, 1.55, 1.9),
      toneMapped: false,
      transparent: true,
      opacity: 0.72,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.hoverRing = new THREE.Mesh(hoverGeo, hoverMat);
    this.hoverRing.visible = false;
    this.scene.add(this.hoverRing);

    this._reticleResources = [
      innerGeo, innerMat,
      outerGeo, outerMat,
      hoverGeo, hoverMat,
    ];
  }

  _setupPulsePool() {
    const pulseGeo = new THREE.SphereGeometry(0.11, 12, 12);
    const pulseMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      toneMapped: false,
      transparent: true,
      opacity: 0.96,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });

    this.pulseMesh = new THREE.InstancedMesh(pulseGeo, pulseMat, MAX_PULSES);
    this.pulseMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.pulseMesh.frustumCulled = false;

    const zeroMatrix = new THREE.Matrix4().makeScale(0, 0, 0);
    const defaultColor = new THREE.Color(1, 1, 1);
    for (let i = 0; i < MAX_PULSES; i++) {
      this.pulseMesh.setMatrixAt(i, zeroMatrix);
      this.pulseMesh.setColorAt(i, defaultColor);
    }
    this.pulseMesh.instanceMatrix.needsUpdate = true;
    if (this.pulseMesh.instanceColor) {
      this.pulseMesh.instanceColor.setUsage(THREE.DynamicDrawUsage);
      this.pulseMesh.instanceColor.needsUpdate = true;
    }
    this.pulseMesh.count = 0;

    this.scene.add(this.pulseMesh);
    this._pulseResources = [pulseGeo, pulseMat];
  }

  _bindEvents() {
    const canvas = this.renderer.domElement;

    this._onResize = () => this._handleResize();
    window.addEventListener('resize', this._onResize);

    if (typeof ResizeObserver !== 'undefined') {
      this._resizeObserver = new ResizeObserver(() => this._handleResize());
      this._resizeObserver.observe(this.container);
    } else {
      this._resizeObserver = null;
    }

    this._onPointerDown = (e) => {
      if (e.button !== 0) return;
      this._isPointerDown = true;
      this._pointerDragged = false;
      this._pointerDownPos = { x: e.clientX, y: e.clientY };
      canvas.style.cursor = 'grabbing';
    };

    this._onPointerMove = (e) => {
      if (this._isPointerDown && this._pointerDownPos) {
        const dist = Math.hypot(
          e.clientX - this._pointerDownPos.x,
          e.clientY - this._pointerDownPos.y
        );
        if (dist >= CLICK_DRAG_THRESHOLD_PX) {
          this._pointerDragged = true;
        }
        return;
      }

      const hit = this._raycastNeuron(e);
      const prev = this.hoveredNode;
      const changed =
        (prev === null && hit !== null) ||
        (prev !== null && hit === null) ||
        (prev !== null &&
          hit !== null &&
          (prev.layerIndex !== hit.layerIndex || prev.nodeIndex !== hit.nodeIndex));

      if (changed) {
        this.hoveredNode = hit;
        canvas.style.cursor = hit ? 'pointer' : 'grab';
        this._updateHoverVisuals();
        this._updateSynapseColors();
        this._updateHighlightLines();
        if (this.callbacks.onNodeHover) {
          this.callbacks.onNodeHover(hit ? { ...hit } : null, {
            x: e.clientX,
            y: e.clientY,
          });
        }
      }
    };

    this._onPointerUp = (e) => {
      if (e.button !== 0) return;
      const downPos = this._pointerDownPos;
      this._isPointerDown = false;
      this._pointerDownPos = null;

      const dist = downPos
        ? Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y)
        : Infinity;

      if (dist < CLICK_DRAG_THRESHOLD_PX) {
        const hit = this._raycastNeuron(e);
        this.setSelectedNode(hit);
        if (this.callbacks.onNodeSelect) {
          this.callbacks.onNodeSelect(hit ? { ...hit } : null);
        }
      }

      canvas.style.cursor = this.hoveredNode ? 'pointer' : 'grab';
    };

    this._onPointerLeave = () => {
      this._isPointerDown = false;
      this._pointerDownPos = null;
      canvas.style.cursor = 'grab';
      if (this.hoveredNode !== null) {
        this.hoveredNode = null;
        this._updateHoverVisuals();
        this._updateSynapseColors();
        this._updateHighlightLines();
        if (this.callbacks.onNodeHover) {
          this.callbacks.onNodeHover(null, { x: 0, y: 0 });
        }
      }
    };

    canvas.addEventListener('pointerdown', this._onPointerDown);
    canvas.addEventListener('pointermove', this._onPointerMove);
    canvas.addEventListener('pointerup', this._onPointerUp);
    canvas.addEventListener('pointerleave', this._onPointerLeave);
  }

  _handleResize() {
    if (this._disposed) return;
    const { width, height } = this._getContainerSize();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();

    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(width, height, false);

    this.composer.setPixelRatio(dpr);
    this.composer.setSize(width, height);
    this.bloomPass.resolution.set(width, height);
  }

  _raycastNeuron(event) {
    if (!this.neuronMeshes.length) return null;
    const rect = this.renderer.domElement.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;

    this._pointerNDC.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    this._pointerNDC.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

    this._raycaster.setFromCamera(this._pointerNDC, this.camera);
    const hits = this._raycaster.intersectObjects(this.neuronMeshes, false);
    if (hits.length > 0) {
      const { layerIndex, nodeIndex } = hits[0].object.userData;
      return { layerIndex, nodeIndex };
    }
    return null;
  }

  _disposeNetworkResources() {
    while (this.networkGroup.children.length > 0) {
      this.networkGroup.remove(this.networkGroup.children[0]);
    }
    for (const geo of this._networkResources.geometries) {
      geo.dispose();
    }
    for (const mat of this._networkResources.materials) {
      mat.dispose();
    }
    this._networkResources.geometries = [];
    this._networkResources.materials = [];

    this.neuronMeshes = [];
    this.neuronGrid = [];
    this.nodePositions = [];
    this.synapses = [];
    this.synapsesByLayer = [];
    this.nodeSynapses = [];
    this.layerRings = [];
    this.synapseLines = null;
    this.highlightLines = null;
    this.activePulses = [];
    if (this.pulseMesh) {
      this.pulseMesh.count = 0;
    }

    this.hoveredNode = null;
    this.selectedNode = null;
    this.selectionRing.visible = false;
    this.hoverRing.visible = false;
  }

  _getWeight(network, layerIdx, fromIdx, toIdx) {
    const weights = network?.weights;
    if (!weights || !weights[layerIdx]) return 0;
    const mat = weights[layerIdx];
    const fromCount = network.layerSizes[layerIdx];
    const toCount = network.layerSizes[layerIdx + 1];

    if (Array.isArray(mat) && Array.isArray(mat[0])) {
      // Standard matrix form: mat[to][from]
      if (mat.length === toCount && mat[0].length === fromCount) {
        return Number(mat[toIdx]?.[fromIdx]) || 0;
      }
      // Transposed form: mat[from][to]
      if (mat.length === fromCount && mat[0].length === toCount) {
        return Number(mat[fromIdx]?.[toIdx]) || 0;
      }
      return Number(mat[toIdx]?.[fromIdx] ?? mat[fromIdx]?.[toIdx] ?? 0) || 0;
    }

    // Flat TypedArray fallback
    if (typeof mat.length === 'number') {
      return Number(mat[toIdx * fromCount + fromIdx]) || 0;
    }
    return 0;
  }

  _getSignal(forwardResult, network, layerIdx, fromIdx, toIdx, weight) {
    const sigLayer = forwardResult?.signals?.[layerIdx];
    if (sigLayer) {
      const fromCount = network.layerSizes[layerIdx];
      const toCount = network.layerSizes[layerIdx + 1];
      if (Array.isArray(sigLayer) && Array.isArray(sigLayer[0])) {
        if (sigLayer.length === toCount && sigLayer[0].length === fromCount) {
          return Number(sigLayer[toIdx]?.[fromIdx]) || 0;
        }
        if (sigLayer.length === fromCount && sigLayer[0].length === toCount) {
          return Number(sigLayer[fromIdx]?.[toIdx]) || 0;
        }
      }
    }
    const activations = forwardResult?.activations || network?.activations;
    const srcAct = Number(activations?.[layerIdx]?.[fromIdx]) || 0;
    return srcAct * weight;
  }

  _computeLayerLayout(layerSizes) {
    const L = layerSizes.length;
    const spacingX = L <= 4 ? 4.8 : Math.max(3.6, 4.8 - (L - 4) * 0.36);
    const positions = [];
    const layerMeta = [];

    for (let l = 0; l < L; l++) {
      const n = layerSizes[l];
      const x = (l - (L - 1) / 2) * spacingX;
      const layerPts = [];
      let maxDist = 0;

      if (n === 1) {
        layerPts.push(new THREE.Vector3(x, 0, 0));
        maxDist = 0.8;
      } else if (n === 2) {
        layerPts.push(new THREE.Vector3(x, 1.35, 0.38));
        layerPts.push(new THREE.Vector3(x, -1.35, -0.38));
        maxDist = Math.hypot(1.35, 0.38);
      } else if (n === 3) {
        // Gentle curved 3D vertical arc
        const ys = [1.85, 0.0, -1.85];
        const zs = [-0.58, 0.76, -0.58];
        for (let i = 0; i < 3; i++) {
          layerPts.push(new THREE.Vector3(x, ys[i], zs[i]));
          maxDist = Math.max(maxDist, Math.hypot(ys[i], zs[i]));
        }
      } else if (n === 4) {
        // Sculpted 3D diamond on the Y-Z plane
        const coords = [
          [2.1, 0.0],
          [0.0, 1.7],
          [-2.1, 0.0],
          [0.0, -1.7],
        ];
        for (let i = 0; i < 4; i++) {
          const [y, z] = coords[i];
          layerPts.push(new THREE.Vector3(x, y, z));
          maxDist = Math.max(maxDist, Math.hypot(y, z));
        }
      } else if (n <= 10) {
        // Balanced circular ring in Y-Z plane with subtle per-layer phase interleave
        const radius = Math.min(3.85, 1.42 + n * 0.24);
        const phase = (l % 2) * (Math.PI / n);
        for (let i = 0; i < n; i++) {
          const angle = (i / n) * Math.PI * 2 + phase;
          const y = Math.cos(angle) * radius;
          const z = Math.sin(angle) * radius;
          layerPts.push(new THREE.Vector3(x, y, z));
        }
        maxDist = radius;
      } else {
        // Concentric double ring in Y-Z plane for dense layers
        const innerCount = Math.max(3, Math.floor(n * 0.35));
        const outerCount = n - innerCount;
        const outerRadius = Math.min(4.6, 2.55 + outerCount * 0.14);
        const innerRadius = outerRadius * 0.48;
        const phase = (l % 2) * (Math.PI / outerCount);

        for (let i = 0; i < outerCount; i++) {
          const angle = (i / outerCount) * Math.PI * 2 + phase;
          layerPts.push(
            new THREE.Vector3(
              x,
              Math.cos(angle) * outerRadius,
              Math.sin(angle) * outerRadius
            )
          );
        }
        for (let i = 0; i < innerCount; i++) {
          const angle = (i / innerCount) * Math.PI * 2 + phase + Math.PI / innerCount;
          layerPts.push(
            new THREE.Vector3(
              x,
              Math.cos(angle) * innerRadius,
              Math.sin(angle) * innerRadius
            )
          );
        }
        maxDist = outerRadius;
      }

      positions.push(layerPts);
      layerMeta.push({
        x,
        radius: Math.max(1.75, maxDist + 0.85),
      });
    }

    return { positions, layerMeta, spacingX };
  }

  buildNetwork(network) {
    if (this._disposed || !network || !Array.isArray(network.layerSizes)) return;

    this._disposeNetworkResources();
    this.network = network;

    const layerSizes = network.layerSizes;
    const L = layerSizes.length;
    if (L === 0) return;

    const { positions, layerMeta } = this._computeLayerLayout(layerSizes);
    this.nodePositions = positions;

    // Shared geometries for neurons & shells
    const coreGeo = new THREE.SphereGeometry(0.34, 28, 28);
    const shellGeo = new THREE.SphereGeometry(0.45, 20, 20);
    this._networkResources.geometries.push(coreGeo, shellGeo);

    // 1. Build Layer Halo Rings & Neurons
    for (let l = 0; l < L; l++) {
      const role = l === 0 ? 'input' : l === L - 1 ? 'output' : 'hidden';
      const meta = layerMeta[l];

      // Subtle glowing circular halo ring in Y-Z plane
      const ringColor =
        role === 'input'
          ? 0x38bdf8
          : role === 'output'
          ? 0x34f5c5
          : 0x6366f1;

      const haloGeo = new THREE.RingGeometry(meta.radius - 0.022, meta.radius + 0.022, 72);
      const haloMat = new THREE.MeshBasicMaterial({
        color: ringColor,
        transparent: true,
        opacity: 0.19,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const haloMesh = new THREE.Mesh(haloGeo, haloMat);
      haloMesh.position.set(meta.x, 0, 0);
      haloMesh.rotation.y = Math.PI / 2;
      this.networkGroup.add(haloMesh);
      this._networkResources.geometries.push(haloGeo);
      this._networkResources.materials.push(haloMat);

      // Outer faint architectural guide circle
      const outerR = meta.radius + 0.28;
      const circlePts = [];
      const segs = 72;
      for (let s = 0; s < segs; s++) {
        const a = (s / segs) * Math.PI * 2;
        circlePts.push(new THREE.Vector3(0, Math.cos(a) * outerR, Math.sin(a) * outerR));
      }
      const guideGeo = new THREE.BufferGeometry().setFromPoints(circlePts);
      const guideMat = new THREE.LineBasicMaterial({
        color: ringColor,
        transparent: true,
        opacity: 0.11,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const guideLoop = new THREE.LineLoop(guideGeo, guideMat);
      guideLoop.position.set(meta.x, 0, 0);
      this.networkGroup.add(guideLoop);
      this._networkResources.geometries.push(guideGeo);
      this._networkResources.materials.push(guideMat);

      this.layerRings.push({ haloMesh, guideLoop, baseOpacity: 0.19, layerIndex: l });

      // Build neurons in this layer
      const row = [];
      const nodeSynRow = [];
      for (let i = 0; i < layerSizes[l]; i++) {
        const pos = positions[l][i];

        const coreMat = new THREE.MeshStandardMaterial({
          color: COLOR_NODE_DORMANT.clone(),
          emissive: COLOR_NODE_DORMANT.clone(),
          emissiveIntensity: 0.45,
          metalness: 0.25,
          roughness: 0.2,
        });
        const coreMesh = new THREE.Mesh(coreGeo, coreMat);
        coreMesh.position.copy(pos);
        coreMesh.userData = { layerIndex: l, nodeIndex: i };
        this.networkGroup.add(coreMesh);

        const shellMat = new THREE.MeshBasicMaterial({
          color: ringColor,
          transparent: true,
          opacity: 0.12,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
          wireframe: true,
        });
        const shellMesh = new THREE.Mesh(shellGeo, shellMat);
        shellMesh.position.copy(pos);
        this.networkGroup.add(shellMesh);

        this._networkResources.materials.push(coreMat, shellMat);
        this.neuronMeshes.push(coreMesh);

        row.push({
          core: coreMesh,
          shell: shellMesh,
          position: pos,
          role,
          activation: 0,
          targetScale: 1.0,
          currentScale: 1.0,
          flareEnergy: 0,
          flareSign: 1,
          phaseOffset: l * 1.13 + i * 0.77,
        });
        nodeSynRow.push([]);
      }
      this.neuronGrid.push(row);
      this.nodeSynapses.push(nodeSynRow);
    }

    // 2. Build Curved Weighted Synapses (batched into one LineSegments)
    this.synapses = [];
    this.synapsesByLayer = [];

    for (let l = 0; l < L - 1; l++) {
      const layerSynapses = [];
      const fromCount = layerSizes[l];
      const toCount = layerSizes[l + 1];

      for (let from = 0; from < fromCount; from++) {
        const start = positions[l][from];
        for (let to = 0; to < toCount; to++) {
          const end = positions[l + 1][to];
          const mid = start.clone().add(end).multiplyScalar(0.5);
          const dist = start.distanceTo(end);

          // Perpendicular outward + subtle swirl arc offset so overlapping curves separate cleanly
          const radial = new THREE.Vector3(0, mid.y, mid.z);
          if (radial.lengthSq() < 1e-4) {
            const angle = (((from * 7 + to * 13 + l * 5) % 12) / 12) * Math.PI * 2;
            radial.set(0, Math.cos(angle), Math.sin(angle));
          } else {
            radial.normalize();
          }
          const swirl = new THREE.Vector3(0, -radial.z, radial.y);
          const swirlSign = ((from + to) % 2 === 0 ? 1 : -1) * (0.045 + ((from * 3 + to) % 3) * 0.02);
          const control = mid
            .clone()
            .addScaledVector(radial, dist * 0.095)
            .addScaledVector(swirl, dist * swirlSign);

          const curve = new THREE.QuadraticBezierCurve3(start, control, end);
          const synIndex = this.synapses.length;
          const syn = {
            index: synIndex,
            layerIndex: l,
            fromIndex: from,
            toIndex: to,
            curve,
            segmentStartVertex: synIndex * VERTS_PER_CURVE,
            weight: this._getWeight(network, l, from, to),
          };

          this.synapses.push(syn);
          layerSynapses.push(syn);
          this.nodeSynapses[l][from].push(synIndex);
          this.nodeSynapses[l + 1][to].push(synIndex);
        }
      }
      this.synapsesByLayer.push(layerSynapses);
    }

    const totalSynapses = this.synapses.length;
    const totalVerts = totalSynapses * VERTS_PER_CURVE;
    const synPositions = new Float32Array(Math.max(3, totalVerts * 3));
    const synColors = new Float32Array(Math.max(3, totalVerts * 3));

    for (let s = 0; s < totalSynapses; s++) {
      const syn = this.synapses[s];
      const pts = syn.curve.getPoints(SEGMENTS_PER_CURVE);
      let vIdx = syn.segmentStartVertex * 3;
      for (let k = 0; k < SEGMENTS_PER_CURVE; k++) {
        const a = pts[k];
        const b = pts[k + 1];
        synPositions[vIdx++] = a.x;
        synPositions[vIdx++] = a.y;
        synPositions[vIdx++] = a.z;
        synPositions[vIdx++] = b.x;
        synPositions[vIdx++] = b.y;
        synPositions[vIdx++] = b.z;
      }
    }

    const synGeo = new THREE.BufferGeometry();
    synGeo.setAttribute('position', new THREE.BufferAttribute(synPositions, 3));
    synGeo.setAttribute('color', new THREE.BufferAttribute(synColors, 3));
    if (totalVerts === 0) {
      synGeo.setDrawRange(0, 0);
    }

    const synMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.72,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });

    this.synapseLines = new THREE.LineSegments(synGeo, synMat);
    this.synapseLines.frustumCulled = false;
    this.networkGroup.add(this.synapseLines);
    this._networkResources.geometries.push(synGeo);
    this._networkResources.materials.push(synMat);

    // 3. Dedicated Highlight Overlay LineSegments (pre-allocated to max node degree)
    let maxDegree = 1;
    for (let l = 0; l < L; l++) {
      for (let i = 0; i < layerSizes[l]; i++) {
        maxDegree = Math.max(maxDegree, this.nodeSynapses[l][i].length);
      }
    }
    const maxHighlightVerts = maxDegree * VERTS_PER_CURVE;
    const hlPositions = new Float32Array(maxHighlightVerts * 3);
    const hlColors = new Float32Array(maxHighlightVerts * 3);

    const hlGeo = new THREE.BufferGeometry();
    const hlPosAttr = new THREE.BufferAttribute(hlPositions, 3);
    hlPosAttr.setUsage(THREE.DynamicDrawUsage);
    const hlColAttr = new THREE.BufferAttribute(hlColors, 3);
    hlColAttr.setUsage(THREE.DynamicDrawUsage);
    hlGeo.setAttribute('position', hlPosAttr);
    hlGeo.setAttribute('color', hlColAttr);
    hlGeo.setDrawRange(0, 0);

    const hlMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.98,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });

    this.highlightLines = new THREE.LineSegments(hlGeo, hlMat);
    this.highlightLines.frustumCulled = false;
    this.highlightLines.renderOrder = 2;
    this.networkGroup.add(this.highlightLines);
    this._networkResources.geometries.push(hlGeo);
    this._networkResources.materials.push(hlMat);

    // Update ideal framing camera coordinates for this architecture
    this._computeDefaultCameraFraming(layerMeta);
    if (!this._hasFramedOnce) {
      this._hasFramedOnce = true;
      this.camera.position.copy(this._defaultCameraPos);
      this.controls.target.copy(this._defaultTarget);
      this.controls.update();
    }

    // Apply initial weights & activations immediately
    this.updateWeightsAndActivations(network);
  }

  _computeDefaultCameraFraming(layerMeta) {
    if (!layerMeta || !layerMeta.length) return;
    const halfSpanX = Math.abs(layerMeta[layerMeta.length - 1].x) + 1.8;
    let maxRadius = 2.0;
    for (const m of layerMeta) {
      maxRadius = Math.max(maxRadius, m.radius);
    }

    const fovRad = THREE.MathUtils.degToRad(this.camera.fov);
    const aspect = Math.max(0.5, this.camera.aspect || 1.6);
    const fitHeight = (maxRadius * 2.35) / (2 * Math.tan(fovRad / 2));
    const fitWidth = (halfSpanX * 2.15) / (2 * Math.tan(fovRad / 2) * aspect);
    const dist = THREE.MathUtils.clamp(Math.max(fitHeight, fitWidth, 12.5), 11, 36);

    this._defaultCameraPos.set(dist * 0.14, dist * 0.22, dist * 0.96);
    this._defaultTarget.set(0, 0, 0);
  }

  _networkStructureMatches(network) {
    if (!network || !Array.isArray(network.layerSizes)) return false;
    if (network.layerSizes.length !== this.neuronGrid.length) return false;
    for (let l = 0; l < network.layerSizes.length; l++) {
      if (network.layerSizes[l] !== this.neuronGrid[l].length) return false;
    }
    return true;
  }

  updateWeightsAndActivations(network, overrideActivations = null) {
    if (this._disposed) return;
    const net = network || this.network;
    if (!net) return;

    if (!this._networkStructureMatches(net)) {
      this.buildNetwork(net);
      return;
    }

    if (network) {
      this.network = network;
    }

    const activations = overrideActivations || net.activations;

    // 1. Update neurons from activations
    for (let l = 0; l < this.neuronGrid.length; l++) {
      const layerActs = activations?.[l];
      for (let i = 0; i < this.neuronGrid[l].length; i++) {
        const node = this.neuronGrid[l][i];
        const rawAct = Number(layerActs?.[i]) || 0;
        node.activation = rawAct;

        const mag = Math.min(1, Math.abs(rawAct));
        node.targetScale = 0.88 + Math.pow(mag, 0.85) * 0.34;
        this._applyNeuronMaterial(node);
      }
    }

    // 2. Refresh cached synapse weights & vertex colors
    for (let s = 0; s < this.synapses.length; s++) {
      const syn = this.synapses[s];
      syn.weight = this._getWeight(net, syn.layerIndex, syn.fromIndex, syn.toIndex);
    }

    this._updateSynapseColors();
    this._updateHighlightLines();
  }

  _applyNeuronMaterial(node) {
    const rawAct = node.activation;
    const mag = Math.min(1, Math.abs(rawAct));
    const shaped = Math.pow(mag, 0.82);
    const flare = node.flareEnergy;

    const roleColor =
      node.role === 'input'
        ? COLOR_NODE_INPUT
        : node.role === 'output'
        ? COLOR_NODE_OUTPUT
        : COLOR_NODE_HIDDEN;

    const activeTint = rawAct < -0.02 ? COLOR_NODE_NEG : roleColor;

    // Base diffuse color
    const mat = node.core.material;
    mat.color.copy(COLOR_NODE_DORMANT).lerp(activeTint, 0.25 + shaped * 0.65);

    // Emissive color & intensity (combining activation + transient pulse flare)
    mat.emissive.copy(COLOR_NODE_DORMANT).lerp(activeTint, 0.32 + shaped * 0.68);
    if (shaped > 0.72) {
      mat.emissive.lerp(COLOR_NODE_HOT, (shaped - 0.72) * 1.4);
    }
    if (flare > 0.01) {
      const flareCol = node.flareSign < 0 ? COLOR_FLARE_NEG : COLOR_FLARE_POS;
      mat.emissive.lerp(flareCol, Math.min(0.85, flare * 0.75));
    }

    mat.emissiveIntensity = 0.28 + shaped * 1.55 + flare * 2.15;

    // Outer energy wireframe shell
    const shellMat = node.shell.material;
    shellMat.color.copy(activeTint);
    if (flare > 0.01) {
      shellMat.color.lerp(COLOR_NODE_HOT, flare * 0.6);
    }
    shellMat.opacity = 0.08 + shaped * 0.22 + flare * 0.35;
  }

  _updateSynapseColors() {
    if (!this.synapseLines || !this.synapses.length) return;

    const colorAttr = this.synapseLines.geometry.attributes.color;
    const arr = colorAttr.array;
    const focus = this.hoveredNode || this.selectedNode;

    let focusSet = null;
    if (focus && this.nodeSynapses[focus.layerIndex]?.[focus.nodeIndex]) {
      focusSet = new Set(this.nodeSynapses[focus.layerIndex][focus.nodeIndex]);
    }

    for (let s = 0; s < this.synapses.length; s++) {
      const syn = this.synapses[s];
      const w = syn.weight;
      const baseColor = w >= 0 ? COLOR_POS_SYNAPSE : COLOR_NEG_SYNAPSE;

      const absW = Math.abs(w);
      const strength = Math.min(1, absW / 1.75);
      let brightness = 0.045 + Math.pow(strength, 0.85) * 0.76;

      if (focusSet) {
        brightness *= focusSet.has(s) ? 0.45 : 0.18;
      }

      const r = baseColor.r * brightness;
      const g = baseColor.g * brightness;
      const b = baseColor.b * brightness;

      let idx = syn.segmentStartVertex * 3;
      const endIdx = idx + VERTS_PER_CURVE * 3;
      while (idx < endIdx) {
        arr[idx++] = r;
        arr[idx++] = g;
        arr[idx++] = b;
      }
    }

    colorAttr.needsUpdate = true;
  }

  _updateHighlightLines() {
    if (!this.highlightLines) return;
    const geo = this.highlightLines.geometry;
    const focus = this.hoveredNode || this.selectedNode;

    if (!focus) {
      geo.setDrawRange(0, 0);
      return;
    }

    const synIndices = this.nodeSynapses[focus.layerIndex]?.[focus.nodeIndex];
    if (!synIndices || synIndices.length === 0) {
      geo.setDrawRange(0, 0);
      return;
    }

    const posAttr = geo.attributes.position;
    const colAttr = geo.attributes.color;
    const posArr = posAttr.array;
    const colArr = colAttr.array;
    const synPosArr = this.synapseLines.geometry.attributes.position.array;

    let outVert = 0;
    const maxVerts = posAttr.count;

    for (let k = 0; k < synIndices.length; k++) {
      if (outVert + VERTS_PER_CURVE > maxVerts) break;

      const syn = this.synapses[synIndices[k]];
      const isOutgoing =
        syn.layerIndex === focus.layerIndex && syn.fromIndex === focus.nodeIndex;
      const w = syn.weight;
      const baseColor = w >= 0 ? COLOR_POS_SYNAPSE : COLOR_NEG_SYNAPSE;
      const strength = Math.min(1, Math.abs(w) / 1.5);
      const baseBoost = 0.7 + strength * 0.95;

      const srcOffset = syn.segmentStartVertex * 3;
      const dstOffset = outVert * 3;

      // Copy precomputed curve segment positions directly
      for (let m = 0; m < VERTS_PER_CURVE * 3; m++) {
        posArr[dstOffset + m] = synPosArr[srcOffset + m];
      }

      // Subtle brightness gradient emphasizing flow near the focused neuron
      for (let seg = 0; seg < SEGMENTS_PER_CURVE; seg++) {
        const t0 = seg / SEGMENTS_PER_CURVE;
        const t1 = (seg + 1) / SEGMENTS_PER_CURVE;
        const g0 = isOutgoing ? 1.18 - t0 * 0.35 : 0.83 + t0 * 0.35;
        const g1 = isOutgoing ? 1.18 - t1 * 0.35 : 0.83 + t1 * 0.35;

        const cIdx = (outVert + seg * 2) * 3;
        const m0 = baseBoost * g0;
        const m1 = baseBoost * g1;

        colArr[cIdx] = Math.min(1.6, baseColor.r * m0 + 0.14);
        colArr[cIdx + 1] = Math.min(1.6, baseColor.g * m0 + 0.14);
        colArr[cIdx + 2] = Math.min(1.6, baseColor.b * m0 + 0.14);

        colArr[cIdx + 3] = Math.min(1.6, baseColor.r * m1 + 0.14);
        colArr[cIdx + 4] = Math.min(1.6, baseColor.g * m1 + 0.14);
        colArr[cIdx + 5] = Math.min(1.6, baseColor.b * m1 + 0.14);
      }

      outVert += VERTS_PER_CURVE;
    }

    posAttr.needsUpdate = true;
    colAttr.needsUpdate = true;
    geo.setDrawRange(0, outVert);
  }

  _updateHoverVisuals() {
    if (this.hoveredNode) {
      const node = this.neuronGrid[this.hoveredNode.layerIndex]?.[this.hoveredNode.nodeIndex];
      if (node) {
        this.hoverRing.position.copy(node.position);
        this.hoverRing.visible = true;
        return;
      }
    }
    this.hoverRing.visible = false;
  }

  _updateSelectionVisuals() {
    if (this.selectedNode) {
      const node = this.neuronGrid[this.selectedNode.layerIndex]?.[this.selectedNode.nodeIndex];
      if (node) {
        this.selectionRing.position.copy(node.position);
        this.selectionRing.visible = true;
        return;
      }
    }
    this.selectionRing.visible = false;
  }

  triggerPulse(forwardResult) {
    if (this._disposed || !this.network || !this.synapsesByLayer.length) return;

    // Sync visuals with latest activations if provided in forwardResult
    const overrideActs = Array.isArray(forwardResult?.activations)
      ? forwardResult.activations
      : null;
    this.updateWeightsAndActivations(this.network, overrideActs);

    const activations = overrideActs || this.network.activations;

    // Immediate gentle ignition flare on input layer neurons
    const inputLayer = this.neuronGrid[0];
    if (inputLayer) {
      for (let i = 0; i < inputLayer.length; i++) {
        const val = Number(activations?.[0]?.[i]) || 0;
        const mag = Math.min(1, Math.abs(val));
        inputLayer[i].flareEnergy = Math.max(inputLayer[i].flareEnergy, 0.35 + mag * 0.65);
        inputLayer[i].flareSign = val < 0 ? -1 : 1;
      }
    }

    const numEdgeLayers = this.synapsesByLayer.length;
    const totalEdges = this.synapses.length;
    const denseNetwork = totalEdges > 220;
    const perLayerBudget = denseNetwork
      ? Math.max(12, Math.floor(220 / Math.max(1, numEdgeLayers)))
      : Infinity;

    const speed = Math.max(0.2, this.pulseSpeed);
    const staggerStep = 0.35 / speed;
    const baseDuration = 0.44 / speed;

    for (let l = 0; l < numEdgeLayers; l++) {
      const layerSyns = this.synapsesByLayer[l];
      if (!layerSyns || !layerSyns.length) continue;

      const candidates = [];
      for (let i = 0; i < layerSyns.length; i++) {
        const syn = layerSyns[i];
        const signal = this._getSignal(
          forwardResult,
          this.network,
          l,
          syn.fromIndex,
          syn.toIndex,
          syn.weight
        );
        const absSig = Math.abs(signal);
        if (absSig > 0.015) {
          candidates.push({ syn, signal, absSig });
        }
      }

      // Fallback if all inputs are near zero: still visualize top weighted paths subtly
      if (candidates.length === 0) {
        for (let i = 0; i < layerSyns.length; i++) {
          const syn = layerSyns[i];
          const absW = Math.abs(syn.weight);
          if (absW > 0.05) {
            candidates.push({ syn, signal: syn.weight * 0.25, absSig: absW * 0.25 });
          }
        }
      }

      if (denseNetwork && candidates.length > perLayerBudget) {
        candidates.sort((a, b) => b.absSig - a.absSig);
        candidates.length = perLayerBudget;
      }

      const layerDelay = l * staggerStep;
      for (let i = 0; i < candidates.length; i++) {
        const { syn, signal, absSig } = candidates[i];
        if (this.activePulses.length >= MAX_PULSES) {
          // Drop oldest pulse to make room while keeping pool bounded
          this.activePulses.shift();
        }
        const jitter = 0.92 + ((syn.fromIndex * 11 + syn.toIndex * 7) % 9) * 0.02;
        this.activePulses.push({
          synapse: syn,
          delay: layerDelay,
          elapsed: 0,
          duration: baseDuration * jitter,
          signal,
          magnitude: Math.min(1, absSig / 1.4),
          flared: false,
        });
      }
    }
  }

  setSelectedNode(nodeRef) {
    if (this._disposed) return;
    if (
      nodeRef &&
      typeof nodeRef.layerIndex === 'number' &&
      typeof nodeRef.nodeIndex === 'number' &&
      this.neuronGrid[nodeRef.layerIndex]?.[nodeRef.nodeIndex]
    ) {
      this.selectedNode = {
        layerIndex: nodeRef.layerIndex,
        nodeIndex: nodeRef.nodeIndex,
      };
    } else {
      this.selectedNode = null;
    }

    this._updateSelectionVisuals();
    this._updateSynapseColors();
    this._updateHighlightLines();
  }

  setAutoRotate(enabled) {
    if (this._disposed) return;
    this.controls.autoRotate = Boolean(enabled);
  }

  setBloomEnabled(enabled) {
    if (this._disposed) return;
    this.bloomEnabled = Boolean(enabled);
  }

  setPulseSpeed(multiplier) {
    if (this._disposed) return;
    const val = Number(multiplier);
    if (Number.isFinite(val) && val > 0) {
      this.pulseSpeed = THREE.MathUtils.clamp(val, 0.2, 4.0);
    }
  }

  resetCamera() {
    if (this._disposed) return;
    this._cameraTransition = {
      elapsed: 0,
      duration: 0.72,
      startPos: this.camera.position.clone(),
      endPos: this._defaultCameraPos.clone(),
      startTarget: this.controls.target.clone(),
      endTarget: this._defaultTarget.clone(),
    };
  }

  getRenderStats() {
    return {
      nodeCount: this.neuronMeshes.length,
      synapseCount: this.synapses.length,
      activePulses: this.activePulses.length,
      fps: Math.round(this._fps),
    };
  }

  _updatePulses(dt) {
    if (!this.pulseMesh) return;

    let instanceCount = 0;
    const pulses = this.activePulses;

    for (let i = pulses.length - 1; i >= 0; i--) {
      const p = pulses[i];

      if (p.delay > 0) {
        p.delay -= dt;
        continue;
      }

      p.elapsed += dt;
      const t = p.elapsed / p.duration;

      if (!p.flared && t >= 0.9) {
        p.flared = true;
        const targetLayer = p.synapse.layerIndex + 1;
        const targetNode = this.neuronGrid[targetLayer]?.[p.synapse.toIndex];
        if (targetNode) {
          targetNode.flareEnergy = Math.max(
            targetNode.flareEnergy,
            0.45 + p.magnitude * 0.55
          );
          targetNode.flareSign = p.signal < 0 ? -1 : 1;
        }
      }

      if (t >= 1.0) {
        pulses.splice(i, 1);
        continue;
      }

      if (instanceCount >= MAX_PULSES) continue;

      // Smooth ease-in-out position along exact synapse QuadraticBezierCurve3
      const eased = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
      p.synapse.curve.getPoint(eased, this._tempVec);

      // Smooth scale envelope
      const envelope = Math.sin(t * Math.PI);
      const scale = Math.max(0.01, envelope * (0.68 + p.magnitude * 0.85));
      this._tempScale.set(scale, scale, scale);
      this._tempMatrix.compose(this._tempVec, this._tempQuat, this._tempScale);
      this.pulseMesh.setMatrixAt(instanceCount, this._tempMatrix);

      // Vivid HDR pulse color (cyan-white for positive, hot magenta-gold for negative)
      if (p.signal >= 0) {
        this._tempColor.copy(COLOR_PULSE_POS);
        const boost = 0.85 + p.magnitude * 0.45;
        this._tempColor.multiplyScalar(boost);
      } else {
        this._tempColor
          .copy(COLOR_PULSE_NEG)
          .lerp(COLOR_PULSE_NEG_GOLD, p.magnitude * 0.42);
        const boost = 0.85 + p.magnitude * 0.45;
        this._tempColor.multiplyScalar(boost);
      }
      this.pulseMesh.setColorAt(instanceCount, this._tempColor);

      instanceCount++;
    }

    this.pulseMesh.count = instanceCount;
    if (instanceCount > 0) {
      this.pulseMesh.instanceMatrix.needsUpdate = true;
      if (this.pulseMesh.instanceColor) {
        this.pulseMesh.instanceColor.needsUpdate = true;
      }
    }
  }

  _updateNeuronsAndAtmosphere(dt) {
    const time = this._elapsed;

    // Gentle drift on cosmic starfield
    if (this.starfield) {
      this.starfield.rotation.y += dt * 0.012;
      this.starfield.rotation.x += dt * 0.004;
    }

    // Subtle breathing on layer guide rings
    for (let i = 0; i < this.layerRings.length; i++) {
      const ring = this.layerRings[i];
      ring.haloMesh.material.opacity =
        ring.baseOpacity + Math.sin(time * 1.1 + ring.layerIndex * 0.9) * 0.035;
    }

    // Smooth neuron scale, organic idle breathing, and flare decay
    const scaleLerp = 1 - Math.exp(-dt * 10);
    const flareDecay = Math.exp(-dt * 3.4);

    for (let l = 0; l < this.neuronGrid.length; l++) {
      const row = this.neuronGrid[l];
      for (let i = 0; i < row.length; i++) {
        const node = row[i];
        const prevFlare = node.flareEnergy;

        if (node.flareEnergy > 0.001) {
          node.flareEnergy *= flareDecay;
          if (node.flareEnergy < 0.004) node.flareEnergy = 0;
        }

        const breathe = Math.sin(time * 1.8 + node.phaseOffset) * 0.025;
        const desiredScale = node.targetScale + node.flareEnergy * 0.32 + breathe;
        node.currentScale += (desiredScale - node.currentScale) * scaleLerp;

        node.core.scale.setScalar(node.currentScale);
        node.shell.scale.setScalar(node.currentScale * (1.02 + node.flareEnergy * 0.14));
        node.shell.rotation.y += dt * 0.35;
        node.shell.rotation.x += dt * 0.18;

        if (prevFlare > 0.001) {
          this._applyNeuronMaterial(node);
        }
      }
    }

    // Animate selection & hover reticles
    if (this.selectionRing.visible) {
      this._selectionInnerRing.rotation.z += dt * 0.85;
      this._selectionInnerRing.rotation.y += dt * 0.55;
      this._selectionOuterRing.rotation.x -= dt * 0.65;
      this._selectionOuterRing.rotation.z -= dt * 0.4;
      const pulse = 1 + Math.sin(time * 3.6) * 0.04;
      this.selectionRing.scale.setScalar(pulse);
    }

    if (this.hoverRing.visible) {
      this.hoverRing.lookAt(this.camera.position);
      this.hoverRing.rotateZ(time * 0.4);
    }

    // Smooth camera reset transition
    if (this._cameraTransition) {
      const tr = this._cameraTransition;
      tr.elapsed += dt;
      const rawT = Math.min(1, tr.elapsed / tr.duration);
      const easeOut = 1 - Math.pow(1 - rawT, 3);

      this.camera.position.lerpVectors(tr.startPos, tr.endPos, easeOut);
      this.controls.target.lerpVectors(tr.startTarget, tr.endTarget, easeOut);

      if (rawT >= 1) {
        this._cameraTransition = null;
      }
    }
  }

  _animate() {
    if (this._disposed) return;

    this._rafId = requestAnimationFrame(() => this._animate());

    const now = performance.now();
    const rawDt = (now - this._lastTime) / 1000;
    this._lastTime = now;

    if (rawDt > 0.0005 && rawDt < 1.0) {
      const instantFps = 1 / rawDt;
      this._fps = this._fps * 0.9 + instantFps * 0.1;
    }

    const dt = Math.min(Math.max(rawDt, 0.001), 0.1);
    this._elapsed += dt;

    this._updatePulses(dt);
    this._updateNeuronsAndAtmosphere(dt);
    this.controls.update();

    if (this.bloomEnabled) {
      this.composer.render();
    } else {
      this.renderer.render(this.scene, this.camera);
    }
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;

    if (this._rafId !== null) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }

    window.removeEventListener('resize', this._onResize);
    if (this._resizeObserver) {
      this._resizeObserver.disconnect();
      this._resizeObserver = null;
    }

    const canvas = this.renderer.domElement;
    canvas.removeEventListener('pointerdown', this._onPointerDown);
    canvas.removeEventListener('pointermove', this._onPointerMove);
    canvas.removeEventListener('pointerup', this._onPointerUp);
    canvas.removeEventListener('pointerleave', this._onPointerLeave);

    this.controls.removeEventListener('start', this._onControlsStart);
    this.controls.dispose();

    this._disposeNetworkResources();

    if (this.starfield) {
      this.starfield.geometry.dispose();
      this.starfield.material.dispose();
      this.scene.remove(this.starfield);
    }
    if (this._starTexture) {
      this._starTexture.dispose();
      this._starTexture = null;
    }

    if (this._reticleResources) {
      for (const res of this._reticleResources) {
        res.dispose();
      }
      this._reticleResources = [];
    }
    this.scene.remove(this.selectionRing);
    this.scene.remove(this.hoverRing);

    if (this._pulseResources) {
      for (const res of this._pulseResources) {
        res.dispose();
      }
      this._pulseResources = [];
    }
    if (this.pulseMesh) {
      this.scene.remove(this.pulseMesh);
    }

    if (this.bloomPass && typeof this.bloomPass.dispose === 'function') {
      this.bloomPass.dispose();
    }
    if (this.outputPass && typeof this.outputPass.dispose === 'function') {
      this.outputPass.dispose();
    }
    if (this.composer && typeof this.composer.dispose === 'function') {
      this.composer.dispose();
    }

    this.renderer.dispose();
    if (canvas.parentNode) {
      canvas.parentNode.removeChild(canvas);
    }
  }
}
