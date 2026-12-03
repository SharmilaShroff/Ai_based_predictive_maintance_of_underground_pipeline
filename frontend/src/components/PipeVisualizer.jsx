import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import './PipeVisualizer.css';

/**
 * PipeVisualizer – Realistic Industrial 3D Pipeline Simulation
 * Exact reproduction of user target reference:
 *   1. Clean presentation without top title box and without bottom color legend.
 *   2. Dynamic section count based directly on input/diagnostic sections.
 *   3. Accurate Section Labels: Displays all active faults per section (e.g. SEC 2: CORROSION + LEAKAGE + BLOCKAGE).
 *   4. Prominent, Crystal-Clear Blockage Rock: Rugged cuboid quarry stone boulder with illuminated planar facets, perfectly visible inside the transparent pipe.
 *   5. Percentage-Reactive Defect Extents:
 *      - Blockage size, height, and stone volume scale directly with blockage %.
 *      - Corrosion flake density, crust thickness, and ceiling coverage scale directly with corrosion %.
 *      - Leakage jet thickness, crack aperture, pool radius, and splash intensity scale directly with leakage %.
 *   6. Dark Brown Corrosion: Anchored along the front-facing ceiling wall, fully visible to the audience in all sections (including full-pipe inlet).
 *   7. Continuous Horizontal Fluid Dynamics with downstream depletion.
 */
export default function PipeVisualizer({
  sections = [],
  results = [],
  pipelineType = 'water',
  onSelectSection,
}) {
  const mountRef = useRef(null);
  const [hoveredSec, setHoveredSec] = useState(null);
  const [tooltipPos, setTooltipPos] = useState({ x: 0, y: 0 });

  const rawData = results && results.length > 0 ? results : sections || [];
  const numSecs = Math.max(1, rawData.length > 0 ? rawData.length : 3);

  // ── 1. Diagnostic Data & Fault Parsing ──
  const sectionStates = [];
  const hasDiagnosticData = rawData.some(
    (r) =>
      (r.active_faults && r.active_faults.length > 0) ||
      (r.status && r.status !== 'normal') ||
      r.is_leakage ||
      r.is_blockage ||
      r.is_corrosion
  );

  for (let i = 0; i < numSecs; i++) {
    const res = rawData[i] || {};

    const activeFaults = Array.isArray(res.active_faults)
      ? res.active_faults
      : typeof res.status_label === 'string' && res.status_label !== 'Normal'
      ? res.status_label.split(' + ')
      : typeof res.status === 'string' && res.status !== 'normal'
      ? [res.status.charAt(0).toUpperCase() + res.status.slice(1)]
      : [];

    let isLeak = false;
    let isBlock = false;
    let isCorr = false;

    if (hasDiagnosticData) {
      if (activeFaults.some((f) => f.toLowerCase().includes('leak')) || !!res.is_leakage) isLeak = true;
      if (activeFaults.some((f) => f.toLowerCase().includes('block')) || !!res.is_blockage) isBlock = true;
      if (activeFaults.some((f) => f.toLowerCase().includes('corr')) || !!res.is_corrosion) isCorr = true;
    } else {
      // Default demo inspo matching the reference when starting up or no faults loaded
      if (numSecs === 3) {
        if (i === 0) {
          isLeak = true;
          isCorr = true;
        } else if (i === 1) {
          isBlock = true;
        } else if (i === 2) {
          isCorr = true;
        }
      } else if (numSecs === 2) {
        if (i === 0) {
          isLeak = true;
          isCorr = true;
        } else {
          isBlock = true;
        }
      } else {
        isLeak = true;
      }
    }

    const isNormal = !isLeak && !isBlock && !isCorr;

    const phys = res.physical_extents || {};
    let leakPct = 0;
    if (phys.leakage_pct !== undefined && phys.leakage_pct !== null) {
      leakPct = Number(phys.leakage_pct);
    } else if (res.leakage_extent_pct !== undefined && res.leakage_extent_pct !== null) {
      leakPct = Number(res.leakage_extent_pct);
    } else if (isLeak) {
      if (res.deltas?.dq_from_prev && res.parameters?.flow_rate) {
        const dropRatio = (res.deltas.dq_from_prev / (res.parameters.flow_rate + res.deltas.dq_from_prev)) * 100;
        leakPct = dropRatio > 50 ? 60.0 : 20.0;
      } else {
        leakPct = 20.0; // standard physical leakage (0 to 50% range => 3/4 downstream height)
      }
    }

    let blockPct = 0;
    if (phys.blockage_pct !== undefined && phys.blockage_pct !== null) {
      blockPct = Number(phys.blockage_pct);
    } else if (res.blockage_extent_pct !== undefined && res.blockage_extent_pct !== null) {
      blockPct = Number(res.blockage_extent_pct);
    } else if (isBlock) {
      blockPct = 85.0; // standard physical blockage (> 50% and < 100% => strictly 3/4 pipe)
    }

    let corrPct =
      phys.corrosion_pct !== undefined && phys.corrosion_pct !== null
        ? Number(phys.corrosion_pct)
        : (res.deltas?.wall_loss_pct !== undefined && res.deltas?.wall_loss_pct !== null)
        ? Number(res.deltas.wall_loss_pct)
        : res.corrosion_extent_pct !== undefined && res.corrosion_extent_pct !== null
        ? Number(res.corrosion_extent_pct)
        : (isCorr ? 50 : 0);

    // Build complete fault label including ALL active defects
    const faultParts = [];
    if (isCorr) faultParts.push('CORROSION');
    if (isLeak) faultParts.push('LEAKAGE');
    if (isBlock) faultParts.push('BLOCKAGE');

    const labelText = faultParts.length > 0 ? faultParts.join(' + ') : 'NORMAL';

    let primaryColor = '#10B981';
    let primaryBg = 'rgba(236, 253, 245, 0.95)';
    let borderColor = 'rgba(167, 243, 208, 0.9)';

    if (faultParts.length >= 2) {
      primaryColor = '#EF4444';
      primaryBg = 'rgba(254, 242, 242, 0.95)';
      borderColor = 'rgba(254, 202, 202, 0.9)';
    } else if (isLeak) {
      primaryColor = '#0284C7';
      primaryBg = 'rgba(239, 246, 255, 0.95)';
      borderColor = 'rgba(191, 219, 254, 0.9)';
    } else if (isBlock) {
      primaryColor = '#D97706';
      primaryBg = 'rgba(254, 243, 199, 0.95)';
      borderColor = 'rgba(253, 230, 138, 0.9)';
    } else if (isCorr) {
      primaryColor = '#9A3412';
      primaryBg = 'rgba(255, 237, 213, 0.95)';
      borderColor = 'rgba(254, 215, 170, 0.9)';
    }

    sectionStates.push({
      index: i,
      res,
      activeFaults,
      isNormal,
      isLeak,
      isBlock,
      isCorr,
      leakPct,
      blockPct,
      corrPct,
      primaryColor,
      primaryBg,
      borderColor,
      labelText,
    });
  }

  // Calculate downstream fluid height fraction strictly per user directives:
  // - Section 0 (Inlet): 1.0 (Full pipeline)
  // - Subsequent sections:
  //   * If previous section had 100% blockage: 0.0 (no flow outside that section, completely dry)
  //   * If previous section had leakage:
  //       - leakPct <= 50%: height is 3/4 (0.75) of the pipeline
  //       - leakPct > 50%: height is 1/4 (0.25) of the pipeline
  //   * If previous section had blockage (< 100%):
  //       - blockPct <= 50%: height is 3/4 (0.75) of the pipeline
  //       - blockPct > 50%: height is 1/2 (0.50) of the pipeline
  //   * Otherwise: 1.0 (Full pipeline)
  sectionStates.forEach((sec, idx) => {
    if (idx === 0) {
      sec.fluidHeightRatio = 1.0;
    } else {
      const prev = sectionStates[idx - 1];
      if (prev.isBlock && prev.blockPct >= 100) {
        sec.fluidHeightRatio = 0.0; // 100% blockage: no flow outside that section
      } else if (prev.isLeak) {
        sec.fluidHeightRatio = prev.leakPct <= 50 ? 0.75 : 0.25;
      } else if (prev.isBlock) {
        sec.fluidHeightRatio = prev.blockPct <= 50 ? 0.75 : 0.50;
      } else {
        sec.fluidHeightRatio = prev.fluidHeightRatio !== undefined ? prev.fluidHeightRatio : 1.0;
      }
    }
  });

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    let width = container.clientWidth || 1024;
    let height = container.clientHeight || 360;

    // ── 2. Three.js Scene Setup (Clean studio environment) ──
    const scene = new THREE.Scene();
    scene.background = null;

    const camera = new THREE.PerspectiveCamera(26, width / height, 0.1, 1000);
    camera.position.set(0, -0.05, 15.0);
    camera.lookAt(0, -0.05, 0);

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      powerPreference: 'high-performance',
    });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0x000000, 0);
    renderer.shadowMap.enabled = false;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.10;
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    // ── 3. Balanced Studio Lighting with Enhanced Specular Contrast ──
    const pmremGen = new THREE.PMREMGenerator(renderer);
    pmremGen.compileEquirectangularShader();

    const envScene = new THREE.Scene();
    envScene.background = new THREE.Color(0x0d1520);

    const keyReflect = new THREE.Mesh(
      new THREE.PlaneGeometry(60, 10),
      new THREE.MeshBasicMaterial({ color: 0xffffff })
    );
    keyReflect.position.set(0, 12, 8);
    keyReflect.rotation.x = Math.PI * 0.35;
    envScene.add(keyReflect);

    const blueHorizon = new THREE.Mesh(
      new THREE.PlaneGeometry(60, 8),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8 })
    );
    blueHorizon.position.set(0, -4, 10);
    envScene.add(blueHorizon);

    const envRenderTarget = pmremGen.fromScene(envScene);
    const envMap = envRenderTarget.texture;
    pmremGen.dispose();
    scene.environment = envMap;

    // Ambient light
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.65);
    scene.add(ambientLight);

    // Key Directional Sun Light
    const sunLight = new THREE.DirectionalLight(0xffffff, 2.0);
    sunLight.position.set(10, 14, 12);
    scene.add(sunLight);

    // Front specular fill to illuminate inside rocks & facets brightly
    const frontFillLight = new THREE.DirectionalLight(0xffffff, 1.2);
    frontFillLight.position.set(0, 2, 14);
    scene.add(frontFillLight);

    // Cyan Rim Light for Glass & Water Contour
    const rimLight = new THREE.DirectionalLight(0x7dd3fc, 1.1);
    rimLight.position.set(-12, 6, -8);
    scene.add(rimLight);

    // ── 4. Dimensions & Dynamic Section Layout ──
    const pipelineGroup = new THREE.Group();
    scene.add(pipelineGroup);

    const outerGlassRadius = 1.95;
    const innerGlassRadius = 1.82;
    const baseFluidRadius = 1.78;

    const totalPipelineWidth = 17.6;
    const secW_3d = totalPipelineWidth / numSecs;
    const sectionLength = secW_3d - 0.20;
    const sectionCoords = Array.from(
      { length: numSecs },
      (_, idx) => -totalPipelineWidth / 2 + secW_3d * (idx + 0.5)
    );

    // Responsive Camera Auto-Fit
    const updateCameraFit = () => {
      if (!container) return;
      const w = container.clientWidth || 1024;
      const h = container.clientHeight || 360;
      const aspect = w / h;
      camera.aspect = aspect;

      const targetWidth = totalPipelineWidth + 2.8;
      const targetHeight = 5.6;

      const vFovRad = (camera.fov * Math.PI) / 180;
      const hFovRad = 2 * Math.atan(Math.tan(vFovRad / 2) * aspect);

      const reqZ_W = targetWidth / 2 / Math.tan(hFovRad / 2);
      const reqZ_H = targetHeight / 2 / Math.tan(vFovRad / 2);

      camera.position.z = Math.max(14.5, Math.max(reqZ_W, reqZ_H));
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    updateCameraFit();

    // ── 5. Materials ──
    // Realistic Transparent Glass Cylinder
    const glassMat = new THREE.MeshPhysicalMaterial({
      color: 0xe0f2fe,
      transparent: true,
      opacity: 0.24,
      roughness: 0.04,
      metalness: 0.1,
      transmission: 0.95,
      ior: 1.48,
      reflectivity: 0.95,
      clearcoat: 1.0,
      clearcoatRoughness: 0.03,
      envMap: envMap,
      envMapIntensity: 2.0,
      depthWrite: false,
      depthTest: true,
      side: THREE.DoubleSide,
    });

    // Dark Industrial Stainless Steel Flanges
    const flangeMat = new THREE.MeshStandardMaterial({
      color: 0x334155,
      metalness: 0.92,
      roughness: 0.22,
      envMap: envMap,
      envMapIntensity: 1.8,
    });

    const chromeBoltMat = new THREE.MeshStandardMaterial({
      color: 0xf1f5f9,
      metalness: 0.98,
      roughness: 0.08,
      envMap: envMap,
      envMapIntensity: 2.4,
    });

    const footMat = new THREE.MeshStandardMaterial({
      color: 0x1e293b,
      metalness: 0.88,
      roughness: 0.32,
    });

    // ── 6. Fluid Shader Config ──
    let colDeep = new THREE.Color(0x0284c7);
    let colCrest = new THREE.Color(0x38bdf8);
    let leakStreamCol = 0x38bdf8;
    let floorPoolCol = 0x0284c7;
    const isGas = pipelineType === 'gas';
    const isOil = pipelineType === 'oil';

    if (pipelineType === 'oil') {
      colDeep = new THREE.Color(0xf97316); // Pure luminous light orange petrol
      colCrest = new THREE.Color(0xfba056); // Clean soft light orange (no yellow tint)
      leakStreamCol = 0x8c380c; // Authentic brownish-orange for leaking oil stream
      floorPoolCol = 0x8c380c; // Matching brownish-orange for ground pool
    } else if (pipelineType === 'gas') {
      colDeep = new THREE.Color(0x064e3b); // Subtle dark emerald base
      colCrest = new THREE.Color(0x39ff14); // Vibrant electric neon green (#39FF14)
      leakStreamCol = 0x39ff14;
      floorPoolCol = 0x22c55e;
    }

    const fluidVertexShader = `
      varying vec2 vUv;
      varying vec3 vNormal;
      varying vec3 vViewPosition;
      varying vec3 vLocalPosition;
      varying vec3 vWorldPosition;
      void main() {
        vUv = uv;
        vNormal = normalize(normalMatrix * normal);
        vLocalPosition = position;
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vWorldPosition = worldPos.xyz;
        vec4 mvPosition = viewMatrix * worldPos;
        vViewPosition = -mvPosition.xyz;
        gl_Position = projectionMatrix * mvPosition;
      }
    `;

    // Horizontal Fluid Flow Shader with continuous cross-section flow & sparkling caustics
    const fluidFragmentShader = `
      uniform float uTime;
      uniform vec3 uColorDeep;
      uniform vec3 uColorCrest;
      uniform float uFlowSpeed;
      uniform float uTurbulence;
      uniform float uIsGas;
      uniform float uIsOil;
      varying vec2 vUv;
      varying vec3 vNormal;
      varying vec3 vViewPosition;
      varying vec3 vLocalPosition;
      varying vec3 vWorldPosition;

      vec3 hash3(vec3 p) {
        p = vec3(dot(p, vec3(127.1, 311.7, 74.7)),
                 dot(p, vec3(269.5, 183.3, 246.1)),
                 dot(p, vec3(113.5, 271.9, 124.6)));
        return -1.0 + 2.0 * fract(sin(p) * 43758.5453123);
      }

      float noise3D(vec3 p) {
        vec3 i = floor(p);
        vec3 f = fract(p);
        vec3 u = f * f * (3.0 - 2.0 * f);
        return mix(mix(mix(dot(hash3(i + vec3(0,0,0)), f - vec3(0,0,0)),
                           dot(hash3(i + vec3(1,0,0)), f - vec3(1,0,0)), u.x),
                       mix(dot(hash3(i + vec3(0,1,0)), f - vec3(0,1,0)),
                           dot(hash3(i + vec3(1,1,0)), f - vec3(1,1,0)), u.x), u.y),
                   mix(mix(dot(hash3(i + vec3(0,0,1)), f - vec3(0,0,1)),
                           dot(hash3(i + vec3(1,0,1)), f - vec3(1,0,1)), u.x),
                       mix(dot(hash3(i + vec3(0,1,1)), f - vec3(0,1,1)),
                           dot(hash3(i + vec3(1,1,1)), f - vec3(1,1,1)), u.x), u.y), u.z);
      }

      void main() {
        // Continuous world-space flow along entire multi-section pipeline
        float pipeX = vWorldPosition.x;
        float pipeY = vLocalPosition.y;
        float pipeZ = vLocalPosition.z;

        // Active fluid flow speed across sections
        float flowTime = uTime * max(0.85, uFlowSpeed) * 3.2;

        if (uIsGas > 0.5) {
          // Layered multi-frequency cloud noise for dense, rolling, voluminous gas clouds
          vec3 p1 = vec3(pipeX * 1.2 - flowTime * 1.6, pipeY * 1.4, pipeZ * 1.4);
          vec3 p2 = vec3(pipeX * 2.4 - flowTime * 2.2 + 1.7, pipeY * 2.2, pipeZ * 2.0);
          float n1 = noise3D(p1);
          float n2 = noise3D(p2);
          float cloudNoise = n1 * 0.65 + n2 * 0.35; // composite billowing cloud density [-1.0, 1.0]

          // High cloud density so the pipe is visibly full of billowing neon green gas
          float cloudDensity = smoothstep(-0.45, 0.55, cloudNoise);
          
          // Pure, luminous neon green palette (#39FF14 with bright lime-neon glow)
          vec3 neonGreenDeep = vec3(0.14, 0.88, 0.16); // rich saturated neon green
          vec3 neonGreenBright = vec3(0.32, 1.0, 0.10); // electric neon green #39FF14
          vec3 neonHighlight = vec3(0.68, 1.0, 0.45); // radiant glowing core

          vec3 gasCol = mix(neonGreenDeep, neonGreenBright, cloudDensity);
          float innerCore = smoothstep(0.58, 0.92, cloudDensity);
          gasCol = mix(gasCol, neonHighlight, innerCore * 0.50);

          // Full, voluminous cloud visibility throughout the pipe while keeping transparent cloud fringes
          float alpha = clamp(0.25 + cloudDensity * 0.65, 0.20, 0.88);
          gl_FragColor = vec4(gasCol, alpha);
          return;
        }

        // Continuous horizontal waves rushing along length of pipe from section to section
        vec3 flowPos = vec3(pipeX * 3.2 - flowTime * 3.6, pipeY * 2.8, pipeZ * 2.8);
        float n1 = noise3D(flowPos * uTurbulence);
        float n2 = noise3D(flowPos * 1.8 + vec3(2.1, 1.4, 0.7));

        float wave = sin((pipeX * 5.0 - flowTime * 4.8) + n1 * 2.0);
        float microWave = cos((pipeX * 11.0 - flowTime * 7.2) + n2 * 2.4);
        float fluidPattern = (wave * 0.55 + microWave * 0.45) * 0.5 + 0.5;

        if (uIsOil > 0.5) {
          // Continuous streaming currents & dynamic waves rushing through the pipe from section to section
          float streamWave1 = sin(pipeX * 3.8 - flowTime * 4.5 + pipeY * 1.8) * 0.5 + 0.5;
          float streamWave2 = sin(pipeX * 7.2 - flowTime * 6.2 + n1 * 2.2) * 0.5 + 0.5;
          float streamWave3 = cos(pipeX * 12.0 - flowTime * 8.5 + pipeZ * 1.5) * 0.5 + 0.5;
          
          // Composite turbulent flow field
          float flowPattern = streamWave1 * 0.45 + streamWave2 * 0.35 + streamWave3 * 0.20;
          
          // Rich, dynamic petrol liquid contrast between golden crests and deep amber-orange streams
          vec3 baseCol = mix(uColorDeep, uColorCrest, flowPattern);

          vec3 viewDir = normalize(vViewPosition);
          float fresnel = pow(1.0 - max(dot(viewDir, vNormal), 0.0), 2.0);
          vec3 lightDir = normalize(vec3(0.3, 0.85, 0.7));
          vec3 halfVec = normalize(lightDir + viewDir);
          float spec = pow(max(dot(vNormal, halfVec), 0.0), 20.0) * 0.38;
          
          // Continuous traveling caustics and laminar ripples along the entire pipe
          float caustic = pow(sin(pipeX * 4.8 - flowTime * 5.2 + n2 * 1.8) * 0.5 + 0.5, 3.0) * 0.35;
          float laminarSheen = pow(sin(pipeX * 2.2 - flowTime * 3.8) * 0.5 + 0.5, 2.0) * 0.22;
          
          vec3 finalCol = baseCol + uColorCrest * (spec * 0.65 + caustic + laminarSheen) + uColorCrest * fresnel * 0.25;
          gl_FragColor = vec4(finalCol, 0.72);
          return;
        }

        // White foam peaks for water
        vec3 baseCol = mix(uColorDeep, uColorCrest, fluidPattern * 0.68);
        float foam = smoothstep(0.72, 0.95, fluidPattern);
        baseCol = mix(baseCol, vec3(1.0, 1.0, 1.0), foam * 0.45);

        vec3 viewDir = normalize(vViewPosition);
        float fresnel = pow(1.0 - max(dot(viewDir, vNormal), 0.0), 2.4);
        vec3 lightDir = normalize(vec3(0.4, 0.9, 0.8));
        vec3 halfVec = normalize(lightDir + viewDir);
        float spec = pow(max(dot(vNormal, halfVec), 0.0), 28.0) * 0.35;

        vec3 finalCol = baseCol + vec3(1.0) * spec + uColorCrest * fresnel * 0.32;
        gl_FragColor = vec4(finalCol, 0.75);
        gl_FragColor = vec4(finalCol, 0.75);
      }
    `;

    // ── 7. Flanges with Visible Chrome Bolts & Floor Feet ──
    const outerFlangeR = outerGlassRadius + 0.38;
    const innerFlangeR = outerGlassRadius + 0.01;
    const flangeShape = new THREE.Shape();
    flangeShape.absarc(0, 0, outerFlangeR, 0, Math.PI * 2, false);
    const holePath = new THREE.Path();
    holePath.absarc(0, 0, innerFlangeR, 0, Math.PI * 2, true);
    flangeShape.holes.push(holePath);

    const flangeRingGeo = new THREE.ExtrudeGeometry(flangeShape, {
      depth: 0.16,
      bevelEnabled: true,
      bevelSegments: 3,
      steps: 1,
      bevelSize: 0.035,
      bevelThickness: 0.035,
      curveSegments: 48,
    });
    flangeRingGeo.rotateY(Math.PI / 2);

    const boltGeo = new THREE.CylinderGeometry(0.075, 0.075, 0.08, 16);
    boltGeo.rotateZ(Math.PI / 2);

    const footGeo = new THREE.BoxGeometry(0.36, 0.56, 1.35);

    function createFlangeJoint(xPos, isEnd = false) {
      const fg = new THREE.Group();

      if (isEnd) {
        const ring = new THREE.Mesh(flangeRingGeo, flangeMat);
        ring.position.x = -0.08;
        ring.castShadow = true;
        ring.receiveShadow = true;
        fg.add(ring);

        for (let i = 0; i < 16; i++) {
          const ang = (i / 16) * Math.PI * 2;
          const bRad = outerGlassRadius + 0.22;
          const bolt = new THREE.Mesh(boltGeo, chromeBoltMat);
          bolt.position.set(0.02, Math.cos(ang) * bRad, Math.sin(ang) * bRad);
          bolt.castShadow = true;
          fg.add(bolt);
        }
      } else {
        const ring1 = new THREE.Mesh(flangeRingGeo, flangeMat);
        ring1.position.x = -0.18;
        ring1.castShadow = true;
        ring1.receiveShadow = true;
        fg.add(ring1);

        const ring2 = new THREE.Mesh(flangeRingGeo, flangeMat);
        ring2.position.x = 0.02;
        ring2.castShadow = true;
        ring2.receiveShadow = true;
        fg.add(ring2);

        for (let i = 0; i < 16; i++) {
          const ang = (i / 16) * Math.PI * 2;
          const bRad = outerGlassRadius + 0.22;
          const bLeft = new THREE.Mesh(boltGeo, chromeBoltMat);
          bLeft.position.set(-0.21, Math.cos(ang) * bRad, Math.sin(ang) * bRad);
          bLeft.castShadow = true;
          fg.add(bLeft);

          const bRight = new THREE.Mesh(boltGeo, chromeBoltMat);
          bRight.position.set(0.21, Math.cos(ang) * bRad, Math.sin(ang) * bRad);
          bRight.castShadow = true;
          fg.add(bRight);
        }
      }

      // Ground mounting cradle foot
      const foot = new THREE.Mesh(footGeo, footMat);
      foot.position.set(-0.08, -2.1 + 0.28, 0);
      foot.castShadow = true;
      fg.add(foot);

      fg.position.x = xPos;
      pipelineGroup.add(fg);
    }

    // ── 8. Pipeline Assembly with Dynamic Sections ──
    const sectionFaultObjects = [];
    const sprayParticlesCount = 350;

    sectionCoords.forEach((xCenter, idx) => {
      const secGroup = new THREE.Group();
      secGroup.position.x = xCenter;

      const st = sectionStates[idx] || {};
      const fillRatio = st.fluidFillFraction !== undefined ? st.fluidFillFraction : 1.0;

      // Fractional defect severities (0.0 to 1.0)
      const fracLeak = Math.max(0.1, (st.leakPct || 0) / 100);
      const fracBlock = Math.max(0.1, (st.blockPct || 0) / 100);
      const fracCorr = Math.max(0.1, (st.corrPct || 0) / 100);

      // A. Transparent Cutaway Outer & Inner Glass Cylinders
      const glassGeo = new THREE.CylinderGeometry(outerGlassRadius, outerGlassRadius, sectionLength, 48, 1, true);
      glassGeo.rotateZ(Math.PI / 2);
      const glassMesh = new THREE.Mesh(glassGeo, glassMat);
      glassMesh.castShadow = true;
      glassMesh.renderOrder = 10;
      secGroup.add(glassMesh);

      const innerGlassGeo = new THREE.CylinderGeometry(innerGlassRadius, innerGlassRadius, sectionLength, 48, 1, true);
      innerGlassGeo.rotateZ(Math.PI / 2);
      const innerGlassMesh = new THREE.Mesh(innerGlassGeo, glassMat);
      innerGlassMesh.renderOrder = 9;
      secGroup.add(innerGlassMesh);

      // Glass Edge Rim Rings
      [-sectionLength / 2, sectionLength / 2].forEach((endX) => {
        const rimGeo = new THREE.RingGeometry(innerGlassRadius, outerGlassRadius, 48);
        rimGeo.rotateY(Math.PI / 2);
        const rimMesh = new THREE.Mesh(rimGeo, glassMat);
        rimMesh.position.x = endX;
        rimMesh.renderOrder = 10;
        secGroup.add(rimMesh);
      });

      // Exact fluid height ratio strictly per user specifications:
      // Inlet / full: 1.0 (fills entire pipe)
      // After <= 50% leak: 0.75 (3/4 of the pipeline)
      // After > 50% leak: 0.25 (1/4 of the pipeline)
      // After 100% block: 0.0 (completely dry)
      const heightRatio = st.fluidHeightRatio !== undefined ? st.fluidHeightRatio : 1.0;

      // B. Flowing Living Fluid Cylinder (Responsive to Downstream Depletion)
      const secUniforms = {
        uTime: { value: 0 },
        uFlowSpeed: { value: heightRatio * 1.0 },
        uTurbulence: { value: st.isBlock ? 2.2 : 1.15 },
        uIsGas: { value: isGas ? 1.0 : 0.0 },
        uIsOil: { value: isOil ? 1.0 : 0.0 },
        uColorDeep: { value: colDeep.clone() },
        uColorCrest: { value: colCrest.clone() },
      };

      const fluidShaderMat = new THREE.ShaderMaterial({
        vertexShader: fluidVertexShader,
        fragmentShader: fluidFragmentShader,
        uniforms: secUniforms,
        transparent: true,
        side: THREE.DoubleSide,
        depthWrite: false,
      });

      if (heightRatio > 0.04) {
        const innerDiam = innerGlassRadius * 2; // 3.64
        const pipeBottomTarget = -innerGlassRadius + 0.04; // -1.78
        let actualFluidRadius, fluidPosY;

        if (heightRatio >= 0.95) {
          actualFluidRadius = baseFluidRadius;
          fluidPosY = 0.0;
        } else {
          // Exact height proportion: e.g. 0.75 * 3.64 = 2.73 for 3/4 pipe!
          const fluidHeight = innerDiam * heightRatio;
          actualFluidRadius = fluidHeight / 2;
          fluidPosY = pipeBottomTarget + actualFluidRadius;
        }

        const fluidGeo = new THREE.CylinderGeometry(actualFluidRadius, actualFluidRadius, sectionLength, 48, 1, false);
        fluidGeo.rotateZ(Math.PI / 2);
        const fluidMesh = new THREE.Mesh(fluidGeo, fluidShaderMat);
        fluidMesh.position.y = fluidPosY;
        fluidMesh.renderOrder = 4;
        secGroup.add(fluidMesh);
      }

      // C. DEFECT: NATURAL LEAKAGE (Bold, Thick Stream for Liquid / Billowing Pumping Clouds for Gas)
      let leakGroup = null;
      let sprayGeo = null;
      let sprayVelocities = [];
      let gasPuffs = [];
      let jetConeMesh = null;

      if (st.isLeak && (st.leakPct > 5 || !hasDiagnosticData)) {
        leakGroup = new THREE.Group();

        const crackX = -sectionLength * 0.12;
        const crackY = -0.65;
        const crackZ = outerGlassRadius - 0.02;

        // Bigger realistic structural crack in a prominent dark grey shade
        const darkGreyColor = 0x374151; // Pronounced dark grey (RGB: 55, 65, 81)
        const darkGreyAccent = 0x4b5563; // Complementary medium dark grey
        const darkGreyRim = 0x2d3748; // Deep slate dark grey

        const crackZOffset = crackZ + 0.012;
        const crackMat = new THREE.MeshStandardMaterial({
          color: darkGreyColor,
          roughness: 0.62,
          metalness: 0.28,
        });

        // Helper to construct 3D curved tube segments for large structural fissures
        const createFissureTube = (points, radius) => {
          const curve = new THREE.CatmullRomCurve3(points);
          const geo = new THREE.TubeGeometry(curve, 16, radius, 8, false);
          const mesh = new THREE.Mesh(geo, crackMat);
          mesh.renderOrder = 30;
          return mesh;
        };

        // Fissure 1: Major Upper-Left Trunk & Splits (reaches ~0.8 units out)
        leakGroup.add(
          createFissureTube(
            [
              new THREE.Vector3(crackX, crackY, crackZOffset),
              new THREE.Vector3(crackX - 0.18, crackY + 0.16, crackZOffset),
              new THREE.Vector3(crackX - 0.38, crackY + 0.32, crackZOffset),
              new THREE.Vector3(crackX - 0.64, crackY + 0.48, crackZOffset),
            ],
            0.042
          )
        );
        leakGroup.add(
          createFissureTube(
            [
              new THREE.Vector3(crackX - 0.38, crackY + 0.32, crackZOffset),
              new THREE.Vector3(crackX - 0.58, crackY + 0.22, crackZOffset),
              new THREE.Vector3(crackX - 0.78, crackY + 0.16, crackZOffset),
            ],
            0.028
          )
        );
        leakGroup.add(
          createFissureTube(
            [
              new THREE.Vector3(crackX - 0.64, crackY + 0.48, crackZOffset),
              new THREE.Vector3(crackX - 0.82, crackY + 0.62, crackZOffset),
            ],
            0.022
          )
        );

        // Fissure 2: Major Lower-Right Trunk & Splits (reaches ~0.75 units out)
        leakGroup.add(
          createFissureTube(
            [
              new THREE.Vector3(crackX, crackY, crackZOffset),
              new THREE.Vector3(crackX + 0.18, crackY - 0.15, crackZOffset),
              new THREE.Vector3(crackX + 0.36, crackY - 0.28, crackZOffset),
              new THREE.Vector3(crackX + 0.60, crackY - 0.42, crackZOffset),
            ],
            0.040
          )
        );
        leakGroup.add(
          createFissureTube(
            [
              new THREE.Vector3(crackX + 0.36, crackY - 0.28, crackZOffset),
              new THREE.Vector3(crackX + 0.52, crackY - 0.14, crackZOffset),
              new THREE.Vector3(crackX + 0.72, crackY - 0.08, crackZOffset),
            ],
            0.026
          )
        );
        leakGroup.add(
          createFissureTube(
            [
              new THREE.Vector3(crackX + 0.60, crackY - 0.42, crackZOffset),
              new THREE.Vector3(crackX + 0.78, crackY - 0.54, crackZOffset),
            ],
            0.022
          )
        );

        // Fissure 3: Upper-Right High-Stress Branch
        leakGroup.add(
          createFissureTube(
            [
              new THREE.Vector3(crackX, crackY, crackZOffset),
              new THREE.Vector3(crackX + 0.16, crackY + 0.22, crackZOffset),
              new THREE.Vector3(crackX + 0.34, crackY + 0.40, crackZOffset),
              new THREE.Vector3(crackX + 0.52, crackY + 0.52, crackZOffset),
            ],
            0.030
          )
        );

        // Fissure 4: Lower-Left Branch
        leakGroup.add(
          createFissureTube(
            [
              new THREE.Vector3(crackX, crackY, crackZOffset),
              new THREE.Vector3(crackX - 0.14, crackY - 0.22, crackZOffset),
              new THREE.Vector3(crackX - 0.26, crackY - 0.42, crackZOffset),
              new THREE.Vector3(crackX - 0.38, crackY - 0.58, crackZOffset),
            ],
            0.028
          )
        );

        // Fissure 5: Lateral Left Wall Tear
        leakGroup.add(
          createFissureTube(
            [
              new THREE.Vector3(crackX, crackY, crackZOffset),
              new THREE.Vector3(crackX - 0.28, crackY - 0.04, crackZOffset),
              new THREE.Vector3(crackX - 0.52, crackY - 0.10, crackZOffset),
            ],
            0.032
          )
        );

        // Fine dark grey spider lines radiating from outer crack tips
        const crackLinePoints = [
          new THREE.Vector3(crackX - 0.82, crackY + 0.62, crackZOffset), new THREE.Vector3(crackX - 0.98, crackY + 0.72, crackZOffset),
          new THREE.Vector3(crackX - 0.78, crackY + 0.16, crackZOffset), new THREE.Vector3(crackX - 0.94, crackY + 0.12, crackZOffset),
          new THREE.Vector3(crackX + 0.78, crackY - 0.54, crackZOffset), new THREE.Vector3(crackX + 0.95, crackY - 0.64, crackZOffset),
          new THREE.Vector3(crackX + 0.72, crackY - 0.08, crackZOffset), new THREE.Vector3(crackX + 0.88, crackY - 0.02, crackZOffset),
          new THREE.Vector3(crackX + 0.52, crackY + 0.52, crackZOffset), new THREE.Vector3(crackX + 0.68, crackY + 0.62, crackZOffset),
          new THREE.Vector3(crackX - 0.38, crackY - 0.58, crackZOffset), new THREE.Vector3(crackX - 0.48, crackY - 0.72, crackZOffset),
        ];
        const crackLinesGeo = new THREE.BufferGeometry().setFromPoints(crackLinePoints);
        const crackLinesMat = new THREE.LineBasicMaterial({
          color: darkGreyAccent,
          linewidth: 2,
          transparent: true,
          opacity: 0.92,
        });
        const crackLinesMesh = new THREE.LineSegments(crackLinesGeo, crackLinesMat);
        crackLinesMesh.renderOrder = 30;
        leakGroup.add(crackLinesMesh);

        // Authentic rich brownish-orange shade for leaking oil stream and puddle
        const brownishOrangeOil = 0x8c380c; // Saturated brownish orange (RGB: 140, 56, 12)
        const leakStreamColor = isOil ? brownishOrangeOil : leakStreamCol;

        // Pressurized Fluid Jet: Thick, solid, highly visible stream (emerging directly from the crack)
        const streamRadius = 0.14 + fracLeak * 0.14;

        // Prominent dark grey breach collar framing the rupture orifice
        const breachRimGeo = new THREE.RingGeometry(streamRadius * 0.45, streamRadius * 1.20, 32);
        const breachRimMat = new THREE.MeshStandardMaterial({
          color: darkGreyRim,
          roughness: 0.60,
          metalness: 0.30,
          side: THREE.DoubleSide,
        });
        const breachRimMesh = new THREE.Mesh(breachRimGeo, breachRimMat);
        breachRimMesh.position.set(crackX, crackY, crackZOffset + 0.003);
        breachRimMesh.renderOrder = 30;
        leakGroup.add(breachRimMesh);

        if (isGas) {
          // ── GAS LEAKAGE: Steady cloud format billowing downwards from the crack (NO heartbeat pumping / NO water stream / floor pool) ──
          const puffCount = 32;
          const puffGeo = new THREE.DodecahedronGeometry(0.34, 1);
          const puffPalette = [0x39ff14, 0x22c55e, 0x4ade80, 0x86efac];

          for (let p = 0; p < puffCount; p++) {
            const col = puffPalette[p % puffPalette.length];
            const mat = new THREE.MeshBasicMaterial({
              color: col,
              transparent: true,
              opacity: 0.70,
              depthWrite: false,
            });
            const mesh = new THREE.Mesh(puffGeo, mat);
            mesh.renderOrder = 32;
            leakGroup.add(mesh);

            gasPuffs.push({
              mesh: mesh,
              mat: mat,
              phaseOffset: p / puffCount,
              speed: 0.38 + (p % 4) * 0.05,
              spreadAngle: (p * 0.85) % (Math.PI * 2),
              spreadRadius: 0.18 + (p % 5) * 0.12,
              baseScale: 0.32 + (p % 3) * 0.14,
              maxScale: 1.50 + (p % 4) * 0.35,
            });
          }

          // High-pressure vent cone nozzle emerging from breach and angled downwards
          const jetConeGeo = new THREE.ConeGeometry(streamRadius * 0.75, 0.48, 16);
          jetConeGeo.rotateX(Math.PI * 0.72);
          const jetConeMat = new THREE.MeshBasicMaterial({
            color: 0x39ff14,
            transparent: true,
            opacity: 0.85,
            depthWrite: false,
          });
          jetConeMesh = new THREE.Mesh(jetConeGeo, jetConeMat);
          jetConeMesh.position.set(crackX, crackY - 0.08, crackZOffset + 0.12);
          jetConeMesh.renderOrder = 33;
          leakGroup.add(jetConeMesh);
        } else {
          // ── LIQUID LEAKAGE (Oil / Water): Jet stream, ground puddle, ripples & splash droplets ──
          const pStart = new THREE.Vector3(crackX, crackY, crackZ);
          const pControl1 = new THREE.Vector3(crackX + 0.14, crackY - 0.30, crackZ + 0.55);
          const pControl2 = new THREE.Vector3(crackX + 0.24, -1.35, crackZ + 0.65);
          const pEnd = new THREE.Vector3(crackX + 0.28, -2.08, crackZ + 0.70);
          const leakCurve = new THREE.CubicBezierCurve3(pStart, pControl1, pControl2, pEnd);

          const leakTubeGeo = new THREE.TubeGeometry(leakCurve, 40, streamRadius, 20, false);
          const leakStreamMat = new THREE.MeshStandardMaterial({
            color: leakStreamColor,
            roughness: 0.30,
            metalness: 0.02,
            transparent: false,
            opacity: 1.0,
            envMap: envMap,
            envMapIntensity: 0.35,
          });
          const leakTubeMesh = new THREE.Mesh(leakTubeGeo, leakStreamMat);
          leakTubeMesh.renderOrder = 28;
          leakGroup.add(leakTubeMesh);

          // Ground Impact Pool
          const poolRadius = 1.0 + fracLeak * 1.6;
          const poolGeo = new THREE.CircleGeometry(poolRadius, 36);
          const poolMat = new THREE.MeshStandardMaterial({
            color: isOil ? brownishOrangeOil : floorPoolCol,
            roughness: isOil ? 0.16 : 0.04,
            metalness: isOil ? 0.02 : 0.65,
            transparent: true,
            opacity: 0.94,
            envMap: envMap,
            envMapIntensity: isOil ? 0.4 : 2.4,
          });
          const poolMesh = new THREE.Mesh(poolGeo, poolMat);
          poolMesh.rotation.x = -Math.PI / 2;
          poolMesh.position.set(crackX + 0.28, -2.09, crackZ + 0.70);
          poolMesh.renderOrder = 22;
          leakGroup.add(poolMesh);

          // Expanding Surface Ripples
          const rippleColor = isOil ? 0xb45309 : leakStreamCol;
          const rippleGeo = new THREE.RingGeometry(poolRadius * 0.82, poolRadius * 0.98, 36);
          const rippleMat = new THREE.MeshBasicMaterial({
            color: rippleColor,
            transparent: true,
            opacity: isOil ? 0.75 : 0.55,
            side: THREE.DoubleSide,
          });
          const rippleMesh = new THREE.Mesh(rippleGeo, rippleMat);
          rippleMesh.rotation.x = -Math.PI / 2;
          rippleMesh.position.set(crackX + 0.28, -2.085, crackZ + 0.70);
          rippleMesh.renderOrder = 23;
          leakGroup.add(rippleMesh);

          // Splashing Droplets
          const activeSprayCount = Math.round(80 + fracLeak * 270);
          sprayGeo = new THREE.BufferGeometry();
          const sprayPos = new Float32Array(activeSprayCount * 3);
          for (let s = 0; s < activeSprayCount; s++) {
            sprayPos[s * 3] = crackX + 0.28;
            sprayPos[s * 3 + 1] = -2.05;
            sprayPos[s * 3 + 2] = crackZ + 0.70;
            sprayVelocities.push(
              new THREE.Vector3(
                (Math.random() - 0.5) * (1.8 + fracLeak * 1.6),
                Math.random() * (1.8 + fracLeak * 1.5) + 0.8,
                (Math.random() - 0.35) * (1.8 + fracLeak * 1.6)
              )
            );
          }
          sprayGeo.setAttribute('position', new THREE.BufferAttribute(sprayPos, 3));
          const sprayColor = isOil ? 0xfdba74 : 0xf0f9ff;
          const sprayMat = new THREE.PointsMaterial({
            color: sprayColor,
            size: isOil ? 0.10 : 0.12,
            transparent: true,
            opacity: isOil ? 0.90 : 0.95,
            blending: THREE.AdditiveBlending,
          });
          const sprayPoints = new THREE.Points(sprayGeo, sprayMat);
          sprayPoints.renderOrder = 30;
          leakGroup.add(sprayPoints);
        }

        secGroup.add(leakGroup);
      }

      // D. DEFECT: REALISTIC CUBOID STONE BOULDER (Proportionally Covers Cross-Section, Filling Almost Whole Pipe at 90%)
      let blockageGroup = null;
      if (st.isBlock && (st.blockPct > 5 || !hasDiagnosticData)) {
        blockageGroup = new THREE.Group();

        // Blackish-gray stone palette (dark charcoal / basalt with subtle facet sheen)
        const rockMatBlackishGray = new THREE.MeshStandardMaterial({
          color: 0x181b20, // Primary blackish-gray rock body
          roughness: 0.88,
          metalness: 0.12,
          flatShading: true,
          envMap: envMap,
          envMapIntensity: 0.9,
        });
        const rockMatDarkCharcoal = new THREE.MeshStandardMaterial({
          color: 0x22272e, // Deep charcoal slate
          roughness: 0.86,
          metalness: 0.14,
          flatShading: true,
          envMap: envMap,
          envMapIntensity: 0.8,
        });
        const rockMatFacetHighlight = new THREE.MeshStandardMaterial({
          color: 0x2e353f, // Subtle grey facet edge highlight
          roughness: 0.82,
          metalness: 0.16,
          flatShading: true,
          envMap: envMap,
          envMapIntensity: 1.0,
        });
        const stoneMats = [rockMatBlackishGray, rockMatDarkCharcoal, rockMatFacetHighlight];

        // 1. Primary Cuboid Rock Boulder: Strict Height Calibration per User Directives:
        // - If blockPct is 100% ONLY: full pipe height (~3.48) completely blocking flow.
        // - If blockPct is 0 to 50%: height is half the pipe (<= 1.75) or less according to percentage.
        // - If blockPct > 50%: strictly 3/4 of the pipe (~2.55). NEVER full pipe until 100%!
        const bp = st.blockPct || 0;
        let bH = 0;
        if (bp >= 100) {
          bH = 3.48; // 100% blockage: seals entire pipe
        } else if (bp > 50) {
          bH = 2.55; // > 50%: strictly 3/4 of the pipe, never full pipe until 100%!
        } else {
          bH = Math.max(0.40, (bp / 50) * 1.75); // 0 to 50%: half pipe or less according to percentage
        }

        const bW = 1.15 + (Math.min(bp, 95) / 100) * 1.65;
        const bD = 1.05 + (Math.min(bp, 95) / 100) * 1.45;

        // Position boulder base resting securely on the bottom of the pipe
        const pipeBottomY = -innerGlassRadius + 0.12;
        const rockCenterY = pipeBottomY + bH / 2;
        // Positioned forward in Z (Z = 0.16) filling the cylinder while facing audience prominently
        blockageGroup.position.set(0.0, rockCenterY, 0.16);

        const boxGeo = new THREE.BoxGeometry(bW, bH, bD, 12, 10, 12);
        const bPos = boxGeo.attributes.position;
        for (let p = 0; p < bPos.count; p++) {
          const vx = bPos.getX(p);
          const vy = bPos.getY(p);
          const vz = bPos.getZ(p);
          // Rocky clefts and chipped stone fractures
          const crag = 1.0 + 0.10 * Math.sin(vx * 4.2 + vy * 3.8) + 0.08 * Math.cos(vz * 4.8 + vx * 2.6);
          // Taper top shoulders slightly to nestle naturally within the pipe cylinder
          const topTaper = vy > bH * 0.20 ? 1.0 - ((vy - bH * 0.20) / (bH * 0.80)) * 0.18 : 1.0;
          bPos.setXYZ(p, vx * topTaper * crag, vy * crag, vz * topTaper * crag);
        }
        boxGeo.computeVertexNormals();

        const mainCuboidRock = new THREE.Mesh(boxGeo, rockMatBlackishGray);
        mainCuboidRock.renderOrder = 24; // Renders sharply in the front
        blockageGroup.add(mainCuboidRock);

        // 2. Chiseled angular stone blocks & gravel piled on the rock: Count scales with blockPct!
        const blockyGeos = [
          new THREE.BoxGeometry(0.32, 0.25, 0.28),
          new THREE.DodecahedronGeometry(0.24, 0),
          new THREE.TetrahedronGeometry(0.26, 0),
        ];

        const pebbleCount = Math.round(8 + (Math.min(bp, 95) / 100) * 45);
        for (let g = 0; g < pebbleCount; g++) {
          const geo = blockyGeos[g % blockyGeos.length];
          const mat = stoneMats[g % stoneMats.length];
          const stone = new THREE.Mesh(geo, mat);

          // Distributed across the cuboid shoulders and top surface
          const px = (Math.random() - 0.5) * (bW * 0.85);
          const pz = (Math.random() - 0.5) * (bD * 0.80);
          const py = Math.max(-bH * 0.45, bH * 0.40 - (Math.abs(px) * 0.16 + Math.abs(pz) * 0.16) + (Math.random() - 0.4) * 0.20);
          stone.position.set(px, py, pz);

          const s = (0.40 + (Math.min(bp, 95) / 100) * 0.45) * (0.8 + Math.random() * 0.4);
          stone.scale.set(
            s * (0.85 + Math.random() * 0.3),
            s * (0.8 + Math.random() * 0.4),
            s * (0.85 + Math.random() * 0.3)
          );
          stone.rotation.set(
            Math.random() * Math.PI,
            Math.random() * Math.PI,
            Math.random() * Math.PI
          );
          stone.renderOrder = 24;
          blockageGroup.add(stone);
        }

        // 3. Scattered loose pebbles & stone chips in the bed around base
        const scatteredCount = Math.round(6 + fracBlock * 26);
        for (let s = 0; s < scatteredCount; s++) {
          const geo = blockyGeos[s % blockyGeos.length];
          const mat = stoneMats[s % stoneMats.length];
          const pebble = new THREE.Mesh(geo, mat);
          const side = Math.random() < 0.5 ? -1 : 1;
          const px = side * (bW * 0.52 + Math.random() * 0.85);
          const pz = (Math.random() - 0.5) * 1.2;
          const py = -bH * 0.45 + Math.random() * 0.18;
          pebble.position.set(px, py, pz);
          const ps = 0.20 + Math.random() * 0.22;
          pebble.scale.set(ps, ps * 0.7, ps);
          pebble.rotation.set(Math.random() * Math.PI, Math.random() * Math.PI, 0);
          pebble.renderOrder = 24;
          blockageGroup.add(pebble);
        }

        // 4. Subtle soft fill light preserving deep blackish-gray tone
        const stonePointLight = new THREE.PointLight(0xffffff, 0.45, 8.0);
        stonePointLight.position.set(0, bH * 0.25, 2.0);
        blockageGroup.add(stonePointLight);

        secGroup.add(blockageGroup);
      }

      // E. DEFECT: DARK BROWN CEILING RUST (Highly Sensitive & Proportional to corrPct, Distinct between 44% and 56%)
      if (st.isCorr && (st.corrPct > 5 || !hasDiagnosticData)) {
        const corrGroup = new THREE.Group();

        // Authentic rich dark brown iron-oxide rust palette
        const rustDarkUmber = new THREE.MeshStandardMaterial({
          color: 0x150702, // Pitch dark oxidized iron
          roughness: 0.98,
          metalness: 0.05,
          flatShading: true,
        });
        const rustDarkBrown = new THREE.MeshStandardMaterial({
          color: 0x240d04, // Deep roasted dark brown
          roughness: 0.96,
          metalness: 0.06,
          flatShading: true,
        });
        const rustChocolate = new THREE.MeshStandardMaterial({
          color: 0x331406, // Rich dark chocolate rust
          roughness: 0.95,
          metalness: 0.08,
          flatShading: true,
        });
        const rustBurntBrown = new THREE.MeshStandardMaterial({
          color: 0x441b08, // Dark burnt brown
          roughness: 0.94,
          metalness: 0.08,
          flatShading: true,
        });
        const rustMats = [rustDarkUmber, rustDarkBrown, rustChocolate, rustBurntBrown];

        // Flake geometries with faceted, crumbling edges
        const flakeGeos = [
          new THREE.DodecahedronGeometry(0.24, 0),
          new THREE.TetrahedronGeometry(0.26, 0),
          new THREE.IcosahedronGeometry(0.22, 0),
        ];

        // Flake count and ceiling spread scale with distinct sensitivity to corrPct:
        // At 20% corrosion: ~25 small flakes in a tight apex line
        // At 44% corrosion: ~65 flakes with moderate localized coverage
        // At 56% corrosion: ~95 flakes with broad, heavy overlapping crust spreading down the walls!
        // At 85% corrosion: ~140 dense, thick overlapping flakes spreading down both sides
        const flakeCount = Math.round(15 + Math.pow(fracCorr, 1.3) * 155);
        const rustRadius = innerGlassRadius - 0.015;

        // Arc span expands with corrPct (from 0.16 rad up to 0.72 rad)
        // 44% vs 56% creates a prominent difference in how far down the curved ceiling the rust encroaches!
        const maxArc = 0.16 + Math.pow(fracCorr, 1.2) * 0.72;

        // Localized pitting cluster centers: 44% has 2-3 pits, 56% has 4 dense merging crusts
        const numPits = Math.max(2, Math.round(fracCorr * 6));
        const pitCenters = [];
        for (let p = 0; p < numPits; p++) {
          pitCenters.push({
            x: -sectionLength * 0.40 + Math.random() * sectionLength * 0.80,
            arcOffset: (Math.random() - 0.40) * maxArc * 1.4,
          });
        }

        for (let f = 0; f < flakeCount; f++) {
          let fx, fAng;
          if (Math.random() < 0.65 && pitCenters.length > 0) {
            const pit = pitCenters[f % pitCenters.length];
            fx = pit.x + (Math.random() - 0.5) * 0.9;
            fAng = Math.PI / 2 + pit.arcOffset + (Math.random() - 0.5) * 0.35;
          } else {
            const u = Math.random();
            fx = -sectionLength * 0.45 + u * sectionLength * 0.90;
            fAng = Math.PI / 2 + (Math.random() - 0.40) * maxArc * 1.8;
          }

          // Cling directly to the inner ceiling wall
          const fy = Math.sin(fAng) * rustRadius - (Math.random() * 0.06);
          // Positive Z placement (Z in [0.35, 1.55]) puts it on the FRONT-FACING ceiling wall,
          // guaranteeing 100% visibility to the audience in Section 1 and throughout all sections!
          const fz = Math.abs(Math.cos(fAng)) * rustRadius * 0.75 + 0.35;

          const geo = flakeGeos[f % flakeGeos.length];
          const mat = rustMats[f % rustMats.length];
          const flake = new THREE.Mesh(geo, mat);
          flake.position.set(fx, fy, fz);

          // Flake thickness and size scale directly with corrPct!
          const scaleBase = (0.28 + fracCorr * 0.75) * (0.75 + Math.random() * 0.55);
          flake.scale.set(
            scaleBase * (1.2 + Math.random() * 0.8),
            scaleBase * 0.35,
            scaleBase * (1.1 + Math.random() * 0.7)
          );
          flake.rotation.set(
            Math.random() * 0.35,
            Math.random() * Math.PI,
            Math.random() * 0.35
          );
          flake.renderOrder = 24; // Renders on top of fluid and glass
          corrGroup.add(flake);
        }

        secGroup.add(corrGroup);
      }

      sectionFaultObjects.push({
        secUniforms,
        sprayGeo,
        sprayVelocities,
        crackOriginX: -sectionLength * 0.12 + 0.28,
        crackOriginZ: outerGlassRadius - 0.02 + 0.72,
        crackX: -sectionLength * 0.12,
        crackY: -0.65,
        crackZOffset: outerGlassRadius - 0.02 + 0.012,
        fracLeak,
        gasPuffs,
        jetConeMesh,
      });

      pipelineGroup.add(secGroup);

      // Flange joint connecting to next section
      if (idx < numSecs - 1) {
        createFlangeJoint(xCenter + sectionLength / 2, false);
      }
    });

    // End Terminating Flanges
    createFlangeJoint(-totalPipelineWidth / 2 - 0.08, true);
    createFlangeJoint(totalPipelineWidth / 2 + 0.08, true);

    // ── 9. Animation Loop ──
    let animId;
    const clock = new THREE.Clock();

    function animate() {
      animId = requestAnimationFrame(animate);
      const delta = clock.getDelta();
      const elapsedTime = clock.getElapsedTime();

      sectionFaultObjects.forEach((sfo) => {
        sfo.secUniforms.uTime.value = elapsedTime;

        // Gas cloud stream flowing downwards from the crack (steady cloud format, NO heartbeat pumping)
        if (sfo.gasPuffs && sfo.gasPuffs.length > 0) {
          if (sfo.jetConeMesh) {
            sfo.jetConeMesh.material.opacity = 0.80;
          }

          sfo.gasPuffs.forEach((puff) => {
            const rawT = (elapsedTime * puff.speed + puff.phaseOffset) % 1.0;

            // Stream smoothly downwards from crack (-Y direction) and slightly outward (+Z)
            const jetOutY = -rawT * 1.55 - Math.pow(rawT, 1.3) * 0.65 + Math.cos(puff.spreadAngle) * puff.spreadRadius * rawT * 0.5;
            const jetOutX = (rawT * 0.18) + Math.sin(puff.spreadAngle) * puff.spreadRadius * rawT * 1.2;
            const jetOutZ = rawT * 0.85 + Math.abs(Math.sin(puff.spreadAngle)) * 0.35;

            puff.mesh.position.set(
              sfo.crackX + jetOutX,
              sfo.crackY + jetOutY,
              sfo.crackZOffset + jetOutZ
            );

            // Natural, steady cloud expansion as it descends
            const expansion = puff.baseScale + Math.pow(rawT, 0.85) * puff.maxScale;
            puff.mesh.scale.set(expansion, expansion * 0.88, expansion);
            puff.mesh.rotation.x += 0.008;
            puff.mesh.rotation.y += 0.012;

            // Smooth cloud fade: clear emergence, then gradual dissipation
            let alpha;
            if (rawT < 0.15) {
              alpha = (rawT / 0.15) * 0.75;
            } else {
              alpha = Math.pow(1.0 - rawT, 1.2) * 0.70;
            }
            puff.mat.opacity = Math.max(0, alpha);
          });
        }

        if (sfo.sprayGeo && sfo.sprayVelocities && sfo.sprayVelocities.length > 0) {
          const pPositions = sfo.sprayGeo.attributes.position.array;
          const count = sfo.sprayVelocities.length;
          for (let i = 0; i < count; i++) {
            const vel = sfo.sprayVelocities[i];
            if (!vel) continue;
            pPositions[i * 3] += vel.x * delta;
            pPositions[i * 3 + 1] += vel.y * delta;
            pPositions[i * 3 + 2] += vel.z * delta;
            vel.y -= 7.8 * delta;

            if (pPositions[i * 3 + 1] < -2.1) {
              pPositions[i * 3] = sfo.crackOriginX;
              pPositions[i * 3 + 1] = -2.05;
              pPositions[i * 3 + 2] = sfo.crackOriginZ;
              vel.y = Math.random() * 2.5 + 0.8;
              vel.x = (Math.random() - 0.5) * 2.6;
              vel.z = (Math.random() - 0.35) * 2.6;
            }
          }
          sfo.sprayGeo.attributes.position.needsUpdate = true;
        }
      });

      renderer.render(scene, camera);
    }

    animate();

    window.addEventListener('resize', updateCameraFit);
    const resizeObserver = new ResizeObserver(updateCameraFit);
    resizeObserver.observe(container);

    return () => {
      cancelAnimationFrame(animId);
      window.removeEventListener('resize', updateCameraFit);
      resizeObserver.disconnect();
      renderer.dispose();
      container.innerHTML = '';
    };
  }, [pipelineType, numSecs, JSON.stringify(sectionStates)]);

  const handleMouseMove = (e, idx) => {
    setTooltipPos({ x: e.clientX, y: e.clientY - 16 });
    setHoveredSec(idx);
  };

  const handleMouseLeave = () => setHoveredSec(null);

  return (
    <div className={`pv-target-ref-card theme-${pipelineType}`}>
      {/* ── 1. Dynamic Section Labels (Accurately reporting ALL defects per section) ── */}
      <div className="pv-target-labels-row">
        {sectionStates.map((st, i) => (
          <div
            key={`sec-label-${i}`}
            className="pv-target-sec-pill"
            style={{
              color: st.primaryColor,
              backgroundColor: st.primaryBg,
              borderColor: st.borderColor,
            }}
            onMouseMove={(e) => handleMouseMove(e, i)}
            onMouseLeave={handleMouseLeave}
            onClick={() => onSelectSection && onSelectSection(i)}
          >
            <span
              className="pv-target-dot"
              style={{ backgroundColor: st.primaryColor }}
            />
            <span className="pv-target-text">
              SEC {i + 1}: {st.labelText}
            </span>
          </div>
        ))}
      </div>

      {/* ── 2. Central Stage: Large Prominent 3D Pipeline ── */}
      <div className="pv-target-stage">
        {/* 3D WebGL Canvas */}
        <div ref={mountRef} className="pv-target-canvas-mount" />

        {/* Interactive Hover / Drag Slices */}
        <div className="pv-target-interactive-overlay">
          {sectionStates.map((st, i) => (
            <div
              key={`zone-${i}`}
              className="pv-target-zone-slice"
              style={{
                borderColor: hoveredSec === i ? st.primaryColor : 'transparent',
                backgroundColor: hoveredSec === i ? `${st.primaryColor}14` : 'transparent',
              }}
              onMouseMove={(e) => handleMouseMove(e, i)}
              onMouseLeave={handleMouseLeave}
              onClick={() => onSelectSection && onSelectSection(i)}
            >
              {hoveredSec === i && (
                <div
                  className="pv-target-zone-badge"
                  style={{ backgroundColor: st.primaryColor }}
                >
                  SECTION {i + 1}
                </div>
              )}
            </div>
          ))}
        </div>
      </div>

      {/* ── 3. Mouse Hover Telemetry Card ── */}
      {hoveredSec !== null && sectionStates[hoveredSec] && (
        <div
          className="pv-target-tooltip"
          style={{
            left: `${tooltipPos.x}px`,
            top: `${tooltipPos.y}px`,
          }}
        >
          <div className="pv-tt-header">
            <span className="pv-tt-sec">SECTION {hoveredSec + 1}</span>
            <span
              className="pv-tt-status-badge"
              style={{
                backgroundColor: sectionStates[hoveredSec].primaryColor,
                color: '#FFFFFF',
              }}
            >
              {sectionStates[hoveredSec].labelText}
            </span>
          </div>
          <div className="pv-tt-body">
            <div className="pv-tt-row">
              <span>Status:</span>
              <strong>{sectionStates[hoveredSec].labelText}</strong>
            </div>
            <div className="pv-tt-row">
              <span>Leakage Probability:</span>
              <strong>{sectionStates[hoveredSec].leakPct}%</strong>
            </div>
            <div className="pv-tt-row">
              <span>Blockage Probability:</span>
              <strong>{sectionStates[hoveredSec].blockPct}%</strong>
            </div>
            <div className="pv-tt-row">
              <span>Corrosion Probability:</span>
              <strong>{sectionStates[hoveredSec].corrPct}%</strong>
            </div>
            <div className="pv-tt-row">
              <span>Downstream Flow Level:</span>
              <strong>
                {Math.round((sectionStates[hoveredSec].fluidFillFraction || 1.0) * 100)}%
              </strong>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
