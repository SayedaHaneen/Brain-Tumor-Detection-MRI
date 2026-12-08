/**
 * Anatomical Neuro-Visualization Engine (Native WebGL2)
 * Renders high-resolution left & right cerebral hemispheres with domain-warped gyri/sulci,
 * Sylvian fissure, temporal lobes, cerebellum with folia, brainstem, corpus callosum,
 * real-time slice cutaway, smooth camera lobe targeting, and 4 view modes:
 * Natural (Anatomical), Hologram, Neural X-Ray, and Wireframe.
 */

const Mat4 = {
  identity() {
    return new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, 0, 1,
    ]);
  },
  multiply(a, b) {
    const out = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        out[c * 4 + r] =
          a[0 * 4 + r] * b[c * 4 + 0] +
          a[1 * 4 + r] * b[c * 4 + 1] +
          a[2 * 4 + r] * b[c * 4 + 2] +
          a[3 * 4 + r] * b[c * 4 + 3];
      }
    }
    return out;
  },
  perspective(fovyRad, aspect, near, far) {
    const f = 1.0 / Math.tan(fovyRad / 2);
    const nf = 1 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0,
    ]);
  },
  translate(m, x, y, z) {
    const t = Mat4.identity();
    t[12] = x; t[13] = y; t[14] = z;
    return Mat4.multiply(m, t);
  },
  scale(m, x, y, z) {
    const s = Mat4.identity();
    s[0] = x; s[5] = y; s[10] = z;
    return Mat4.multiply(m, s);
  },
  rotateX(m, rad) {
    const c = Math.cos(rad), s = Math.sin(rad);
    return Mat4.multiply(m, new Float32Array([
      1, 0, 0, 0,
      0, c, s, 0,
      0, -s, c, 0,
      0, 0, 0, 1,
    ]));
  },
  rotateY(m, rad) {
    const c = Math.cos(rad), s = Math.sin(rad);
    return Mat4.multiply(m, new Float32Array([
      c, 0, -s, 0,
      0, 1, 0, 0,
      s, 0, c, 0,
      0, 0, 0, 1,
    ]));
  },
  projectPoint(mvp, x, y, z, width, height) {
    const cx = mvp[0] * x + mvp[4] * y + mvp[8] * z + mvp[12];
    const cy = mvp[1] * x + mvp[5] * y + mvp[9] * z + mvp[13];
    const cz = mvp[2] * x + mvp[6] * y + mvp[10] * z + mvp[14];
    const cw = mvp[3] * x + mvp[7] * y + mvp[11] * z + mvp[15];
    if (cw <= 0.001) return null;
    return {
      x: ((cx / cw) * 0.5 + 0.5) * width,
      y: (1.0 - ((cy / cw) * 0.5 + 0.5)) * height,
      z: cz / cw,
    };
  },
};

function createIcosphere(subdivisions = 4) {
  const t = (1 + Math.sqrt(5)) / 2;
  let verts = [
    [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
    [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
    [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
  ].map((v) => {
    const l = Math.hypot(v[0], v[1], v[2]);
    return [v[0] / l, v[1] / l, v[2] / l];
  });

  let faces = [
    [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
    [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
    [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
    [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
  ];

  const midCache = new Map();
  function midpoint(i1, i2) {
    const key = i1 < i2 ? `${i1}_${i2}` : `${i2}_${i1}`;
    if (midCache.has(key)) return midCache.get(key);
    const a = verts[i1], b = verts[i2];
    const mx = (a[0] + b[0]) * 0.5;
    const my = (a[1] + b[1]) * 0.5;
    const mz = (a[2] + b[2]) * 0.5;
    const len = Math.hypot(mx, my, mz);
    const idx = verts.length;
    verts.push([mx / len, my / len, mz / len]);
    midCache.set(key, idx);
    return idx;
  }

  for (let s = 0; s < subdivisions; s++) {
    const nextFaces = [];
    for (const [a, b, c] of faces) {
      const ab = midpoint(a, b);
      const bc = midpoint(b, c);
      const ca = midpoint(c, a);
      nextFaces.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
    }
    faces = nextFaces;
  }
  return { verts, faces };
}

/**
 * Domain-warped organic cortical ridge function producing winding gyri crowns
 * and narrow realistic sulci creases.
 */
function corticalRidge(x, y, z, seed) {
  const wx = x + 0.28 * Math.sin(y * 5.2 + z * 3.7 + seed) + 0.14 * Math.cos(z * 7.8 - x * 4.1);
  const wy = y + 0.28 * Math.cos(z * 4.8 - x * 4.3 - seed) + 0.14 * Math.sin(x * 8.1 + y * 3.9);
  const wz = z + 0.28 * Math.sin(x * 5.6 + y * 3.5 + seed * 0.7) + 0.14 * Math.cos(y * 7.2 - z * 4.4);

  const r1 = 1.0 - Math.abs(Math.sin(wx * 8.5 + wy * 6.2 + Math.cos(wz * 7.5)));
  const r2 = 1.0 - Math.abs(Math.cos(wy * 11.2 - wz * 8.8 + Math.sin(wx * 9.3)));
  const r3 = 1.0 - Math.abs(Math.sin(wz * 13.5 + wx * 7.4));

  const ridge = Math.pow(r1 * 0.52 + r2 * 0.33 + r3 * 0.15, 1.35);
  return ridge * 2.0 - 1.0; // [-1 (deep sulcus) .. +1 (gyrus crown)]
}

function buildHemisphereGeometry(side /* -1 left, +1 right */) {
  const { verts, faces } = createIcosphere(4);
  const displaced = verts.map(([ux, uy, uz]) => {
    // Base anatomical ovoid
    let x = ux * 0.56;
    let y = uy * 0.68;
    let z = uz * 0.94;

    // Flatten medial longitudinal fissure wall cleanly
    const isMedial = (side < 0 && x > 0) || (side > 0 && x < 0);
    if (isMedial) x *= 0.14;

    // Frontal pole gentle narrowing (+z)
    if (z > 0.28) {
      const f = (z - 0.28) / 0.66;
      x *= 1.0 - 0.16 * f;
      y -= 0.05 * f * f;
    }

    // Occipital pole lift above cerebellum tentorium (-z, -y)
    if (z < -0.10 && y < -0.12) {
      const occCut = Math.min(1.0, (-z - 0.10) * 1.35) * Math.min(1.0, (-y - 0.12) * 1.4);
      y += occCut * 0.34;
    }

    // Distinct Temporal Lobe protrusion laterally & forward-downward
    const tempEnv =
      Math.exp(-((z - 0.10) ** 2) / 0.11) *
      Math.exp(-((y + 0.22) ** 2) / 0.09) *
      (side * x > 0.08 ? 1.0 : 0.0);
    x += side * tempEnv * 0.16;
    y -= tempEnv * 0.12;
    z += tempEnv * 0.06;

    // Sylvian (Lateral) Fissure indentation above the temporal lobe
    const sylvianDist = Math.abs(y - (-0.06 - z * 0.26));
    const sylvianMask =
      Math.exp(-(sylvianDist ** 2) / 0.0045) *
      (z > -0.25 && z < 0.42 ? 1.0 : 0.0) *
      (side * x > 0.15 ? 1.0 : 0.0);

    // Central Sulcus subtle groove separating frontal & parietal lobes
    const centralDist = Math.abs(z - (-0.04 + y * 0.18));
    const centralMask = Math.exp(-(centralDist ** 2) / 0.003) * (y > 0.12 ? 1.0 : 0.0);

    // Offset hemisphere laterally across longitudinal fissure
    x += side * 0.33;
    y += 0.14;

    // Organic gyri/sulci folding
    const ridge = corticalRidge(ux, uy, uz, side * 1.9);
    const medialSmooth = Math.min(1.0, Math.abs(x - side * 0.04) * 3.8);
    const foldDisp = (0.030 * ridge - 0.032 * sylvianMask - 0.016 * centralMask) * medialSmooth;

    const len = Math.hypot(x - side * 0.20, y - 0.10, z) || 1.0;
    const nx = (x - side * 0.20) / len;
    const ny = (y - 0.10) / len;
    const nz = z / len;

    return [
      x + nx * foldDisp,
      y + ny * foldDisp,
      z + nz * foldDisp,
      ridge - sylvianMask * 0.9 - centralMask * 0.5,
    ];
  });

  return compileMesh(displaced, faces);
}

function buildCerebellumGeometry() {
  const { verts, faces } = createIcosphere(3);
  const displaced = verts.map(([ux, uy, uz]) => {
    // Bilobed cerebellar silhouette
    const notch = 1.0 - 0.16 * Math.exp(-(ux * ux) / 0.04);
    const folia = Math.sin(uy * 38.0 + Math.sin(ux * 6.0) * 1.2);
    const x = ux * 0.48 * (1 + folia * 0.016);
    const y = uy * 0.25 * notch * (1 + folia * 0.020) - 0.38;
    const z = uz * 0.34 * notch * (1 + folia * 0.016) - 0.44;
    return [x, y, z, folia * 0.65];
  });
  return compileMesh(displaced, faces);
}

function buildBrainstemGeometry() {
  const rings = 14, segs = 18;
  const verts = [];
  const faces = [];
  for (let i = 0; i <= rings; i++) {
    const t = i / rings;
    const y = -0.16 - t * 0.68;
    const ponsBulge = Math.exp(-((t - 0.32) ** 2) / 0.03) * 0.075;
    const z = -0.14 - t * 0.18 + ponsBulge * 0.5;
    const rx = 0.115 + ponsBulge * 0.6 - t * 0.03;
    const rz = 0.11 + ponsBulge - t * 0.025;
    for (let j = 0; j < segs; j++) {
      const ang = (j / segs) * Math.PI * 2;
      verts.push([Math.cos(ang) * rx, y, z + Math.sin(ang) * rz, 0.2]);
    }
  }
  for (let i = 0; i < rings; i++) {
    for (let j = 0; j < segs; j++) {
      const a = i * segs + j;
      const b = i * segs + ((j + 1) % segs);
      const c = (i + 1) * segs + j;
      const d = (i + 1) * segs + ((j + 1) % segs);
      faces.push([a, c, b], [b, c, d]);
    }
  }
  return compileMesh(verts, faces);
}

function buildCorpusCallosumGeometry() {
  const { verts, faces } = createIcosphere(2);
  const displaced = verts.map(([ux, uy, uz]) => [
    ux * 0.18,
    uy * 0.14 + 0.08 - uz * uz * 0.08,
    uz * 0.42 + 0.04,
    0.8,
  ]);
  return compileMesh(displaced, faces);
}

function buildSphereGeometry(subdiv = 3) {
  const { verts, faces } = createIcosphere(subdiv);
  return compileMesh(verts.map((v) => [v[0], v[1], v[2], 0.5]), faces);
}

function compileMesh(verts4, faces) {
  const pos = new Float32Array(verts4.length * 3);
  const norm = new Float32Array(verts4.length * 3);
  const foldAttr = new Float32Array(verts4.length);

  for (let i = 0; i < verts4.length; i++) {
    pos[i * 3] = verts4[i][0];
    pos[i * 3 + 1] = verts4[i][1];
    pos[i * 3 + 2] = verts4[i][2];
    foldAttr[i] = verts4[i][3] || 0;
  }

  for (const [ia, ib, ic] of faces) {
    const ax = pos[ia * 3], ay = pos[ia * 3 + 1], az = pos[ia * 3 + 2];
    const bx = pos[ib * 3], by = pos[ib * 3 + 1], bz = pos[ib * 3 + 2];
    const cx = pos[ic * 3], cy = pos[ic * 3 + 1], cz = pos[ic * 3 + 2];
    const abx = bx - ax, aby = by - ay, abz = bz - az;
    const acx = cx - ax, acy = cy - ay, acz = cz - az;
    const nx = aby * acz - abz * acy;
    const ny = abz * acx - abx * acz;
    const nz = abx * acy - aby * acx;
    for (const idx of [ia, ib, ic]) {
      norm[idx * 3] += nx;
      norm[idx * 3 + 1] += ny;
      norm[idx * 3 + 2] += nz;
    }
  }

  for (let i = 0; i < verts4.length; i++) {
    const x = norm[i * 3], y = norm[i * 3 + 1], z = norm[i * 3 + 2];
    const l = Math.hypot(x, y, z) || 1;
    norm[i * 3] = x / l;
    norm[i * 3 + 1] = y / l;
    norm[i * 3 + 2] = z / l;
  }

  const indices = new Uint16Array(faces.length * 3);
  const wireIndices = new Uint16Array(faces.length * 6);
  for (let f = 0; f < faces.length; f++) {
    const [a, b, c] = faces[f];
    indices[f * 3] = a;
    indices[f * 3 + 1] = b;
    indices[f * 3 + 2] = c;
    wireIndices[f * 6] = a; wireIndices[f * 6 + 1] = b;
    wireIndices[f * 6 + 2] = b; wireIndices[f * 6 + 3] = c;
    wireIndices[f * 6 + 4] = c; wireIndices[f * 6 + 5] = a;
  }

  return { pos, norm, foldAttr, indices, wireIndices };
}

export class Brain3DEngine {
  constructor(canvas, overlayCanvas) {
    this.canvas = canvas;
    this.overlay = overlayCanvas;
    this.ctx2d = overlayCanvas ? overlayCanvas.getContext("2d") : null;
    this.gl = canvas.getContext("webgl2", { antialias: true, alpha: true }) ||
              canvas.getContext("webgl", { antialias: true, alpha: true });

    this.rotY = 0.52;
    this.rotX = 0.22;
    this.zoom = 3.05;
    this.targetRotY = null;
    this.targetRotX = null;
    this.targetZoom = null;

    this.autoRotate = false; // Stay focused on target region unless user toggles orbit
    this.mode = "natural";   // natural | hologram | xray | wireframe
    this.revealInside = true; // Automatically turns affected hemisphere semi-translucent to show internal tumour
    this.sliceAxis = "none"; // none | axial | sagittal | coronal
    this.sliceOffset = 0.10;
    this.cutawayClip = false;

    this.lesion = {
      active: false,
      x: 0,
      y: 0,
      z: 0,
      radius: 0.19,
      color: [0.95, 0.25, 0.38],
      label: "Intact Cortex",
      lobe: "normal",
      confidence: 94.1,
    };

    this.dragging = false;
    this.lastMouse = { x: 0, y: 0 };
    this.velX = 0;
    this.velY = 0;
    this.startTime = performance.now();

    this._initInput();
    if (this.gl) this._initGL();
    this._loop = this._loop.bind(this);
    requestAnimationFrame(this._loop);
  }

  _initInput() {
    this.canvas.addEventListener("pointerdown", (e) => {
      this.dragging = true;
      this.targetRotY = null;
      this.targetRotX = null;
      this.targetZoom = null;
      this.lastMouse = { x: e.clientX, y: e.clientY };
      this.canvas.setPointerCapture(e.pointerId);
    });
    this.canvas.addEventListener("pointermove", (e) => {
      if (!this.dragging) return;
      const dx = e.clientX - this.lastMouse.x;
      const dy = e.clientY - this.lastMouse.y;
      this.lastMouse = { x: e.clientX, y: e.clientY };
      this.velY = dx * 0.008;
      this.velX = dy * 0.008;
      this.rotY += this.velY;
      this.rotX = Math.max(-1.25, Math.min(1.25, this.rotX + this.velX));
    });
    this.canvas.addEventListener("pointerup", () => {
      this.dragging = false;
    });
    this.canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.targetZoom = null;
      this.zoom = Math.max(1.85, Math.min(4.9, this.zoom + e.deltaY * 0.002));
    }, { passive: false });
  }

  _compileShader(type, src) {
    const gl = this.gl;
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      console.error("Shader compile error:", gl.getShaderInfoLog(sh));
    }
    return sh;
  }

  _initGL() {
    const gl = this.gl;
    const vsSrc = `
      attribute vec3 aPos;
      attribute vec3 aNorm;
      attribute float aFold;
      uniform mat4 uMVP;
      uniform mat4 uModel;
      varying vec3 vNorm;
      varying vec3 vWorldPos;
      varying vec3 vLocalPos;
      varying float vFold;
      void main() {
        vLocalPos = aPos;
        vec4 world = uModel * vec4(aPos, 1.0);
        vWorldPos = world.xyz;
        vNorm = normalize(mat3(uModel) * aNorm);
        vFold = aFold;
        gl_Position = uMVP * vec4(aPos, 1.0);
      }
    `;
    const fsSrc = `
      precision mediump float;
      varying vec3 vNorm;
      varying vec3 vWorldPos;
      varying vec3 vLocalPos;
      varying float vFold;
      uniform vec3 uCamPos;
      uniform vec3 uBaseColor;
      uniform vec3 uSulcusColor;
      uniform vec3 uRimColor;
      uniform float uAlpha;
      uniform float uFresnelPow;
      uniform float uPulse;
      uniform float uMode; // 0=holo/xray, 1=natural, 2=lesion, 3=wire
      uniform vec3 uLesionPos;
      uniform float uLesionActive;
      uniform float uSliceMode; // 0=off, 1=axial, 2=sagittal, 3=coronal
      uniform float uSliceOffset;
      void main() {
        if (uSliceMode > 0.5 && uMode < 1.8) {
          if (uSliceMode < 1.5 && vLocalPos.y > uSliceOffset) discard;
          if (uSliceMode > 1.5 && uSliceMode < 2.5 && vLocalPos.x > uSliceOffset) discard;
          if (uSliceMode > 2.5 && vLocalPos.z > uSliceOffset) discard;
        }

        vec3 N = normalize(vNorm);
        vec3 V = normalize(uCamPos - vWorldPos);
        vec3 L1 = normalize(vec3(2.2, 3.0, 3.2));
        vec3 L2 = normalize(vec3(-2.5, -1.2, -1.6));
        float diff1 = max(dot(N, L1), 0.0);
        float diff2 = max(dot(N, L2), 0.0);
        float wrapDiff = max((dot(N, L1) + 0.45) / 1.45, 0.0);
        float fresnel = pow(1.0 - max(dot(N, V), 0.0), uFresnelPow);

        float foldT = smoothstep(-0.75, 0.65, vFold);

        if (uMode > 0.5 && uMode < 1.5) {
          // NATURAL ANATOMICAL TISSUE SHADING
          vec3 tissue = mix(uSulcusColor, uBaseColor, foldT);
          // Ambient occlusion inside deep sulci
          float ao = mix(0.62, 1.06, foldT);
          vec3 H = normalize(L1 + V);
          float spec = pow(max(dot(N, H), 0.0), 36.0) * mix(0.06, 0.24, foldT);
          // Subtle warm subsurface scattering along edges
          vec3 sss = vec3(0.85, 0.36, 0.34) * fresnel * 0.22;
          vec3 col = tissue * (0.28 + 0.68 * wrapDiff + 0.16 * diff2) * ao + vec3(spec) + sss;

          // Subtle anatomical highlight aura on the cortex directly over a tumour
          if (uLesionActive > 0.5) {
            float dLesion = distance(vLocalPos, uLesionPos);
            float halo = smoothstep(0.55, 0.12, dLesion);
            col = mix(col, vec3(0.98, 0.38, 0.44), halo * 0.28);
          }
          gl_FragColor = vec4(col, uAlpha);
        } else if (uMode < 0.5) {
          // HOLOGRAM / X-RAY
          vec3 col = uBaseColor * (0.22 + 0.72 * diff1 + 0.24 * diff2) * mix(0.68, 1.15, foldT);
          col = mix(col, uRimColor, fresnel * 0.85);
          float a = clamp(uAlpha + fresnel * 0.52, 0.08, 0.94);
          gl_FragColor = vec4(col, a);
        } else if (uMode < 2.5) {
          // TUMOUR LESION MASS
          float glow = 0.78 + 0.22 * sin(uPulse * 4.5);
          vec3 H = normalize(L1 + V);
          float spec = pow(max(dot(N, H), 0.0), 22.0) * 0.35;
          vec3 col = mix(uBaseColor * (0.55 + 0.55 * wrapDiff), vec3(1.0, 0.82, 0.85), fresnel * 0.55) * glow + vec3(spec);
          gl_FragColor = vec4(col, uAlpha);
        } else {
          // WIREFRAME
          gl_FragColor = vec4(uBaseColor, uAlpha);
        }
      }
    `;

    const vs = this._compileShader(gl.VERTEX_SHADER, vsSrc);
    const fs = this._compileShader(gl.FRAGMENT_SHADER, fsSrc);
    this.prog = gl.createProgram();
    gl.attachShader(this.prog, vs);
    gl.attachShader(this.prog, fs);
    gl.linkProgram(this.prog);
    gl.useProgram(this.prog);

    this.loc = {
      aPos: gl.getAttribLocation(this.prog, "aPos"),
      aNorm: gl.getAttribLocation(this.prog, "aNorm"),
      aFold: gl.getAttribLocation(this.prog, "aFold"),
      uMVP: gl.getUniformLocation(this.prog, "uMVP"),
      uModel: gl.getUniformLocation(this.prog, "uModel"),
      uCamPos: gl.getUniformLocation(this.prog, "uCamPos"),
      uBaseColor: gl.getUniformLocation(this.prog, "uBaseColor"),
      uSulcusColor: gl.getUniformLocation(this.prog, "uSulcusColor"),
      uRimColor: gl.getUniformLocation(this.prog, "uRimColor"),
      uAlpha: gl.getUniformLocation(this.prog, "uAlpha"),
      uFresnelPow: gl.getUniformLocation(this.prog, "uFresnelPow"),
      uPulse: gl.getUniformLocation(this.prog, "uPulse"),
      uMode: gl.getUniformLocation(this.prog, "uMode"),
      uLesionPos: gl.getUniformLocation(this.prog, "uLesionPos"),
      uLesionActive: gl.getUniformLocation(this.prog, "uLesionActive"),
      uSliceMode: gl.getUniformLocation(this.prog, "uSliceMode"),
      uSliceOffset: gl.getUniformLocation(this.prog, "uSliceOffset"),
    };

    this.meshes = {
      leftHemi: this._uploadMesh(buildHemisphereGeometry(-1)),
      rightHemi: this._uploadMesh(buildHemisphereGeometry(1)),
      cerebellum: this._uploadMesh(buildCerebellumGeometry()),
      brainstem: this._uploadMesh(buildBrainstemGeometry()),
      corpus: this._uploadMesh(buildCorpusCallosumGeometry()),
      sphere: this._uploadMesh(buildSphereGeometry(3)),
    };

    this.neuralNodes = [];
    for (let i = 0; i < 120; i++) {
      const u = Math.random() * 2 - 1;
      const theta = Math.random() * Math.PI * 2;
      const r = 0.25 + Math.random() * 0.52;
      const s = Math.sqrt(1 - u * u);
      this.neuralNodes.push({
        x: s * Math.cos(theta) * r * 0.72,
        y: u * r * 0.55 + 0.14,
        z: s * Math.sin(theta) * r * 0.80,
        phase: Math.random() * Math.PI * 2,
      });
    }
  }

  _uploadMesh(geo) {
    const gl = this.gl;
    const vboPos = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vboPos);
    gl.bufferData(gl.ARRAY_BUFFER, geo.pos, gl.STATIC_DRAW);

    const vboNorm = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vboNorm);
    gl.bufferData(gl.ARRAY_BUFFER, geo.norm, gl.STATIC_DRAW);

    const vboFold = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vboFold);
    gl.bufferData(gl.ARRAY_BUFFER, geo.foldAttr, gl.STATIC_DRAW);

    const ibo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, geo.indices, gl.STATIC_DRAW);

    const wbo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, wbo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, geo.wireIndices, gl.STATIC_DRAW);

    return {
      vboPos, vboNorm, vboFold, ibo, wbo,
      count: geo.indices.length,
      wireCount: geo.wireIndices.length,
    };
  }

  _drawMesh(mesh, modelMat, vpMat, baseColor, sulcusColor, rimColor, alpha, fresnelPow, modeVal, wireframe = false, timeSec = 0) {
    const gl = this.gl;
    const mvp = Mat4.multiply(vpMat, modelMat);

    gl.bindBuffer(gl.ARRAY_BUFFER, mesh.vboPos);
    gl.enableVertexAttribArray(this.loc.aPos);
    gl.vertexAttribPointer(this.loc.aPos, 3, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, mesh.vboNorm);
    gl.enableVertexAttribArray(this.loc.aNorm);
    gl.vertexAttribPointer(this.loc.aNorm, 3, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, mesh.vboFold);
    gl.enableVertexAttribArray(this.loc.aFold);
    gl.vertexAttribPointer(this.loc.aFold, 1, gl.FLOAT, false, 0, 0);

    gl.uniformMatrix4fv(this.loc.uMVP, false, mvp);
    gl.uniformMatrix4fv(this.loc.uModel, false, modelMat);
    gl.uniform3fv(this.loc.uBaseColor, baseColor);
    gl.uniform3fv(this.loc.uSulcusColor, sulcusColor);
    gl.uniform3fv(this.loc.uRimColor, rimColor);
    gl.uniform1f(this.loc.uAlpha, alpha);
    gl.uniform1f(this.loc.uFresnelPow, fresnelPow);
    gl.uniform1f(this.loc.uPulse, timeSec);
    gl.uniform1f(this.loc.uMode, modeVal);

    if (wireframe) {
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, mesh.wbo);
      gl.drawElements(gl.LINES, mesh.wireCount, gl.UNSIGNED_SHORT, 0);
    } else {
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, mesh.ibo);
      gl.drawElements(gl.TRIANGLES, mesh.count, gl.UNSIGNED_SHORT, 0);
    }
  }

  focusCamera(rotY, rotX, zoom = 2.75) {
    this.targetRotY = rotY;
    this.targetRotX = rotX;
    this.targetZoom = zoom;
  }

  setLesion(lesion3d, predictedClass, confidencePct) {
    const classColors = {
      glioma: [0.95, 0.24, 0.36],
      meningioma: [0.68, 0.42, 0.98],
      pituitary: [0.96, 0.38, 0.68],
      notumor: [0.20, 0.83, 0.60],
    };
    const isNormal = predictedClass === "notumor" || !lesion3d || lesion3d.radius <= 0.01;
    this.lesion = {
      active: !isNormal,
      x: lesion3d?.x || 0,
      y: lesion3d?.y || 0,
      z: lesion3d?.z || 0,
      radius: lesion3d?.radius || 0.18,
      color: classColors[predictedClass] || [0.95, 0.24, 0.36],
      label: lesion3d?.region || (isNormal ? "Intact Cortex" : predictedClass),
      lobe: lesion3d?.lobe || "normal",
      confidence: confidencePct,
    };

    if (lesion3d && lesion3d.camRotY !== undefined) {
      this.focusCamera(lesion3d.camRotY, lesion3d.camRotX, isNormal ? 3.05 : 2.68);
    }
  }

  resetCamera() {
    this.focusCamera(0.52, 0.22, 3.05);
  }

  _loop(now) {
    const t = (now - this.startTime) * 0.001;
    if (!this.dragging) {
      if (this.targetRotY !== null) {
        this.rotY += (this.targetRotY - this.rotY) * 0.08;
        this.rotX += (this.targetRotX - this.rotX) * 0.08;
        this.zoom += (this.targetZoom - this.zoom) * 0.08;
        if (Math.abs(this.targetRotY - this.rotY) < 0.005 && Math.abs(this.targetRotX - this.rotX) < 0.005) {
          this.targetRotY = null;
          this.targetRotX = null;
          this.targetZoom = null;
        }
      } else if (this.autoRotate) {
        this.rotY += 0.004;
      }
      this.rotY += this.velY;
      this.rotX = Math.max(-1.25, Math.min(1.25, this.rotX + this.velX));
      this.velX *= 0.90;
      this.velY *= 0.90;
    }

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = this.canvas.clientWidth;
    const h = this.canvas.clientHeight;
    if (document.hidden || w <= 0 || h <= 0) {
      requestAnimationFrame(this._loop);
      return;
    }

    if (this.canvas.width !== Math.floor(w * dpr) || this.canvas.height !== Math.floor(h * dpr)) {
      this.canvas.width = Math.floor(w * dpr);
      this.canvas.height = Math.floor(h * dpr);
    }
    if (this.overlay && (this.overlay.width !== Math.floor(w * dpr) || this.overlay.height !== Math.floor(h * dpr))) {
      this.overlay.width = Math.floor(w * dpr);
      this.overlay.height = Math.floor(h * dpr);
    }

    if (this.gl) {
      this._renderGL(t, w, h, dpr);
    }
    requestAnimationFrame(this._loop);
  }

  _renderGL(t, w, h, dpr) {
    const gl = this.gl;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0.0, 0.0, 0.0, 0.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    const proj = Mat4.perspective((40 * Math.PI) / 180, w / h, 0.1, 30.0);
    let view = Mat4.identity();
    view = Mat4.translate(view, 0, 0.02, -this.zoom);
    const vp = Mat4.multiply(proj, view);

    let brainMat = Mat4.identity();
    brainMat = Mat4.rotateX(brainMat, this.rotX);
    brainMat = Mat4.rotateY(brainMat, this.rotY);

    gl.uniform3fv(this.loc.uCamPos, [0, 0, this.zoom]);
    gl.uniform3fv(this.loc.uLesionPos, [this.lesion.x, this.lesion.y, this.lesion.z]);
    gl.uniform1f(this.loc.uLesionActive, this.lesion.active ? 1.0 : 0.0);

    const sliceNum =
      this.cutawayClip && this.sliceAxis !== "none"
        ? this.sliceAxis === "axial" ? 1.0 : this.sliceAxis === "sagittal" ? 2.0 : 3.0
        : 0.0;
    gl.uniform1f(this.loc.uSliceMode, sliceNum);
    gl.uniform1f(this.loc.uSliceOffset, this.sliceOffset);

    const isNatural = this.mode === "natural";
    const isWire = this.mode === "wireframe";
    const isXray = this.mode === "xray";

    // Draw internal structures & tumour first when semi-translucent, or always depth-tested cleanly
    if (this.lesion.active) {
      gl.depthMask(true);
      const pulseScale = this.lesion.radius * (0.95 + 0.08 * Math.sin(t * 4.0));
      let lMat = Mat4.translate(brainMat, this.lesion.x, this.lesion.y, this.lesion.z);
      lMat = Mat4.scale(lMat, pulseScale, pulseScale * 0.9, pulseScale * 1.08);
      this._drawMesh(
        this.meshes.sphere, lMat, vp,
        this.lesion.color, this.lesion.color, [1, 0.9, 0.9],
        0.96, 1.8, 2.0, false, t
      );

      // Soft outer edema halo
      let hMat = Mat4.translate(brainMat, this.lesion.x, this.lesion.y, this.lesion.z);
      const haloScale = this.lesion.radius * (1.38 + 0.14 * Math.sin(t * 3.0));
      hMat = Mat4.scale(hMat, haloScale, haloScale, haloScale);
      this._drawMesh(
        this.meshes.sphere, hMat, vp,
        this.lesion.color, this.lesion.color, [1, 0.8, 0.85],
        0.22, 1.3, 2.0, false, t
      );
    }

    // Internal Corpus Callosum
    if (!isNatural || this.revealInside || this.cutawayClip) {
      this._drawMesh(
        this.meshes.corpus, brainMat, vp,
        [0.92, 0.86, 0.82], [0.75, 0.68, 0.65], [0.6, 0.85, 1.0],
        isNatural ? 0.85 : 0.30, 1.8, isNatural ? 1.0 : 0.0, isWire, t
      );
    }

    // Determine hemisphere translucency in Natural mode so internal tumours are always visible!
    const revealLeft = isNatural && this.revealInside && this.lesion.active && this.lesion.x <= 0.10;
    const revealRight = isNatural && this.revealInside && this.lesion.active && this.lesion.x >= -0.10;

    const leftAlpha = isNatural ? (revealLeft ? 0.44 : 0.98) : isXray ? 0.15 : isWire ? 0.28 : 0.34;
    const rightAlpha = isNatural ? (revealRight ? 0.44 : 0.98) : isXray ? 0.15 : isWire ? 0.28 : 0.34;
    const solidAlpha = isNatural ? 0.98 : isXray ? 0.22 : isWire ? 0.30 : 0.42;

    const modeVal = isNatural ? 1.0 : 0.0;
    const cortexBase = isNatural ? [0.85, 0.68, 0.67] : isXray ? [0.16, 0.55, 0.88] : [0.14, 0.48, 0.82];
    const cortexSulcus = isNatural ? [0.44, 0.23, 0.26] : [0.06, 0.20, 0.42];
    const rimCol = isNatural ? [0.92, 0.56, 0.54] : [0.25, 0.84, 1.0];

    const cereBase = isNatural ? [0.76, 0.58, 0.58] : [0.22, 0.44, 0.78];
    const cereSulcus = isNatural ? [0.36, 0.18, 0.22] : [0.12, 0.20, 0.45];

    const stemBase = isNatural ? [0.88, 0.78, 0.76] : [0.26, 0.52, 0.76];
    const stemSulcus = isNatural ? [0.62, 0.48, 0.48] : [0.14, 0.26, 0.44];

    gl.depthMask(isNatural && !this.lesion.active);
    this._drawMesh(this.meshes.cerebellum, brainMat, vp, cereBase, cereSulcus, rimCol, solidAlpha, 2.2, modeVal, isWire, t);
    this._drawMesh(this.meshes.brainstem, brainMat, vp, stemBase, stemSulcus, rimCol, solidAlpha, 2.0, modeVal, isWire, t);

    // Draw opaque hemisphere first, translucent hemisphere second
    if (leftAlpha >= rightAlpha) {
      gl.depthMask(leftAlpha > 0.9);
      this._drawMesh(this.meshes.leftHemi, brainMat, vp, cortexBase, cortexSulcus, rimCol, leftAlpha, 2.2, modeVal, isWire, t);
      gl.depthMask(rightAlpha > 0.9);
      this._drawMesh(this.meshes.rightHemi, brainMat, vp, cortexBase, cortexSulcus, rimCol, rightAlpha, 2.2, modeVal, isWire, t);
    } else {
      gl.depthMask(rightAlpha > 0.9);
      this._drawMesh(this.meshes.rightHemi, brainMat, vp, cortexBase, cortexSulcus, rimCol, rightAlpha, 2.2, modeVal, isWire, t);
      gl.depthMask(leftAlpha > 0.9);
      this._drawMesh(this.meshes.leftHemi, brainMat, vp, cortexBase, cortexSulcus, rimCol, leftAlpha, 2.2, modeVal, isWire, t);
    }
    gl.depthMask(true);

    if (this.ctx2d) {
      this._renderOverlay(t, w, h, dpr, Mat4.multiply(vp, brainMat));
    }
  }

  _renderOverlay(t, w, h, dpr, mvp) {
    const ctx = this.ctx2d;
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    // Synaptic network only in Hologram / X-Ray modes so Natural mode stays anatomically clean!
    if (this.mode === "hologram" || this.mode === "xray") {
      const projected = [];
      for (const n of this.neuralNodes) {
        const p = Mat4.projectPoint(mvp, n.x, n.y, n.z, w, h);
        if (p) projected.push({ ...p, phase: n.phase });
      }
      ctx.lineWidth = 0.7;
      for (let i = 0; i < projected.length; i += 2) {
        const a = projected[i];
        const b = projected[(i + 7) % projected.length];
        const dist = Math.hypot(a.x - b.x, a.y - b.y);
        if (dist < 64) {
          ctx.strokeStyle = `rgba(56, 189, 248, ${(0.14 * (1 - dist / 64)).toFixed(3)})`;
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.stroke();
        }
      }
      for (const p of projected) {
        const glow = 0.35 + 0.55 * (0.5 + 0.5 * Math.sin(t * 2.5 + p.phase));
        ctx.fillStyle = `rgba(125, 211, 252, ${glow.toFixed(2)})`;
        ctx.beginPath();
        ctx.arc(p.x, p.y, 1.4, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Slice plane visual indicator
    if (this.sliceAxis !== "none") {
      const s = 1.04;
      const d = this.sliceOffset;
      let corners = [];
      let sliceColor = "rgba(56, 189, 248, 0.80)";
      let fillSlice = "rgba(56, 189, 248, 0.07)";
      if (this.sliceAxis === "axial") {
        corners = [[-s, d, -s], [s, d, -s], [s, d, s], [-s, d, s]];
      } else if (this.sliceAxis === "sagittal") {
        sliceColor = "rgba(167, 139, 250, 0.80)";
        fillSlice = "rgba(167, 139, 250, 0.07)";
        corners = [[d, -s, -s], [d, s, -s], [d, s, s], [d, -s, s]];
      } else {
        sliceColor = "rgba(52, 211, 153, 0.80)";
        fillSlice = "rgba(52, 211, 153, 0.07)";
        corners = [[-s, -s, d], [s, -s, d], [s, s, d], [-s, s, d]];
      }
      const pts = corners.map((c) => Mat4.projectPoint(mvp, c[0], c[1], c[2], w, h));
      if (pts.every(Boolean)) {
        ctx.fillStyle = fillSlice;
        ctx.strokeStyle = sliceColor;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(pts[0].x, pts[0].y);
        for (let k = 1; k < 4; k++) ctx.lineTo(pts[k].x, pts[k].y);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }
    }

    // Anatomical Lesion Target Callout
    if (this.lesion.active) {
      const lp = Mat4.projectPoint(mvp, this.lesion.x, this.lesion.y, this.lesion.z, w, h);
      if (lp) {
        const pulse = 13 + 3.5 * Math.sin(t * 4.2);
        ctx.strokeStyle = "rgba(244, 63, 94, 0.95)";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(lp.x, lp.y, pulse, 0, Math.PI * 2);
        ctx.stroke();

        const boxX = Math.min(w - 224, Math.max(14, lp.x + 30));
        const boxY = Math.max(58, Math.min(h - 62, lp.y - 38));
        ctx.strokeStyle = "rgba(244, 63, 94, 0.65)";
        ctx.beginPath();
        ctx.moveTo(lp.x + pulse * 0.7, lp.y - pulse * 0.7);
        ctx.lineTo(boxX, boxY + 14);
        ctx.stroke();

        ctx.fillStyle = "rgba(15, 22, 35, 0.92)";
        ctx.strokeStyle = "rgba(251, 113, 133, 0.65)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(boxX, boxY, 224, 46, 9);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = "#fda4af";
        ctx.font = "600 12px Inter, 'Segoe UI', system-ui, sans-serif";
        ctx.fillText(this.lesion.label.slice(0, 30), boxX + 11, boxY + 19);
        ctx.fillStyle = "#cbd5e1";
        ctx.font = "500 11px 'JetBrains Mono', ui-monospace, monospace";
        ctx.fillText(`(${this.lesion.x.toFixed(2)}, ${this.lesion.y.toFixed(2)}, ${this.lesion.z.toFixed(2)}) · ${this.lesion.confidence}%`, boxX + 11, boxY + 36);
      }
    }

    ctx.restore();
  }
}
