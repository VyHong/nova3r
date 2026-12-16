"use strict";

const scenes = JSON.parse(document.getElementById("scenes").textContent);
const heroPanorama = document.querySelector(".hero-panorama");
const heroScene = scenes.find(scene => scene.label === "Library") ?? scenes[0];
if (heroPanorama && heroScene) heroPanorama.src = heroScene.panorama;
const afterParsing = document.readyState === "loading"
  ? new Promise(resolve => document.addEventListener("DOMContentLoaded", resolve, { once: true }))
  : Promise.resolve();
const heroDataReady = document.getElementById("hero-data")
  ? Promise.resolve()
  : new Promise(resolve => {
      window.__heroReady = resolve;
      afterParsing.then(resolve);
    });
const carousel = document.getElementById("scene");
const previous = document.getElementById("previous");
const next = document.getElementById("next");
const panorama = document.getElementById("panorama");
const panoramaMedia = document.getElementById("panorama-media");
const viewport = document.getElementById("mesh-viewport");
const canvas = document.getElementById("view");
const meshFill = viewport.querySelector(".loading-fill");
const panoramaFill = panoramaMedia.querySelector(".loading-fill");
const status = document.getElementById("status");
const mode = document.getElementById("mode");
const shading = document.getElementById("shading");
const gl = canvas.getContext("webgl2", { antialias: true });
const pointers = new Map();
const moveKeys = new Set();
const meshCache = new Map();
let moveFrame;
let lastMoveTime = 0;
let program;
let uniforms;
let buffers = [];
let indexCount = 0;
let loadId = 0;
let panoramaLoadId = 0;
const fieldScale = 2.05;
let yaw, pitch, distance, target;
let sceneIndex = 0;
let overview = true;
let meshBounds;
let camera;
let activeWorker;
let workerUrl;
let heroRequested = false;
let frame;
let shaded = false;

function shader(type, source) {
  const compiled = gl.createShader(type);
  gl.shaderSource(compiled, source);
  gl.compileShader(compiled);
  if (!gl.getShaderParameter(compiled, gl.COMPILE_STATUS)) {
    throw new Error(gl.getShaderInfoLog(compiled));
  }
  return compiled;
}

function init() {
  if (!gl) throw new Error("WebGL 2 is unavailable in this browser.");
  program = gl.createProgram();
  gl.attachShader(program, shader(gl.VERTEX_SHADER, `#version 300 es
    layout(location=0) in vec3 position;
    layout(location=1) in vec3 rgb;
    uniform vec3 right, up, back, target;
    uniform float distance, xScale, yScale;
    out vec3 color, point, viewVec;
    void main() {
      point = position * 0.5;
      color = rgb;
      vec3 p = point - target;
      viewVec = back * distance - p;
      float depth = distance - dot(back, p);
      gl_Position = vec4(dot(right,p) * xScale, dot(up,p) * yScale,
                        depth * 1.000067 - 0.002000, depth);
    }`));
  gl.attachShader(program, shader(gl.FRAGMENT_SHADER, `#version 300 es
    precision highp float;
    in vec3 color, point, viewVec;
    uniform bool shaded;
    uniform bool hideCeiling;
    uniform float ceilingHeight;
    uniform bool trimRoofBand;
    uniform float exteriorWallHeight;
    uniform vec4 wallInterior;
    out vec4 pixel;
    void main() {
      vec3 surface = color;
      vec3 rawNormal = cross(dFdx(point), dFdy(point));
      float normalLen = length(rawNormal);
      vec3 normal = normalLen > 1e-8 ? rawNormal / normalLen : vec3(0.0, 1.0, 0.0);
      bool ceiling = point.y >= ceilingHeight && (trimRoofBand || abs(normal.y) > 0.60);
      if (hideCeiling && ceiling) {
        bool perimeter = point.x < wallInterior.x || point.x > wallInterior.y
                      || point.z < wallInterior.z || point.z > wallInterior.w;
        bool keepWall = trimRoofBand && perimeter && abs(normal.y) < 0.55
                     && point.y < exteriorWallHeight;
        if (!keepWall) discard;
      }
      if (shaded) {
        float light = 0.47 + 0.53 * abs(dot(normal,normalize(vec3(0.35,0.85,0.40))));
        surface = vec3(0.60,0.72,0.89) * light;
      } else {
        const vec3 coral = vec3(235.0, 114.0, 132.0) / 255.0;
        float coralWeight = 1.0 - smoothstep(0.02, 0.08, distance(color, coral));
        if (coralWeight > 0.0) {
          vec3 viewDir = normalize(viewVec);
          vec3 n = dot(normal, viewDir) < 0.0 ? -normal : normal;
          float ndv = clamp(dot(n, viewDir), 0.0, 1.0);
          float hemi = 0.5 + 0.5 * n.y;
          float key = max(0.0, dot(n, normalize(vec3(0.55, 0.75, 0.36))));
          float fill = max(0.0, dot(n, normalize(vec3(-0.65, 0.30, -0.70))));
          float rim = 0.76 + 0.24 * pow(ndv, 0.55);
          float coralLight = (0.34 + 0.18 * hemi + 0.48 * key + 0.18 * fill) * rim;
          surface = mix(surface, surface * coralLight, coralWeight);
        }
      }
      pixel = vec4(surface, 1.0);
    }`));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(program));
  }
  gl.useProgram(program);
  uniforms = Object.fromEntries(
    ["right", "up", "back", "target", "distance", "xScale", "yScale", "shaded", "hideCeiling", "ceilingHeight", "trimRoofBand",
     "exteriorWallHeight", "wallInterior"]
      .map(name => [name, gl.getUniformLocation(program, name)])
  );
  gl.enable(gl.DEPTH_TEST);
  gl.clearColor(0.918, 0.941, 0.976, 1);
}

function basis() {
  const sy = Math.sin(yaw), cy = Math.cos(yaw);
  const sp = Math.sin(pitch), cp = Math.cos(pitch);
  const axes = {
    right: [cy, 0, -sy],
    up: [-sp * sy, cp, -sp * cy],
    back: [cp * sy, sp, cp * cy],
  };
  if (overview) return axes;
  for (const name of Object.keys(axes)) {
    const [x, y, z] = axes[name];
    axes[name] = camera.axes[0].map((right, i) =>
      x * right + y * camera.axes[1][i] + z * camera.axes[2][i]
    );
  }
  return axes;
}

function draw() {
  frame = undefined;
  if (!uniforms) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
  const width = Math.max(1, Math.round(canvas.clientWidth * dpr));
  const height = Math.max(1, Math.round(canvas.clientHeight * dpr));
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  gl.viewport(0, 0, width, height);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  if (!indexCount) return;
  const axes = basis();
  for (const [name, value] of Object.entries(axes)) gl.uniform3fv(uniforms[name], value);
  gl.uniform3fv(uniforms.target, target);
  gl.uniform1f(uniforms.distance, distance);
  gl.uniform1f(uniforms.xScale, fieldScale * Math.min(1, height / width));
  gl.uniform1f(uniforms.yScale, fieldScale * Math.min(1, width / height));
  gl.uniform1i(uniforms.shaded, Number(shaded));
  const scene = scenes[sceneIndex];
  gl.uniform1f(uniforms.ceilingHeight, scene.roof_cut_height ?? meshBounds.ceiling);
  gl.uniform1i(uniforms.trimRoofBand, Number(scene.roof_cut_height !== undefined));
  gl.uniform1f(uniforms.exteriorWallHeight, scene.exterior_wall_height ?? 0);
  const border = 0.10;
  const {min, max} = meshBounds;
  gl.uniform4f(uniforms.wallInterior, min[0] + border, max[0] - border,
    min[2] + border, max[2] - border);
  gl.uniform1i(uniforms.hideCeiling, Number(isOutsideRoom(axes.back)));
  gl.drawElements(gl.TRIANGLES, indexCount, gl.UNSIGNED_INT, 0);
  if (viewport.dataset.state === "loading") {
    setProgress(meshFill, 1);
    viewport.dataset.state = "ready";
    canvas.setAttribute("aria-busy", "false");
    showHeroTurntable();
  }
}

function isOutsideRoom(back) {
  const margin = 0.006;
  return target.some((component, axis) => {
    const eye = component + back[axis] * distance;
    return eye < meshBounds.min[axis] - margin || eye > meshBounds.max[axis] + margin;
  });
}

function setCameraMode(exterior) {
  overview = exterior;
  mode.textContent = exterior ? "Inside view" : "Overview";
}

function redraw() {
  if (frame === undefined) frame = requestAnimationFrame(draw);
}

function reset() {
  const pose = scenes[sceneIndex].overview_pose;
  yaw = overview ? (pose?.yaw ?? 0.66) : 0;
  pitch = overview ? (pose?.pitch ?? 0.54) : 0;
  distance = overview ? (pose?.distance ?? 1.8) : 0.17;
  // The eye is target + back * distance. Put the indoor orbit pivot just
  // ahead of the original panorama camera so the opening eye matches it.
  target = overview ? [0, 0, 0] : camera.center.map((component, axis) =>
    component - camera.axes[2][axis] * distance
  );
  redraw();
}

function upload(kind, data) {
  const buffer = gl.createBuffer();
  buffers.push(buffer);
  gl.bindBuffer(kind, buffer);
  gl.bufferData(kind, data, gl.STATIC_DRAW);
}

function setProgress(fill, fraction) {
  fill.style.transition = fraction === 0 ? "none" : "";
  fill.style.setProperty("--load-fraction", fraction);
}

function nextPaint() {
  return new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
}

async function showHeroTurntable() {
  if (heroRequested || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  heroRequested = true;
  await heroDataReady;
  // The animation is decorative. Start decoding as soon as hero-data arrives,
  // without waiting behind the remaining 30 MB of deferred scene meshes.
  await nextPaint();
  const hero = document.querySelector(".hero-turntable");
  const dataEl = document.getElementById("hero-data");
  if (!hero || !dataEl) return;
  const markReady = () => hero.parentElement.classList.add("has-turntable");
  hero.addEventListener("load", markReady, { once: true });
  hero.src = "data:image/webp;base64," + dataEl.textContent;
  if (hero.complete && hero.naturalWidth > 0) markReady();
}

function showMeshError(message) {
  viewport.dataset.state = "error";
  canvas.setAttribute("aria-busy", "false");
  status.textContent = message || "Could not load the mesh.";
  showHeroTurntable();
}

function displayMesh({ positions, colors, indices, bounds }) {
  meshBounds = bounds;
  for (const buffer of buffers) gl.deleteBuffer(buffer);
  buffers = [];
  upload(gl.ARRAY_BUFFER, positions);
  gl.vertexAttribPointer(0, 3, gl.SHORT, true, 0, 0);
  gl.enableVertexAttribArray(0);
  upload(gl.ARRAY_BUFFER, colors);
  gl.vertexAttribPointer(1, 3, gl.UNSIGNED_BYTE, true, 0, 0);
  gl.enableVertexAttribArray(1);
  upload(gl.ELEMENT_ARRAY_BUFFER, indices);
  indexCount = indices.length;
  status.textContent = `${(indexCount / 3).toLocaleString("en-US")} triangles`;
  redraw();
}

async function loadMesh() {
  const id = ++loadId;
  activeWorker?.terminate();
  activeWorker = undefined;
  const index = sceneIndex;
  camera = scenes[index].camera;
  reset();
  const cached = meshCache.get(index);
  if (cached && uniforms) {
    setProgress(meshFill, 1);
    viewport.dataset.state = "ready";
    canvas.setAttribute("aria-busy", "false");
    displayMesh(cached);
    showHeroTurntable();
    return;
  }
  indexCount = 0;
  setProgress(meshFill, 0);
  viewport.dataset.state = "loading";
  canvas.setAttribute("aria-busy", "true");
  status.textContent = "Loading mesh…";
  redraw();
  try {
    if (!uniforms) throw new Error("The 3D viewer requires WebGL 2.");
    await nextPaint();
    // Only the opening mesh is embedded before this script. Other meshes wait
    // for their data to be available, and are decoded only when selected.
    if (index !== 0) await afterParsing;
    if (id !== loadId) return;
    const payload = document.getElementById(`mesh-data-${index}`).textContent;
    workerUrl ??= URL.createObjectURL(new Blob(
      [document.getElementById("mesh-worker").textContent], { type: "text/javascript" }
    ));
    const worker = new Worker(workerUrl);
    activeWorker = worker;
    worker.onmessage = ({data}) => {
      if (id !== loadId) return;
      if (typeof data.progress === "number") {
        setProgress(meshFill, data.progress);
        return;
      }
      worker.terminate();
      activeWorker = undefined;
      if (data.error) showMeshError(data.error);
      else {
        meshCache.set(index, data);
        displayMesh(data);
      }
    };
    worker.onerror = () => {
      if (id !== loadId) return;
      worker.terminate();
      activeWorker = undefined;
      showMeshError("The mesh decoder could not start.");
    };
    worker.postMessage(payload);
  } catch (error) {
    if (id === loadId) showMeshError(error.message);
  }
}

async function loadPanorama(scene) {
  const id = ++panoramaLoadId;
  setProgress(panoramaFill, 0);
  panoramaMedia.dataset.state = "loading";
  panoramaMedia.setAttribute("aria-busy", "true");
  panorama.alt = `Input panorama for ${scene.label}`;
  await nextPaint();
  if (id !== panoramaLoadId) return;
  setProgress(panoramaFill, 0.3);
  panorama.src = scene.panorama;
  let state = "ready";
  try {
    await panorama.decode();
  } catch {
    state = "error";
  }
  if (id !== panoramaLoadId) return;
  if (state === "ready") setProgress(panoramaFill, 1);
  panoramaMedia.dataset.state = state;
  panoramaMedia.setAttribute("aria-busy", "false");
}

function selectScene(index) {
  sceneIndex = index;
  const scene = scenes[index];
  for (const [i, card] of [...carousel.children].entries()) {
    card.setAttribute("aria-pressed", String(i === index));
  }
  const selected = carousel.children[index];
  const carouselBounds = carousel.getBoundingClientRect();
  const cardBounds = selected.getBoundingClientRect();
  if (cardBounds.left < carouselBounds.left || cardBounds.right > carouselBounds.right) {
    carousel.scrollLeft += cardBounds.left - carouselBounds.left;
  }
  previous.disabled = index === 0;
  next.disabled = index === scenes.length - 1;
  loadPanorama(scene);
  setCameraMode(true);
  loadMesh();
}

function makeCarousel() {
  const cards = scenes.map((scene, index) => {
    const card = document.createElement("button");
    const thumb = document.createElement("img");
    card.type = "button";
    card.className = "scene-card";
    thumb.src = scene.panorama;
    thumb.alt = "";
    card.setAttribute("aria-label", scene.label);
    card.append(thumb);
    card.addEventListener("click", () => selectScene(index));
    return card;
  });
  carousel.replaceChildren(...cards);
  carousel.addEventListener("keydown", event => {
    const step = {ArrowLeft: -1, ArrowRight: 1}[event.key];
    if (!step) return;
    const current = cards.indexOf(event.target);
    if (current === -1) return;
    event.preventDefault();
    const next = (current + step + cards.length) % cards.length;
    cards[next].focus();
    selectScene(next);
  });
}

function orbit(dx, dy) {
  yaw -= dx * 0.006;
  pitch = Math.max(-1.52, Math.min(1.52, pitch + dy * 0.006));
}

function zoom(factor) {
  distance = Math.max(0.012, Math.min(18, distance * factor));
}

function pan(dx, dy) {
  const {right, up} = basis();
  const factor = 2 * distance / (Math.min(canvas.clientWidth, canvas.clientHeight) * fieldScale);
  target = target.map((value, i) => value + factor * (-dx * right[i] + dy * up[i]));
}

canvas.addEventListener("pointerdown", event => {
  if (event.button !== 0 && event.button !== 1) return;
  if (event.button === 1) event.preventDefault();
  canvas.focus({ preventScroll: true });
  canvas.setPointerCapture(event.pointerId);
  pointers.set(event.pointerId, [event.clientX, event.clientY]);
});
canvas.addEventListener("pointermove", event => {
  const previous = pointers.get(event.pointerId);
  if (!previous) return;
  const current = [event.clientX, event.clientY];
  pointers.set(event.pointerId, current);
  if (pointers.size === 2) {
    const other = [...pointers.entries()].find(([id]) => id !== event.pointerId)[1];
    const oldGap = Math.hypot(previous[0] - other[0], previous[1] - other[1]);
    const newGap = Math.hypot(current[0] - other[0], current[1] - other[1]);
    if (oldGap > 2 && newGap > 2) zoom(oldGap / newGap);
  } else if (pointers.size === 1) {
    const dx = current[0] - previous[0], dy = current[1] - previous[1];
    if ((event.buttons & 4) || event.shiftKey) pan(dx, dy);
    else orbit(dx, dy);
  }
  redraw();
});
for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) {
  canvas.addEventListener(name, event => pointers.delete(event.pointerId));
}
canvas.addEventListener("auxclick", event => {
  if (event.button === 1) event.preventDefault();
});
canvas.addEventListener("wheel", event => {
  event.preventDefault();
  const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? canvas.clientHeight : 1;
  zoom(Math.exp(event.deltaY * unit * 0.0015));
  redraw();
}, { passive: false });
function isEditableTarget(element) {
  return element instanceof HTMLElement && (
    element.isContentEditable ||
    ["INPUT", "TEXTAREA", "SELECT"].includes(element.tagName)
  );
}

function isViewerVisible() {
  if (document.activeElement === canvas) return true;
  const rect = viewport.getBoundingClientRect();
  return rect.bottom > 0 && rect.top < window.innerHeight;
}

function stepMovement(now) {
  moveFrame = undefined;
  if (!moveKeys.size || !indexCount) return;
  const dt = Math.min(0.05, Math.max(0, (now - lastMoveTime) / 1000));
  lastMoveTime = now;
  const forward = (moveKeys.has("w") ? 1 : 0) - (moveKeys.has("s") ? 1 : 0);
  const strafe = (moveKeys.has("d") ? 1 : 0) - (moveKeys.has("a") ? 1 : 0);
  const lift = (moveKeys.has("e") ? 1 : 0) - (moveKeys.has("q") ? 1 : 0);
  const mag = Math.hypot(forward, strafe, lift);
  if (mag > 0 && dt > 0) {
    const { right, up, back } = basis();
    const speed = Math.max(0.22, Math.min(2.0, distance)) * 0.55;
    const step = (speed * dt) / mag;
    target = target.map((value, i) =>
      value + step * (strafe * right[i] + lift * up[i] - forward * back[i])
    );
    redraw();
  }
  moveFrame = requestAnimationFrame(stepMovement);
}

function stopMovement() {
  moveKeys.clear();
  if (moveFrame !== undefined) {
    cancelAnimationFrame(moveFrame);
    moveFrame = undefined;
  }
}

window.addEventListener("keydown", event => {
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  if (isEditableTarget(event.target) || !isViewerVisible()) return;
  const key = event.key.toLowerCase();
  if (!["w", "a", "s", "d", "q", "e"].includes(key)) return;
  event.preventDefault();
  if (!moveKeys.has(key)) {
    moveKeys.add(key);
    if (moveFrame === undefined) {
      lastMoveTime = performance.now();
      moveFrame = requestAnimationFrame(stepMovement);
    }
  }
});
window.addEventListener("keyup", event => {
  const key = event.key.toLowerCase();
  if (!moveKeys.delete(key)) return;
  if (!moveKeys.size && moveFrame !== undefined) {
    cancelAnimationFrame(moveFrame);
    moveFrame = undefined;
  }
});
window.addEventListener("blur", stopMovement);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stopMovement();
});
canvas.addEventListener("keydown", event => {
  const movement = {
    ArrowLeft: [-18, 0], ArrowRight: [18, 0], ArrowUp: [0, -18], ArrowDown: [0, 18],
  }[event.key];
  if (movement) orbit(...movement);
  else if (event.key === "+" || event.key === "=") zoom(0.85);
  else if (event.key === "-" || event.key === "−") zoom(1.18);
  else return;
  event.preventDefault();
  redraw();
});
document.getElementById("reset").addEventListener("click", reset);
shading.addEventListener("click", () => {
  shaded = !shaded;
  shading.setAttribute("aria-pressed", String(shaded));
  viewport.dataset.shaded = String(shaded);
  redraw();
});
mode.addEventListener("click", () => {
  setCameraMode(!overview);
  reset();
});
new ResizeObserver(redraw).observe(canvas);
try {
  init();
} catch (error) {
  console.error(error);
}
makeCarousel();
previous.addEventListener("click", () => selectScene(sceneIndex - 1));
next.addEventListener("click", () => selectScene(sceneIndex + 1));
selectScene(0);
showHeroTurntable();

const comparisonZoom = document.getElementById("comparison-zoom");
const comparisonFigure = document.getElementById("comparison-figure");
comparisonZoom.addEventListener("click", () => {
  const enlarged = comparisonFigure.classList.toggle("expanded");
  comparisonZoom.setAttribute("aria-pressed", String(enlarged));
  comparisonZoom.textContent = enlarged ? "Fit figure" : "Enlarge figure";
});
