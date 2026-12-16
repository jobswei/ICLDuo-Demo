// scene.js: two independent Three.js URDF canvases. Self-rendered geometry-once +
// per-frame 4x4 transform stream; no JS kinematics. Loaded directly by index.html
// (not ES-imported); each exposes itself on window for the rest of the app.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { AssistanceReplay } from "./replay_assistance.js";

// Self-rendered URDF canvas — mirrors viser's "geometry once + transform stream":
// load each geometry payload once into a mesh per arm, then each frame apply the
// backend's 4x4 world matrices (computed by yourdfpy) straight onto the meshes.
// No JS kinematics.
const Scene3D = (() => {
  const canvas = document.getElementById("gl");
  const COL = { paper: 0xFFFFFF, surf: 0xFFFFFF, ink: 0x111111, signal: 0xFF4D00,
                rule: 0xCFCFCF };
  const MESH_FALLBACK = 0xE6EBED;
  let renderer, scene, camera, controls;
  const meshes = {};
  const ghostMeshes = {};
  let armNames = [];
  let ready = false;
  let ghostVisible = false;
  let ground, keyLight;
  const editMarkers = {};
  let editPayload = null;
  let replayEef = null;
  const replayEefLines = [];
  const replayEefMarkers = {};
  let replayEefSide = null;
  let replayEefGroup;
  let replayAssistance;

  function setReplayAssistance(row) {
    if (!ready) return;
    if (!replayAssistance && row) replayAssistance = new AssistanceReplay(scene);
    replayAssistance?.setFrame(row);
  }

  function clearReplayAssistance() { replayAssistance?.clear(); }

  function clearReplayEef() {
    if (replayEefGroup) {
      const materials = new Set();
      replayEefGroup.traverse(object => {
        if (object.geometry) object.geometry.dispose();
        if (object.material) materials.add(object.material);
      });
      for (const material of materials) material.dispose();
      scene.remove(replayEefGroup);
    }
    replayEefGroup = null; replayEef = null; replayEefSide = null;
    replayEefLines.length = 0;
    for (const key of Object.keys(replayEefMarkers)) delete replayEefMarkers[key];
  }

  function setReplayEef(layers, side, visible, start, end) {
    if (!ready) return;
    if (replayEef !== layers || replayEefSide !== side) {
      clearReplayEef(); replayEef = layers; replayEefSide = side;
      replayEefGroup = new THREE.Group(); scene.add(replayEefGroup);
      const colors = { measured: 0x737373, base: 0x2563eb, edited: 0x15803d };
      for (const [kind, layer] of Object.entries(layers)) {
        const points = layer.xyz[side];
        const material = new THREE.LineBasicMaterial({ color: colors[kind], depthTest: false, toneMapped: false });
        let first = 0;
        for (let i = 1; i <= points.length; i++) {
          if (i < points.length && layer.segment[i] === layer.segment[first]) continue;
          const geometry = new THREE.BufferGeometry().setFromPoints(
            points.slice(first, i).map(p => new THREE.Vector3().fromArray(p)));
          const line = new THREE.Line(geometry, material);
          line.renderOrder = kind === "edited" ? 92 : 91;
          line.userData = { kind, times: layer.time.slice(first, i) };
          replayEefGroup.add(line); replayEefLines.push(line); first = i;
        }
        const marker = new THREE.Mesh(new THREE.SphereGeometry(0.0015, 12, 8),
          new THREE.MeshBasicMaterial({ color: colors[kind], depthTest: false, toneMapped: false }));
        marker.renderOrder = 93; replayEefGroup.add(marker); replayEefMarkers[kind] = marker;
      }
    }
    for (const line of replayEefLines) {
      line.visible = !!visible[line.userData.kind];
      const times = line.userData.times;
      const lo = times.findIndex(t => t >= start);
      let hi = times.length;
      while (hi > 0 && times[hi - 1] > end) hi--;
      line.geometry.setDrawRange(Math.max(lo, 0), lo < 0 ? 0 : Math.max(0, hi - lo));
    }
    for (const [kind, marker] of Object.entries(replayEefMarkers)) marker.userData.enabled = !!visible[kind];
  }

  function setReplayEefCursor(time) {
    if (!replayEef) return;
    for (const [kind, marker] of Object.entries(replayEefMarkers)) {
      const layer = replayEef[kind];
      let lo = 0, hi = layer.time.length;
      while (lo < hi) { const mid = (lo + hi) >> 1; if (layer.time[mid] <= time) lo = mid + 1; else hi = mid; }
      const i = lo - 1;
      marker.visible = marker.userData.enabled && i >= 0 && time <= (layer.end?.[i] ?? layer.time.at(-1));
      if (marker.visible) marker.position.fromArray(layer.xyz[replayEefSide][i]);
    }
  }

  function focusReplayEef() {
    if (!replayEefGroup) return;
    const box = new THREE.Box3();
    for (const line of replayEefLines) {
      if (!line.visible) continue;
      const positions = line.geometry.getAttribute("position");
      const range = line.geometry.drawRange;
      for (let i = range.start; i < range.start + range.count; i++) {
        box.expandByPoint(new THREE.Vector3().fromBufferAttribute(positions, i));
      }
    }
    if (box.isEmpty()) return;
    const center = box.getCenter(new THREE.Vector3()), size = box.getSize(new THREE.Vector3());
    const radius = Math.max(size.length() / 2, 0.015);
    const fov = camera.fov * Math.PI / 180;
    const distance = radius / Math.sin(Math.atan(Math.tan(fov / 2) * Math.min(1, camera.aspect))) * 1.2;
    const direction = camera.position.clone().sub(controls.target).normalize();
    controls.target.copy(center); camera.position.copy(center).addScaledVector(direction, distance);
    camera.near = Math.max(distance / 200, 0.0001); camera.updateProjectionMatrix(); controls.update();
  }

  function initEditOverlay() {
    for (const side of ["left", "right"]) {
      const origin = new THREE.Mesh(new THREE.SphereGeometry(0.004, 12, 8),
        new THREE.MeshBasicMaterial({ color: 0x2563eb, depthTest: false }));
      origin.renderOrder = 99;
      const markers = { origin };
      scene.add(origin);
      for (const [kind, color] of [["candidate", 0x9333ea], ["selected", 0x15803d]]) {
        const arrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 1, color);
        for (const mesh of [arrow.line, arrow.cone]) {
          mesh.material.depthTest = false;
          mesh.material.depthWrite = false;
          mesh.renderOrder = kind === "selected" ? 101 : 100;
        }
        markers[kind] = arrow;
        scene.add(arrow);
      }
      editMarkers[side] = markers;
    }
    for (const id of ["edit-candidate", "edit-selected", "edit-scale"]) {
      document.getElementById(id).addEventListener("change", () => applyEditOverlay(editPayload));
    }
    applyEditOverlay(null);
  }

  function applyEditOverlay(payload) {
    editPayload = payload;
    const panel = document.getElementById("edit-overlay");
    panel.hidden = !payload?.enabled;
    for (const markers of Object.values(editMarkers)) {
      for (const marker of Object.values(markers)) marker.visible = false;
    }
    if (!payload?.available) {
      document.getElementById("edit-status").textContent = payload?.reason || "";
      document.getElementById("edit-values").textContent = "";
      return;
    }
    const scale = Number(document.getElementById("edit-scale").value);
    const candidateOn = document.getElementById("edit-candidate").checked;
    const selectedOn = document.getElementById("edit-selected").checked;
    const status = !payload.accepted ? "未接入执行队列" : payload.used_edit ? "修正已采用" : "采用 base";
    document.getElementById("edit-status").textContent = status + (payload.exploring ? " · 含探索" : "");
    const lines = [];
    for (const [side, values] of Object.entries(payload.arms)) {
      const markers = editMarkers[side];
      markers.origin.visible = true;
      markers.origin.position.fromArray(values.origin);
      for (const kind of ["candidate", "selected"]) {
        const value = values[kind];
        const delta = new THREE.Vector3().fromArray(value.delta_m);
        const length = delta.length() * scale;
        const show = kind === "candidate" ? candidateOn : selectedOn && payload.accepted && payload.used_edit;
        const arrow = markers[kind];
        arrow.visible = show && length > 0;
        if (arrow.visible) {
          arrow.position.fromArray(values.origin);
          arrow.setDirection(delta.normalize());
          // Green is narrower so coincident adopted/candidate arrows retain a
          // purple rim. No minimum vector length invents a nonzero correction.
          const head = length * 0.25;
          arrow.setLength(length, head, head * (kind === "candidate" ? 0.7 : 0.35));
        }
      }
      const label = side === "left" ? "左" : "右";
      const c = values.candidate, s = values.selected;
      const xyz = c.delta_m.map((x) => (x * 1000).toFixed(2)).join(", ");
      lines.push(`${label} 候选 ${c.magnitude_mm.toFixed(2)} mm / ${c.rotation_deg.toFixed(2)}°`);
      lines.push(`   Δxyz [${xyz}] mm`);
      lines.push(`   已采用 ${payload.accepted ? s.magnitude_mm.toFixed(2) + " mm / " + s.rotation_deg.toFixed(2) + "°" : "无"}`);
    }
    document.getElementById("edit-values").textContent = lines.join("\n");
    document.getElementById("edit-caption").textContent =
      `箭头 ×${scale}；数值为真实计划差。base_link 坐标；蓝点 = base 末端目标。` +
      `第 ${payload.row + 1} 行，源步 ${payload.planned_step}，v${payload.version}；非实测运动。`;
  }

  function clearEditOverlay(reason) {
    applyEditOverlay({ enabled: !!editPayload?.enabled, available: false, reason });
  }

  function init() {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    scene = new THREE.Scene();
    scene.background = new THREE.Color(0xFFFFFF);

    camera = new THREE.PerspectiveCamera(45, 1, 0.01, 100);
    camera.up.set(0, 0, 1);              // URDF is Z-up
    camera.position.set(0.65, -1.1, 0.72);

    controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0, 0, 0.2);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;

    // Hemisphere fill (sky/ground) for soft ambient gradient + a strong key and a
    // gentle rim, so the grey arm reads as shaped metal instead of a flat silhouette.
    scene.add(new THREE.HemisphereLight(0xffffff, 0xbfc4c9, 0.85));
    const key = new THREE.DirectionalLight(0xffffff, 2.1); key.position.set(1, -1, 2); scene.add(key);
    keyLight = key;
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    key.shadow.normalBias = 0.002;
    key.shadow.bias = -0.0001;
    key.shadow.radius = 3;
    scene.add(key.target);
    const fill = new THREE.DirectionalLight(0xffffff, 0.9); fill.position.set(-1, 1, 1); scene.add(fill);
    const rim = new THREE.DirectionalLight(0xffffff, 0.35); rim.position.set(-0.5, -1.2, 0.6); scene.add(rim);

    // drafting ground grid (Z-up: rotate the XY grid into place)
    const grid = new THREE.GridHelper(2, 20, COL.rule, COL.rule);
    grid.rotation.x = Math.PI / 2;
    grid.material.opacity = 0.16; grid.material.transparent = true;
    scene.add(grid);
    ground = new THREE.Mesh(new THREE.PlaneGeometry(20, 20),
      new THREE.ShadowMaterial({ color: 0x30373D, opacity: 0.22 }));
    ground.receiveShadow = true;
    scene.add(ground);
    // world axes accent
    const axes = new THREE.AxesHelper(0.12); scene.add(axes);
    initEditOverlay();

    resize();
    window.addEventListener("resize", resize);
    animate();
  }

  function resize() {
    const r = canvas.parentElement.getBoundingClientRect();
    if (r.width < 1 || r.height < 1) return;
    renderer.setSize(r.width, r.height, false);
    camera.aspect = r.width / Math.max(r.height, 1);
    camera.updateProjectionMatrix();
    if (_framed) fitCameraToArm();
  }

  // Smoothing time constant (seconds). Each render frame the meshes ease toward
  // the latest polled pose by alpha = 1 - exp(-dt/TAU), so sparse 120ms scene
  // updates become continuous 60fps motion. Smaller = snappier, larger = floatier.
  const SMOOTH_TAU = 0.06;
  let _lastFrame = performance.now();

  function easeLayer(layer, alpha) {
    for (const arm of armNames) {
      const armMeshes = layer[arm]; if (!armMeshes) continue;
      for (const name in armMeshes) {
        const mesh = armMeshes[name];
        const u = mesh.userData;
        if (!u.tPos) continue;
        mesh.position.lerp(u.tPos, alpha);
        mesh.quaternion.slerp(u.tQuat, alpha);
        mesh.scale.copy(u.tScale);
        mesh.matrix.compose(mesh.position, mesh.quaternion, mesh.scale);
        mesh.matrixWorldNeedsUpdate = true;
      }
    }
  }

  function animate() {
    requestAnimationFrame(animate);
    replayAssistance?.render();
    const now = performance.now();
    const dt = Math.min((now - _lastFrame) / 1000, 0.1);
    _lastFrame = now;
    if (ready) {
      const alpha = 1 - Math.exp(-dt / SMOOTH_TAU);
      easeLayer(meshes, alpha);
      if (ghostVisible) easeLayer(ghostMeshes, alpha);
    }
    controls.update();
    renderer.render(scene, camera);
  }

  async function load() {
    const meta = await (await fetch("/api/meshes")).json();
    if (!meta.available) {
      document.getElementById("canvas-empty").querySelector(".big").textContent = "3D UNAVAILABLE";
      document.getElementById("canvas-empty").querySelector("div:last-child").textContent = "URDF not found on server";
      return;
    }
    armNames = (meta.arms && meta.arms.length) ? meta.arms : ["arm"];
    armNames.forEach((arm) => {
      meshes[arm] = {};
      ghostMeshes[arm] = {};
    });
    function decodeMesh(buffer) {
      const view = new DataView(buffer);
      const magic = Array.from({ length: 8 }, (_, i) => String.fromCharCode(view.getUint8(i))).join("");
      if (magic !== "EVAMESH1") throw new Error("bad mesh payload");
      const nVertices = view.getUint32(8, true);
      const nFaces = view.getUint32(12, true);
      let offset = 16;
      const positions = new Float32Array(buffer, offset, nVertices * 3); offset += nVertices * 12;
      const normals = new Float32Array(buffer, offset, nVertices * 3); offset += nVertices * 12;
      const indices = new Uint32Array(buffer, offset, nFaces * 3);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      geo.setAttribute("normal", new THREE.BufferAttribute(normals, 3));
      geo.setIndex(new THREE.BufferAttribute(indices, 1));
      geo.computeBoundingSphere();
      return geo;
    }
    const loadOne = async (file) => {
      const resp = await fetch("/meshes/" + encodeURIComponent(file));
      if (!resp.ok) throw new Error(`mesh ${file}: HTTP ${resp.status}`);
      return decodeMesh(await resp.arrayBuffer());
    };
    const solidMats = {};
    function meshColor(m) {
      const c = m.color;
      // URDF colors are authored sRGB; interpret them as such so the renderer's
      // linear pipeline doesn't darken the greys into mud.
      if (Array.isArray(c) && c.length >= 3) return new THREE.Color().setRGB(c[0], c[1], c[2], THREE.SRGBColorSpace);
      return new THREE.Color().setHex(MESH_FALLBACK, THREE.SRGBColorSpace);
    }
    function solidMaterial(m) {
      const c = Array.isArray(m.color) ? m.color.slice(0, 3).map((x) => Number(x).toFixed(4)).join(",") : "fallback";
      if (!solidMats[c]) {
        solidMats[c] = new THREE.MeshStandardMaterial(
          { color: meshColor(m), metalness: 0.08,
            roughness: 0.42,
            side: THREE.DoubleSide });
      }
      return solidMats[c];
    }

    // Download each distinct geometry payload once in parallel.
    const files = [...new Set(meta.meshes.map((m) => m.file))];
    const geos = {};
    await Promise.all(files.map(async (file) => {
      const geo = await loadOne(file);
      geos[file] = geo;
    }));

    const ghostMat = new THREE.MeshStandardMaterial(
      { color: 0x6FA8DC, metalness: 0.0, roughness: 0.9,
        transparent: true, opacity: 0.28, depthWrite: false });

    for (const m of meta.meshes) {
      const geo = geos[m.file];
      for (const arm of armNames) {
        const mesh = new THREE.Mesh(geo, solidMaterial(m));
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        mesh.matrixAutoUpdate = false;   // we drive the matrix directly each frame
        meshes[arm][m.name] = mesh;
        scene.add(mesh);
        // Translucent ghost twin: only shown when a payload carries a ghost layer
        // (MANUAL tab). Hidden by default so DEBUG sees a single solid arm.
        const ghost = new THREE.Mesh(geo, ghostMat);
        ghost.matrixAutoUpdate = false;
        ghost.visible = false;
        ghostMeshes[arm][m.name] = ghost;
        scene.add(ghost);
      }
    }
    ready = true;
    document.getElementById("canvas-empty").style.display = "none";
    window.dispatchEvent(new CustomEvent("eva:scene-ready"));
  }

  function show3DError(error) {
    console.error("3D scene unavailable", error);
    const empty = document.getElementById("canvas-empty");
    empty.style.display = "flex";
    empty.querySelector(".big").textContent = "3D UNAVAILABLE";
    const message = error && error.message ? error.message : String(error || "unknown error");
    empty.querySelector("div:last-child").textContent = message;
  }

  const _m4 = new THREE.Matrix4();
  const _m4Next = new THREE.Matrix4();
  const _p0 = new THREE.Vector3();
  const _p1 = new THREE.Vector3();
  const _q0 = new THREE.Quaternion();
  const _q1 = new THREE.Quaternion();
  const _s0 = new THREE.Vector3();
  const _s1 = new THREE.Vector3();

  function matrixFromFloats(matrix, floats, o) {
    matrix.set(floats[o], floats[o + 1], floats[o + 2], floats[o + 3],
               floats[o + 4], floats[o + 5], floats[o + 6], floats[o + 7],
               floats[o + 8], floats[o + 9], floats[o + 10], floats[o + 11],
               floats[o + 12], floats[o + 13], floats[o + 14], floats[o + 15]);
  }

  function ensureMeshTarget(mesh) {
    const u = mesh.userData;
    if (!u.tPos) {
      u.tPos = new THREE.Vector3();
      u.tQuat = new THREE.Quaternion();
      u.tScale = new THREE.Vector3(1, 1, 1);
    }
    return u;
  }

  function seedMeshTarget(mesh, u) {
    if (!u.seeded) {
      // First sample: jump straight there so we don't ease in from the origin.
      mesh.position.copy(u.tPos);
      mesh.quaternion.copy(u.tQuat);
      mesh.scale.copy(u.tScale);
      mesh.matrix.compose(mesh.position, mesh.quaternion, mesh.scale);
      mesh.matrixWorldNeedsUpdate = true;
      u.seeded = true;
    }
  }

  function setMeshTarget(mesh, immediate = false) {
    const u = ensureMeshTarget(mesh);
    _m4.decompose(u.tPos, u.tQuat, u.tScale);
    if (immediate) {
      mesh.position.copy(u.tPos);
      mesh.quaternion.copy(u.tQuat);
      mesh.scale.copy(u.tScale);
      mesh.matrix.compose(mesh.position, mesh.quaternion, mesh.scale);
      mesh.matrixWorldNeedsUpdate = true;
    } else {
      seedMeshTarget(mesh, u);
    }
  }

  function setMeshInterpolatedTarget(mesh, floats, o0, o1, a, immediate = false) {
    const u = ensureMeshTarget(mesh);
    matrixFromFloats(_m4, floats, o0);
    matrixFromFloats(_m4Next, floats, o1);
    _m4.decompose(_p0, _q0, _s0);
    _m4Next.decompose(_p1, _q1, _s1);
    u.tPos.copy(_p0).lerp(_p1, a);
    u.tQuat.copy(_q0).slerp(_q1, a);
    u.tScale.copy(_s0).lerp(_s1, a);
    if (immediate) {
      mesh.position.copy(u.tPos);
      mesh.quaternion.copy(u.tQuat);
      mesh.scale.copy(u.tScale);
      mesh.matrix.compose(mesh.position, mesh.quaternion, mesh.scale);
      mesh.matrixWorldNeedsUpdate = true;
    } else {
      seedMeshTarget(mesh, u);
    }
  }

  function applyLayer(layer, arms) {
    for (const arm of armNames) {
      const T = arms[arm]; if (!T) continue;
      const armMeshes = layer[arm]; if (!armMeshes) continue;
      for (const name in T) {
        const mesh = armMeshes[name]; if (!mesh) continue;
        const r = T[name];   // 4x4 row-major
        _m4.set(r[0][0],r[0][1],r[0][2],r[0][3],
                r[1][0],r[1][1],r[1][2],r[1][3],
                r[2][0],r[2][1],r[2][2],r[2][3],
                r[3][0],r[3][1],r[3][2],r[3][3]);
        setMeshTarget(mesh);
      }
    }
  }

  function applyTransformFrame(parts, geoms, floats, nGeoms, frameIndex, immediate = false) {
    applyEditOverlay(null);
    if (!ready) return;
    if (!nGeoms) return;
    const nFrames = Math.floor(floats.length / (nGeoms * 16));
    if (!nFrames) return;
    const frame = Math.max(0, Math.min(Number(frameIndex) || 0, nFrames - 1));
    const frame0 = Math.floor(frame);
    const frame1 = Math.min(frame0 + 1, nFrames - 1);
    const a = frame - frame0;
    const base0 = frame0 * nGeoms * 16;
    const base1 = frame1 * nGeoms * 16;
    for (let g = 0; g < nGeoms; g++) {
      const armMeshes = meshes[parts[g]]; if (!armMeshes) continue;
      const mesh = armMeshes[geoms[g]]; if (!mesh) continue;
      const o0 = base0 + g * 16;
      if (a > 1e-6 && frame1 !== frame0) {
        setMeshInterpolatedTarget(mesh, floats, o0, base1 + g * 16, a, immediate);
      } else {
        matrixFromFloats(_m4, floats, o0);
        setMeshTarget(mesh, immediate);
      }
    }
    if (!_framed) { _framed = true; requestAnimationFrame(fitCameraToArm); }
    setGhostVisible(false);
  }

  // One-shot auto-framing: after the arm receives its first real pose, fit the
  // camera so the whole robot fills the viewport. Keeps the current view direction
  // (so the operator's chosen angle is preserved) and only adjusts distance/target.
  let _framed = false;
  const _fitBox = new THREE.Box3();
  const _fitTmp = new THREE.Box3();
  const _fitCtr = new THREE.Vector3();
  const _fitSz = new THREE.Vector3();
  const _fitDir = new THREE.Vector3();
  function fitCameraToArm() {
    scene.updateMatrixWorld(true);
    _fitBox.makeEmpty();
    for (const arm of armNames) {
      const am = meshes[arm]; if (!am) continue;
      for (const name in am) {
        _fitTmp.setFromObject(am[name]);
        if (!_fitTmp.isEmpty()) _fitBox.union(_fitTmp);
      }
    }
    if (_fitBox.isEmpty()) return;
    _fitBox.getCenter(_fitCtr);
    _fitBox.getSize(_fitSz);
    const fov = camera.fov * Math.PI / 180;
    _fitDir.copy(camera.position).sub(controls.target);
    if (_fitDir.lengthSq() < 1e-6) _fitDir.set(0.9, -0.9, 0.7);
    _fitDir.normalize();
    const right = new THREE.Vector3().crossVectors(camera.up, _fitDir).normalize();
    const up = new THREE.Vector3().crossVectors(_fitDir, right).normalize();
    const tanY = Math.tan(fov / 2);
    const tanX = tanY * camera.aspect;
    let dist = 0.1;
    // Fit projected corners instead of a bounding sphere: portrait canvases
    // otherwise waste most of their width around a compact, folded robot.
    for (const x of [-1, 1]) for (const y of [-1, 1]) for (const z of [-1, 1]) {
      const corner = new THREE.Vector3(x * _fitSz.x / 2, y * _fitSz.y / 2, z * _fitSz.z / 2);
      const depth = corner.dot(_fitDir);
      dist = Math.max(dist, depth + Math.abs(corner.dot(right)) / tanX * 1.12,
        depth + Math.abs(corner.dot(up)) / tanY * 1.12);
    }
    ground.position.z = _fitBox.min.z - 0.002;
    const radius = Math.max(_fitSz.length(), 0.5);
    keyLight.target.position.copy(_fitCtr);
    keyLight.position.copy(_fitCtr).add(new THREE.Vector3(radius, -radius, radius * 2));
    Object.assign(keyLight.shadow.camera, {
      left: -radius, right: radius, top: radius, bottom: -radius,
      near: 0.01, far: radius * 5,
    });
    keyLight.shadow.camera.updateProjectionMatrix();
    controls.target.copy(_fitCtr);
    camera.position.copy(_fitCtr).addScaledVector(_fitDir, dist);
    camera.near = Math.max(dist / 200, 0.001);
    camera.far = dist * 200;
    camera.updateProjectionMatrix();
    controls.update();
  }

  // Poll handler: applies the latest per-mesh world transforms onto the solid arms.
  // A "ghost" layer (MANUAL tab) overlays the staged target qpos translucently;
  // when absent the ghost twins stay hidden so DEBUG shows a single solid arm.
  function applyTransforms(payload) {
    if (!ready || !payload) return;
    applyEditOverlay(payload.edit_overlay || null);
    const command = payload.command || payload.arms;
    if (command) applyLayer(meshes, command);
    if (command && !_framed) { _framed = true; requestAnimationFrame(fitCameraToArm); }
    if (payload.ghost) {
      setGhostVisible(true);
      applyLayer(ghostMeshes, payload.ghost);
    } else {
      setGhostVisible(false);
    }
  }

  function setGhostVisible(on) {
    ghostVisible = on;
    for (const arm of armNames) {
      const g = ghostMeshes[arm]; if (!g) continue;
      for (const name in g) g[name].visible = on;
    }
  }

  async function boot3D() {
    try {
      init();
      await load();
    } catch (error) {
      show3DError(error);
    }
  }

  boot3D();
  return { applyTransforms, applyTransformFrame, resize, clearEditOverlay,
           setReplayEef, setReplayEefCursor, clearReplayEef, focusReplayEef,
           setReplayAssistance, clearReplayAssistance };
})();
window.Scene3D = Scene3D;


// RESULT-tab replay canvas (#rt-gl): geometry-once + per-frame 4x4, driven by the
// replay clock (setFrame jumps straight to a frame's pose). Independent of Scene3D.
const ReplayScene = (() => {
  let renderer, scene, camera, controls, canvas;
  const meshes = {};
  let armNames = [], ready = false, loading = false;
  const INITIAL_CHUNK_FRAMES = 30;
  const TRANSFORM_CHUNK_FRAMES = 60;
  let xfKey = "";
  let xfGeneration = 0;
  let xfTotal = 0;
  let xfChunks = new Map();
  let xfLoads = new Map();
  const _m4Next = new THREE.Matrix4();
  const _rp0 = new THREE.Vector3(), _rp1 = new THREE.Vector3();
  const _rq0 = new THREE.Quaternion(), _rq1 = new THREE.Quaternion();
  const _rs0 = new THREE.Vector3(), _rs1 = new THREE.Vector3();
  function init() {
    canvas = document.getElementById("rt-gl");
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    scene = new THREE.Scene(); scene.background = new THREE.Color(0xffffff);
    camera = new THREE.PerspectiveCamera(45, 1, 0.01, 100);
    camera.up.set(0, 0, 1); camera.position.set(0.9, -0.9, 0.7);
    controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0, 0, 0.2); controls.enableDamping = true; controls.dampingFactor = 0.08;
    scene.add(new THREE.AmbientLight(0xffffff, 0.65));
    const k = new THREE.DirectionalLight(0xffffff, 1.1); k.position.set(1, -1, 2); scene.add(k);
    const f = new THREE.DirectionalLight(0xffffff, 0.4); f.position.set(-1, 1, 1); scene.add(f);
    const grid = new THREE.GridHelper(2, 20, 0xCFCFCF, 0xCFCFCF);
    grid.rotation.x = Math.PI / 2; grid.material.opacity = 0.5; grid.material.transparent = true;
    scene.add(grid); scene.add(new THREE.AxesHelper(0.12));
    resize(); window.addEventListener("resize", resize); loop();
  }
  function resize() {
    if (!canvas) return;
    const r = canvas.parentElement.getBoundingClientRect();
    renderer.setSize(r.width, r.height, false);
    camera.aspect = r.width / Math.max(r.height, 1); camera.updateProjectionMatrix();
  }
  function loop() { requestAnimationFrame(loop); controls.update(); renderer.render(scene, camera); }
  function decodeMesh(buffer) {
    const v = new DataView(buffer);
    const magic = Array.from({ length: 8 }, (_, i) => String.fromCharCode(v.getUint8(i))).join("");
    if (magic !== "EVAMESH1") throw new Error("bad mesh");
    const nV = v.getUint32(8, true), nF = v.getUint32(12, true);
    let off = 16;
    const pos = new Float32Array(buffer, off, nV * 3); off += nV * 12;
    const nrm = new Float32Array(buffer, off, nV * 3); off += nV * 12;
    const idx = new Uint32Array(buffer, off, nF * 3);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geo.setAttribute("normal", new THREE.BufferAttribute(nrm, 3));
    geo.setIndex(new THREE.BufferAttribute(idx, 1)); geo.computeBoundingSphere();
    return geo;
  }
  async function ensureLoaded() {
    if (ready || loading) return ready;
    loading = true;
    if (!renderer) init();
    const meta = await (await fetch("/api/meshes")).json();
    if (!meta.available) { loading = false; return false; }
    armNames = (meta.arms && meta.arms.length) ? meta.arms : ["arm"];
    armNames.forEach((a) => { meshes[a] = {}; });
    const files = [...new Set(meta.meshes.map((m) => m.file))];
    const geos = {};
    await Promise.all(files.map(async (file) => {
      const resp = await fetch("/meshes/" + encodeURIComponent(file));
      if (resp.ok) geos[file] = decodeMesh(await resp.arrayBuffer());
    }));
    const mats = {};
    const matFor = (m) => {
      const c = Array.isArray(m.color) ? m.color.slice(0, 3) : null;
      const key = c ? c.map((x) => Number(x).toFixed(3)).join(",") : "fb";
      if (!mats[key]) mats[key] = new THREE.MeshStandardMaterial({
        color: c ? new THREE.Color().setRGB(c[0], c[1], c[2], THREE.SRGBColorSpace) : new THREE.Color(0xE6EBED),
        metalness: 0.05, roughness: 0.72, side: THREE.DoubleSide });
      return mats[key];
    };
    for (const m of meta.meshes) {
      if (!geos[m.file]) continue;
      for (const arm of armNames) {
        const mesh = new THREE.Mesh(geos[m.file], matFor(m));
        mesh.matrixAutoUpdate = false; meshes[arm][m.name] = mesh; scene.add(mesh);
      }
    }
    ready = true; loading = false; requestAnimationFrame(resize);
    return true;
  }
  const _m4 = new THREE.Matrix4();
  function matrixFromFloats(mat, floats, offset) {
    mat.set(
      floats[offset], floats[offset + 1], floats[offset + 2], floats[offset + 3],
      floats[offset + 4], floats[offset + 5], floats[offset + 6], floats[offset + 7],
      floats[offset + 8], floats[offset + 9], floats[offset + 10], floats[offset + 11],
      floats[offset + 12], floats[offset + 13], floats[offset + 14], floats[offset + 15],
    );
  }

  function apply(arms) {
    if (!ready || !arms) return;
    for (const arm of armNames) {
      const T = arms[arm]; if (!T) continue;
      const am = meshes[arm]; if (!am) continue;
      for (const name in T) {
        const mesh = am[name]; if (!mesh) continue;
        const r = T[name];
        _m4.set(r[0][0],r[0][1],r[0][2],r[0][3], r[1][0],r[1][1],r[1][2],r[1][3],
                r[2][0],r[2][1],r[2][2],r[2][3], r[3][0],r[3][1],r[3][2],r[3][3]);
        mesh.matrix.copy(_m4);
        mesh.matrixWorldNeedsUpdate = true;
      }
    }
  }

  function transformKey(episodeIndex, model) {
    return String(model || "") + "|" + String(episodeIndex);
  }

  function transformRange(frame) {
    const index = Math.max(0, Math.floor(Number(frame) || 0));
    if (index < INITIAL_CHUNK_FRAMES) return [0, INITIAL_CHUNK_FRAMES];
    const start = INITIAL_CHUNK_FRAMES
      + Math.floor((index - INITIAL_CHUNK_FRAMES) / TRANSFORM_CHUNK_FRAMES)
        * TRANSFORM_CHUNK_FRAMES;
    return [start, TRANSFORM_CHUNK_FRAMES];
  }

  function parseTransformBlob(buf, start) {
    const view = new DataView(buf);
    const magic = Array.from({ length: 8 }, (_, i) => String.fromCharCode(view.getUint8(i))).join("");
    if (magic !== "EVAXFRM1") throw new Error("bad transform magic");
    const nFrames = view.getUint32(8, true);
    const nGeoms = view.getUint32(12, true);
    const hdrLen = view.getUint32(16, true);
    const keys = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 20, hdrLen)));
    const floats = new Float32Array(buf.slice(20 + hdrLen));
    if (floats.length !== nFrames * nGeoms * 16) throw new Error("bad transform length");
    const parts = [];
    const geoms = [];
    keys.forEach((key) => {
      const slash = key.indexOf("/");
      parts.push(key.slice(0, slash));
      geoms.push(key.slice(slash + 1));
    });
    return { start, nFrames, nGeoms, parts, geoms, floats };
  }

  function resetTransformChunks(key) {
    if (xfKey === key) return;
    xfKey = key;
    xfGeneration += 1;
    xfTotal = 0;
    xfChunks = new Map();
    xfLoads = new Map();
    window.__evaResultUrdfAppliedFrame = null;
  }

  async function loadChunk(key, start, count) {
    const rangeKey = `${key}:${start}:${count}`;
    if (xfChunks.has(rangeKey)) return true;
    const pending = xfLoads.get(rangeKey);
    if (pending) return pending;
    const generation = xfGeneration;
    const mq = key.split("|", 1)[0] ? "&model=" + encodeURIComponent(key.split("|", 1)[0]) : "";
    const promise = fetch(
      "/api/episode_transforms?episode_index="
      + encodeURIComponent(key.split("|").pop()) + mq
      + `&start=${start}&count=${count}`,
    ).then(async (resp) => {
      if (!resp.ok) throw new Error(`transform HTTP ${resp.status}`);
      const actualStart = Number(resp.headers.get("X-EVA-Transform-Start")) || start;
      const total = Number(resp.headers.get("X-EVA-Transform-Total")) || 0;
      const chunk = parseTransformBlob(await resp.arrayBuffer(), actualStart);
      if (generation !== xfGeneration || key !== xfKey) return false;
      xfTotal = total;
      xfChunks.set(rangeKey, chunk);
      return true;
    }).catch(() => false).finally(() => {
      xfLoads.delete(rangeKey);
    });
    xfLoads.set(rangeKey, promise);
    return promise;
  }

  async function loadEpisode(episodeIndex, model) {
    const ok = await ensureLoaded();
    const empty = document.getElementById("tp-urdf-empty");
    if (empty) empty.style.display = ok ? "none" : "flex";
    if (!ok) return false;
    const key = transformKey(episodeIndex, model);
    resetTransformChunks(key);
    return loadChunk(key, 0, INITIAL_CHUNK_FRAMES);
  }

  function applyTransformFrame(frameIndex) {
    if (!ready) return false;
    const frame = Math.max(0, Number(frameIndex) || 0);
    const chunk = [...xfChunks.values()].find((candidate) => (
      frame >= candidate.start && frame < candidate.start + candidate.nFrames
    ));
    if (!chunk) return false;
    const frameLocal = frame - chunk.start;
    const frame0 = Math.floor(frameLocal);
    const frame1 = Math.min(frame0 + 1, chunk.nFrames - 1);
    const a = frameLocal - frame0;
    const base0 = frame0 * chunk.nGeoms * 16;
    const base1 = frame1 * chunk.nGeoms * 16;
    for (let g = 0; g < chunk.nGeoms; g++) {
      const armMeshes = meshes[chunk.parts[g]]; if (!armMeshes) continue;
      const mesh = armMeshes[chunk.geoms[g]]; if (!mesh) continue;
      const o0 = base0 + g * 16;
      if (a > 1e-6 && frame1 !== frame0) {
        matrixFromFloats(_m4, chunk.floats, o0);
        matrixFromFloats(_m4Next, chunk.floats, base1 + g * 16);
        _m4.decompose(_rp0, _rq0, _rs0);
        _m4Next.decompose(_rp1, _rq1, _rs1);
        _rp0.lerp(_rp1, a);
        _rq0.slerp(_rq1, a);
        _rs0.lerp(_rs1, a);
        mesh.matrix.compose(_rp0, _rq0, _rs0);
      } else {
        matrixFromFloats(_m4, chunk.floats, o0);
        mesh.matrix.copy(_m4);
      }
      mesh.matrixWorldNeedsUpdate = true;
    }
    return true;
  }

  let _seq = 0;
  async function setFrame(episodeIndex, frame, model) {
    const key = transformKey(episodeIndex, model);
    if (xfKey !== key) await loadEpisode(episodeIndex, model);
    const generation = xfGeneration;
    if (applyTransformFrame(frame)) {
      window.__evaResultUrdfAppliedFrame = Number(frame);
      const [start, count] = transformRange(frame);
      const nextStart = start === 0 ? INITIAL_CHUNK_FRAMES : start + count;
      if (nextStart < xfTotal) loadChunk(key, nextStart, TRANSFORM_CHUNK_FRAMES);
      return;
    }
    const [start, count] = transformRange(frame);
    await loadChunk(key, start, count);
    if (generation === xfGeneration && xfKey === key && applyTransformFrame(frame)) {
      window.__evaResultUrdfAppliedFrame = Number(frame);
    }
  }
  function resizeSoon() { if (ready) requestAnimationFrame(resize); }
  return { ensureLoaded, loadEpisode, setFrame, applyTransformFrame, resizeSoon };
})();
window.ReplayScene = ReplayScene;
