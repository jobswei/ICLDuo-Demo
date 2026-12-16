// Position zonotopes from recorded Jacobians. No inferred targets or JS robot IK.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const COLORS = { inside: 0x22a06b, surface: 0xe6a023, outside: 0xe04f62 };

function boundary(arm) {
  const positions = new Float32Array(64 * 3);
  for (let corner = 0; corner < 64; corner++) {
    for (let axis = 0; axis < 3; axis++) {
      let value = 0;
      for (let joint = 0; joint < 6; joint++) {
        const sign = (corner >> (5 - joint)) & 1 ? 1 : -1;
        value += sign * arm.generators[axis][joint] * arm.alpha;
      }
      positions[corner * 3 + axis] = value;
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  if (arm.rank >= 2) {
    geometry.setIndex(arm.faces.flat());
    geometry.computeVertexNormals();
  } else if (arm.rank === 1) {
    geometry.setIndex(arm.faces[0]);
  }
  return geometry;
}

function dispose(group) {
  group.traverse(object => {
    object.geometry?.dispose();
    object.material?.dispose();
  });
  group.clear();
}

function populate(group, arm, radius) {
  dispose(group);
  const color = COLORS[arm.region];
  const boundaryGeometry = boundary(arm);
  if (arm.rank >= 2 && arm.alpha > 0) {
    const shell = new THREE.Mesh(boundaryGeometry, new THREE.MeshBasicMaterial({
      color, transparent: true, opacity: arm.region === "surface" ? 0.32 : 0.16,
      side: THREE.DoubleSide, depthTest: false, depthWrite: false, toneMapped: false,
    }));
    shell.renderOrder = 110;
    group.add(shell);
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(boundaryGeometry, 2),
      new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.42,
        depthTest: false, depthWrite: false, toneMapped: false }));
    edges.renderOrder = 111;
    group.add(edges);
  } else if (arm.rank === 1 && arm.alpha > 0) {
    group.add(new THREE.Line(boundaryGeometry, new THREE.LineBasicMaterial({
      color, transparent: true, opacity: 0.4, depthTest: false, toneMapped: false,
    })));
  } else {
    boundaryGeometry.dispose();
  }
  const delta = new THREE.Vector3().fromArray(arm.executed).sub(
    new THREE.Vector3().fromArray(arm.origin));
  const vector = new THREE.Line(new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(), delta,
  ]), new THREE.LineBasicMaterial({ color, depthTest: false, toneMapped: false }));
  vector.renderOrder = 113;
  group.add(vector);
  const marker = new THREE.Mesh(new THREE.SphereGeometry(radius * 0.06, 16, 12),
    new THREE.MeshBasicMaterial({ color, depthTest: false, toneMapped: false }));
  marker.position.copy(delta);
  marker.renderOrder = 114;
  group.add(marker);
  const origin = new THREE.Mesh(new THREE.SphereGeometry(radius * 0.017, 12, 8),
    new THREE.MeshBasicMaterial({ color: 0x77818b, depthTest: false, toneMapped: false }));
  origin.renderOrder = 112;
  group.add(origin);
}

export class AssistanceReplay {
  constructor(scene) {
    this.container = document.getElementById("replay-assistance");
    this.world = new THREE.Group();
    this.world.visible = false;
    scene.add(this.world);
    this.row = null;
    this.views = {};
    for (const side of ["left", "right"]) {
      const canvas = document.getElementById("assistance-" + side);
      const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
      renderer.setPixelRatio(window.devicePixelRatio || 1);
      renderer.setClearColor(0, 0);
      const local = new THREE.Scene(), group = new THREE.Group(), world = new THREE.Group();
      local.add(group); this.world.add(world);
      const camera = new THREE.PerspectiveCamera(38, 1, 0.000001, 100);
      camera.up.set(0, 0, 1);
      const controls = new OrbitControls(camera, canvas);
      controls.enablePan = false;
      controls.addEventListener("change", () => renderer.render(local, camera));
      this.views[side] = { renderer, local, group, world, camera, controls, canvas, radius: null };
    }
  }

  setFrame(row) {
    if (this.row === row) return;
    this.row = row;
    this.container.hidden = !row;
    this.world.visible = !!row;
    if (!row) return;
    this.container.dataset.sourceStep = String(row.source_step);
    this.container.dataset.clockId = row.clock_id;
    for (const side of ["left", "right"]) {
      const view = this.views[side], arm = row.arms[side];
      // A zero recording has no spatial range; only marker/camera size uses this
      // display scale. The zonotope itself remains exactly collapsed.
      const radius = arm.radius || 0.001;
      if (view.radius !== radius) {
        if (view.radius === null) {
          view.controls.target.set(0, 0, 0);
          view.camera.position.set(2.8, -3.2, 2.4).multiplyScalar(radius);
        } else {
          view.camera.position.sub(view.controls.target).multiplyScalar(radius / view.radius)
            .add(view.controls.target);
        }
        view.radius = radius;
        view.camera.near = radius / 1000;
        view.camera.far = radius * 1000;
        view.camera.updateProjectionMatrix();
        view.controls.update();
      }
      populate(view.group, arm, radius);
      populate(view.world, arm, radius);
      view.world.position.fromArray(arm.origin);
      view.canvas.dataset.region = arm.region;
      view.canvas.dataset.alpha = String(arm.alpha);
    }
    this.render();
  }

  render() {
    if (this.container.hidden) return;
    for (const view of Object.values(this.views)) {
      const width = view.canvas.clientWidth, height = view.canvas.clientHeight;
      if (!width || !height) continue;
      const size = view.renderer.getSize(new THREE.Vector2());
      if (size.x !== width || size.y !== height) {
        view.renderer.setSize(width, height, false);
        view.camera.aspect = width / height;
        view.camera.updateProjectionMatrix();
      }
      view.renderer.render(view.local, view.camera);
    }
  }

  clear() {
    this.setFrame(null);
    delete this.container.dataset.sourceStep;
    delete this.container.dataset.clockId;
    for (const view of Object.values(this.views)) {
      dispose(view.group); dispose(view.world);
      view.radius = null;
      delete view.canvas.dataset.region;
      delete view.canvas.dataset.alpha;
    }
  }
}
