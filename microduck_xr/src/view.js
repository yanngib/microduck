// three.js view of the MuJoCo model: one Object3D per body, posed from
// data.xpos / data.xquat every frame. MuJoCo is Z-up; `root` rotates it into
// three's Y-up, so put `root` under any Y-up placement group.
import * as THREE from 'three';

export class DuckView {
  /** render: { index: render.json, bin: ArrayBuffer } (simplified visual meshes). */
  constructor(M, model, render, ballBodyName = 'ball') {
    this.M = M;
    this.model = model;
    this.root = new THREE.Group();
    this.root.rotation.x = -Math.PI / 2;

    const geoCache = new Map();
    const meshGeometry = (m) => {
      if (geoCache.has(m)) return geoCache.get(m);
      const name = M.mj_id2name(model, M.mjtObj.mjOBJ_MESH.value, m);
      const r = render.index[name];
      const pos = new Float32Array(render.bin, r.pos[0], r.pos[1]);
      const idx = new Uint32Array(render.bin, r.idx[0], r.idx[1]);
      // Flat shading: un-index so CAD edges stay crisp.
      let geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      geo.setIndex(new THREE.BufferAttribute(idx, 1));
      geo = geo.toNonIndexed();
      geo.computeVertexNormals();
      geoCache.set(m, geo);
      return geo;
    };
    const matCache = new Map();
    const material = (rgba) => {
      const key = rgba.join(',');
      if (!matCache.has(key)) {
        matCache.set(key, new THREE.MeshStandardMaterial({
          color: new THREE.Color().setRGB(rgba[0], rgba[1], rgba[2], THREE.SRGBColorSpace),
          roughness: 0.55, metalness: 0.05, transparent: rgba[3] < 1, opacity: rgba[3],
        }));
      }
      return matCache.get(key);
    };

    this.bodies = [];
    for (let b = 0; b < model.nbody; b++) {
      const o = new THREE.Group();
      this.root.add(o);
      this.bodies.push(o);
    }
    this.ballBody = M.mj_name2id(model, M.mjtObj.mjOBJ_BODY.value, ballBodyName);

    const T = M.mjtGeom;
    for (let g = 0; g < model.ngeom; g++) {
      const type = model.geom_type[g], group = model.geom_group[g];
      if (group > 2 || type === T.mjGEOM_PLANE.value) continue; // collision / floor
      const s = model.geom_size.subarray(3 * g, 3 * g + 3);
      let geo;
      if (type === T.mjGEOM_MESH.value) geo = meshGeometry(model.geom_dataid[g]);
      else if (type === T.mjGEOM_SPHERE.value) geo = new THREE.SphereGeometry(s[0], 32, 16);
      else if (type === T.mjGEOM_BOX.value) geo = new THREE.BoxGeometry(2 * s[0], 2 * s[1], 2 * s[2]);
      else if (type === T.mjGEOM_CYLINDER.value) geo = new THREE.CylinderGeometry(s[0], s[0], 2 * s[1], 24).rotateX(Math.PI / 2);
      else if (type === T.mjGEOM_CAPSULE.value) geo = new THREE.CapsuleGeometry(s[0], 2 * s[1], 8, 16).rotateX(Math.PI / 2);
      else continue;
      const matId = model.geom_matid[g];
      const rgba = matId >= 0 ? model.mat_rgba.subarray(4 * matId, 4 * matId + 4) : model.geom_rgba.subarray(4 * g, 4 * g + 4);
      const mesh = new THREE.Mesh(geo, material([...rgba]));
      const p = model.geom_pos, q = model.geom_quat;
      mesh.position.set(p[3 * g], p[3 * g + 1], p[3 * g + 2]);
      mesh.quaternion.set(q[4 * g + 1], q[4 * g + 2], q[4 * g + 3], q[4 * g]);
      mesh.castShadow = true;
      this.bodies[model.geom_bodyid[g]].add(mesh);
    }
  }

  update(data, { ballVisible = true } = {}) {
    const xpos = data.xpos, xquat = data.xquat;
    for (let b = 1; b < this.bodies.length; b++) {
      const o = this.bodies[b];
      o.position.set(xpos[3 * b], xpos[3 * b + 1], xpos[3 * b + 2]);
      o.quaternion.set(xquat[4 * b + 1], xquat[4 * b + 2], xquat[4 * b + 3], xquat[4 * b]);
    }
    if (this.ballBody >= 0) this.bodies[this.ballBody].visible = ballVisible;
  }
}
