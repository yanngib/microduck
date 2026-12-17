// Small canvas-texture panel that floats above the left controller in XR.
import * as THREE from 'three';

export class Hud {
  constructor() {
    this.canvas = document.createElement('canvas');
    this.canvas.width = 512;
    this.canvas.height = 256;
    this.ctx = this.canvas.getContext('2d');
    this.texture = new THREE.CanvasTexture(this.canvas);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.mesh = new THREE.Mesh(
      new THREE.PlaneGeometry(0.16, 0.08),
      new THREE.MeshBasicMaterial({ map: this.texture, transparent: true, depthTest: false }),
    );
    this.mesh.renderOrder = 10;
    this.mesh.position.set(0, 0.07, -0.05);
    this.mesh.rotation.x = -0.6;
    this.last = '';
  }

  draw(lines) {
    const key = lines.join('\n');
    if (key === this.last) return;
    this.last = key;
    const c = this.ctx;
    c.clearRect(0, 0, 512, 256);
    c.fillStyle = 'rgba(21,24,28,0.82)';
    c.beginPath();
    c.roundRect(4, 4, 504, 248, 18);
    c.fill();
    c.font = '600 34px system-ui, sans-serif';
    c.fillStyle = '#f2a03d';
    c.fillText(lines[0] ?? '', 24, 52);
    c.font = '26px system-ui, sans-serif';
    c.fillStyle = '#e8e6e3';
    lines.slice(1).forEach((l, i) => c.fillText(l, 24, 98 + i * 38));
    this.texture.needsUpdate = true;
  }
}
