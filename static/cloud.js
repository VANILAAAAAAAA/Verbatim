// Coloured points on a WebGL canvas, seen by a camera that turns about the centre of the scene.
(function () {
  "use strict";
  const VERT = `attribute vec3 p; attribute vec3 c; uniform mat4 m; uniform float s; varying vec3 v;
  void main() { gl_Position = m * vec4(p, 1.0); gl_PointSize = max(1.0, s / gl_Position.w); v = c; }`;
  const FRAG = `precision mediump float; varying vec3 v;
  void main() { vec2 d = gl_PointCoord - .5; if (dot(d, d) > .27) discard; gl_FragColor = vec4(v, 1.0); }`;
  const FOCAL = 2.4;

  // {n, data}: n points as 3 x uint16 in [-1, 1], then n colours as 3 x uint8
  function unpack(cloud) {
    const s = atob(cloud.data), a = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i);
    cloud.p = new Uint16Array(a.buffer, 0, 3 * cloud.n); cloud.c = a.subarray(6 * cloud.n, 9 * cloud.n); cloud.data = null; return cloud;
  }
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], unit = a => { const l = Math.hypot(...a); return a.map(x => x / l); };

  class Cloud {
    constructor(canvas) {
      this.canvas = canvas; this.n = 0; this.frame = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
      const gl = this.gl = canvas.getContext("webgl", { antialias: true, alpha: true, premultipliedAlpha: false }); if (!gl) return;
      const g = gl.createProgram(); for (const [t, src] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, FRAG]]) { const s = gl.createShader(t); gl.shaderSource(s, src); gl.compileShader(s); gl.attachShader(g, s); }
      gl.linkProgram(g); gl.useProgram(g); this.m = gl.getUniformLocation(g, "m"); this.s = gl.getUniformLocation(g, "s"); this.a = ["p", "c"].map(x => gl.getAttribLocation(g, x)); this.b = [gl.createBuffer(), gl.createBuffer()]; gl.enable(gl.DEPTH_TEST); gl.clearColor(1, 1, 1, 0);
    }
    // up and front: directions of the cloud that point up and towards the viewer
    set(cloud, up, front) {
      if (!cloud.p) unpack(cloud); const gl = this.gl; this.n = cloud.n; this.size = cloud.size;
      if (up) { const y = unit(up), z = unit(front.map((v, i) => v - y[i] * dot(front, y))); this.frame = [cross(y, z), y, z]; }
      if (!gl) return; [[cloud.p, 3, gl.UNSIGNED_SHORT], [cloud.c, 3, gl.UNSIGNED_BYTE]].forEach(([d, k, t], i) => { gl.bindBuffer(gl.ARRAY_BUFFER, this.b[i]); gl.bufferData(gl.ARRAY_BUFFER, d, gl.STATIC_DRAW); gl.enableVertexAttribArray(this.a[i]); gl.vertexAttribPointer(this.a[i], k, t, true, 0, 0); });
    }
    local(v) { return this.frame.map(r => dot(r, v)); }
    // camera at distance `far` from `look`, turned by yaw about the vertical and raised by pitch
    aim(view) {
      const { yaw: a, pitch: b, far, look = [0, 0, 0] } = view, z = [Math.sin(a) * Math.cos(b), Math.sin(b), Math.cos(a) * Math.cos(b)], x = [Math.cos(a), 0, -Math.sin(a)], y = cross(z, x);
      this.eye = look.map((v, i) => v + far * z[i]); this.axes = [x, y, z];
    }
    // position on the canvas (0 to 1) of a point given in the display frame, and whether its surface faces the camera
    at(q, n) {
      const d = q.map((v, i) => v - this.eye[i]), w = -dot(d, this.axes[2]), r = this.canvas.width / this.canvas.height;
      return { x: .5 + .5 * FOCAL * dot(d, this.axes[0]) / w / Math.max(r, 1), y: .5 - .5 * FOCAL * dot(d, this.axes[1]) / w * Math.min(r, 1), facing: n ? -dot(d, n) / Math.hypot(...d) : 1 };
    }
    draw(view) {
      const gl = this.gl; if (!gl || !this.n) return; const c = this.canvas, k = Math.min(devicePixelRatio || 1, 2), w = Math.round(c.clientWidth * k), h = Math.round(c.clientHeight * k); if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
      gl.viewport(0, 0, w, h); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); this.aim(view); const r = w / h, fx = FOCAL / Math.max(r, 1), fy = FOCAL * Math.min(r, 1), near = .1, far = 12;
      // rows of the clip matrix in the display frame, then in the frame of the stored points (0 to 1)
      const [X, Y, Z] = this.axes, e = this.eye, A = (far + near) / (far - near), B = 2 * far * near / (far - near);
      const rows = [[...X.map(v => fx * v), -fx * dot(X, e)], [...Y.map(v => fy * v), -fy * dot(Y, e)], [...Z.map(v => -A * v), A * dot(Z, e) - B], [...Z.map(v => -v), dot(Z, e)]], m = new Float32Array(16), F = this.frame;
      rows.forEach((q, i) => { let o = q[3]; for (let j = 0; j < 3; j++) { const v = q[0] * F[0][j] + q[1] * F[1][j] + q[2] * F[2][j]; m[4 * j + i] = 2 * v; o -= v; } m[12 + i] = o; });
      gl.uniformMatrix4fv(this.m, false, m); gl.uniform1f(this.s, 1.5 * this.size * fy * h / 2); gl.drawArrays(gl.POINTS, 0, this.n);
    }
  }
  window.VerbatimCloud = Cloud;
})();
