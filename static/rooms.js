// Two point clouds of the same surface, one per photo, side by side for several methods and seen by one camera.
// The clean reference is purple, the restored target grows out of it in green, and a pixel that both cover is slate blue.
(function () {
  "use strict";
  const LAYER = `attribute vec3 a; attribute vec3 b; attribute vec3 c; attribute vec2 u;
  uniform vec3 X, Y, Z, origin, mid; uniform vec2 scale; uniform float unit, zoom, single, green, clock, size, spread; varying vec3 v;
  void main() {
    float t = green > .5 ? clamp(clock - spread * (.75 * u.x + .25 * u.y), 0., 1.) : 1.; t = t * t * (3. - 2. * t);
    vec3 p = origin + unit * mix(a, b, green * t) - mid, q = vec3(dot(p, X), dot(p, Y), dot(p, Z)); v = single > .5 ? c.xxx : c;
    gl_Position = vec4(q.x * scale.x, -q.y * scale.y, clamp(q.z * zoom, -.99, .99), 1.); gl_PointSize = size * (1. + 1.1 * green * sin(3.1416 * t));
    if (green > .5 && t <= 0.) gl_Position = vec4(3., 3., 0., 1.);
  }`;
  const PAINT = `precision mediump float; varying vec3 v; uniform float flag; void main() { gl_FragColor = vec4(.08 + .92 * v, flag); }`;
  const SCREEN = `attribute vec2 a; varying vec2 w; void main() { w = .5 + .5 * a; gl_Position = vec4(a, 0., 1.); }`;
  const MIX = `precision mediump float; varying vec2 w; uniform sampler2D s; uniform vec2 d;
  float l(float x) { return max(0., (x - .08) / .92); }
  vec3 one(vec2 o) {
    vec4 t = texture2D(s, w + o); if (t.a < .1) return vec3(1.); vec3 back = vec3(.965); if (t.a > .5) return t.r > 0. ? vec3(l(t.r), l(t.g), l(t.b)) : back;
    if (t.r > 0.) back = vec3(clamp(.765 + .235 * l(t.r), 0., .965)); float p = l(t.g), g = l(t.b);
    if (t.g > 0. && t.b > 0.) return vec3(.349, .404, .459) * (.62 + .84 * min(p, g));
    if (t.g > 0.) return vec3(.451, .263, .510) * (.70 + .58 * p); if (t.b > 0.) return vec3(.02, .667, .565) * (.79 + .42 * g); return back;
  }
  void main() { gl_FragColor = vec4((one(d * vec2(.25, .25)) + one(d * vec2(-.25, .25)) + one(d * vec2(.25, -.25)) + one(d * vec2(-.25, -.25))) / 4., 1.); }`;
  const bytes = s => { const t = atob(s), a = new Uint8Array(t.length); for (let i = 0; i < t.length; i++) a[i] = t.charCodeAt(i); return a; };

  class Rooms {
    constructor(canvas) {
      this.canvas = canvas; const gl = this.gl = canvas.getContext("webgl", { antialias: false, alpha: false }); if (!gl) return;
      const program = (v, f) => { const g = gl.createProgram(); for (const [t, src] of [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]]) { const s = gl.createShader(t); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(s)); gl.attachShader(g, s); } gl.linkProgram(g); g.u = n => g["_" + n] || (g["_" + n] = gl.getUniformLocation(g, n)); g.a = n => gl.getAttribLocation(g, n); return g; };
      this.layer = program(LAYER, PAINT); this.mix = program(SCREEN, MIX); this.quad = this.buffer(new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1])); this.tex = gl.createTexture(); this.deep = gl.createRenderbuffer(); this.fbo = gl.createFramebuffer();
    }
    buffer(d) { const gl = this.gl, b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, d, gl.STATIC_DRAW); return b; }
    // moves a scene to the graphics card once
    prepare(s) {
      if (s.ready || !this.gl) return s; const n = s.m, back = new Int16Array(bytes(s.back).buffer), rgb = bytes(s.colour), p = new Int16Array(3 * n), c = new Uint8Array(3 * n); s.count = n;
      for (let i = 0, k = 0, step = 7919; i < n; i++, k = (k + step) % n) for (let j = 0; j < 3; j++) { p[3 * i + j] = back[3 * k + j]; c[3 * i + j] = rgb[3 * k + j]; }      // mixed order, so that a part of the list covers the whole scene
      const grey = new Uint8Array(n); for (let i = 0; i < n; i++) grey[i] = .299 * c[3 * i] + .587 * c[3 * i + 1] + .114 * c[3 * i + 2]; s.back = this.buffer(p); s.colour = this.buffer(c); s.grey = this.buffer(grey); s.sweep = this.buffer(bytes(s.sweep)); s.light = this.buffer(bytes(s.light));
      for (const m of Object.values(s.methods)) for (const k of ["a", "b", "light"]) m[k] = this.buffer(k === "light" ? bytes(m[k]) : new Int16Array(bytes(m[k]).buffer)); s.ready = true; return s;
    }
    bind(name, b, k, type, norm) { const gl = this.gl, a = this.layer.a(name); if (a < 0) return; if (!b) { gl.disableVertexAttribArray(a); gl.vertexAttrib3f(a, 0, 0, 0); return; } gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, k, type, norm, 0, 0); }
    axes(yaw, pitch) { const c = Math.cos(yaw), s = Math.sin(yaw), a = Math.cos(pitch), b = Math.sin(pitch); return [[c, 0, -s], [-s * b, a, -c * b], [s * a, b, c * a]]; }
    // panels: {x, y, w, h} in CSS pixels, method or null for the scene in colour; returns nothing, draws everything
    draw(s, view, panels) {
      const gl = this.gl; if (!gl || !s.ready) return; const cv = this.canvas, k = Math.min(devicePixelRatio || 1, 2), W = Math.round(cv.clientWidth * k), H = Math.round(cv.clientHeight * k), q = k < 1.5 ? 2 : 1;
      if (cv.width !== W || cv.height !== H || !this.w) {
        cv.width = W; cv.height = H; this.w = W * q; this.h = H * q; gl.bindTexture(gl.TEXTURE_2D, this.tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, this.w, this.h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null); for (const x of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, x, gl.CLAMP_TO_EDGE); for (const x of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, x, gl.NEAREST);
        gl.bindRenderbuffer(gl.RENDERBUFFER, this.deep); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT16, this.w, this.h); gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.tex, 0); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.deep);
      }
      const g = this.layer, f = k * q, [X, Y, Z] = this.axes(view.yaw, view.pitch), SH = gl.SHORT, UB = gl.UNSIGNED_BYTE; gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo); gl.useProgram(g); gl.enable(gl.DEPTH_TEST); gl.disable(gl.SCISSOR_TEST); gl.colorMask(true, true, true, true); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.uniform3fv(g.u("X"), X); gl.uniform3fv(g.u("Y"), Y); gl.uniform3fv(g.u("Z"), Z); gl.uniform3fv(g.u("origin"), s.origin); gl.uniform1f(g.u("unit"), s.step); gl.uniform1f(g.u("spread"), 1.6); gl.enable(gl.SCISSOR_TEST);
      for (const p of panels) {
        const w = p.w * f, h = p.h * f, box = [Math.round(p.x * f), Math.round(this.h - (p.y + p.h) * f), Math.round(w), Math.round(h)], whole = !p.method, mid = whole ? s.smid : s.mid, fit = whole ? s.sfit : s.fit, z = (whole ? .96 : .84) * view.near * Math.min(w / fit[0], h / fit[1]); p.scale = z / f; p.mid = mid;
        gl.viewport(...box); gl.scissor(...box); gl.uniform3fv(g.u("mid"), mid); gl.uniform2f(g.u("scale"), 2 * z / w, 2 * z / h); gl.uniform1f(g.u("zoom"), .5 / Math.hypot(s.sfit[0], s.sfit[1])); gl.uniform1f(g.u("green"), 0); gl.uniform1f(g.u("flag"), whole ? 1 : 0); gl.uniform1f(g.u("single"), whole ? 0 : 1); gl.colorMask(true, true, true, true); gl.clearColor(0, 0, 0, .25); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        this.bind("a", s.back, 3, SH); this.bind("b", null); this.bind("u", null); gl.uniform1f(g.u("size"), Math.max(1.5 * f, 2.6 * s.sfit[0] / 512 * z));
        if (whole) { this.bind("c", s.colour, 3, UB, true); gl.colorMask(true, true, true, true); gl.drawArrays(gl.POINTS, 0, s.count); continue; }
        this.bind("c", s.grey, 1, UB, true); gl.colorMask(true, false, false, false); gl.drawArrays(gl.POINTS, 0, Math.round(s.count * .7));
        const m = s.methods[p.method]; this.bind("u", s.sweep, 2, UB, true); gl.uniform1f(g.u("size"), Math.max(1.5 * f, (s.n > 20000 ? 2.2 : 1.6) * s.space * z)); gl.uniform1f(g.u("clock"), p.clock);
        this.bind("a", m.a, 3, SH); this.bind("b", m.b, 3, SH); gl.clear(gl.DEPTH_BUFFER_BIT); this.bind("c", s.light, 1, UB, true); gl.colorMask(false, true, false, false); gl.drawArrays(gl.POINTS, 0, s.n);
        if (p.clock > 0) { gl.clear(gl.DEPTH_BUFFER_BIT); this.bind("c", m.light, 1, UB, true); gl.uniform1f(g.u("green"), 1); gl.colorMask(false, false, true, false); gl.drawArrays(gl.POINTS, 0, s.n); }
      }
      gl.disable(gl.SCISSOR_TEST); gl.disable(gl.DEPTH_TEST); gl.colorMask(true, true, true, true); gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, W, H); gl.useProgram(this.mix); for (const n of ["a", "b", "c", "u"]) { const a = g.a(n); if (a >= 0) gl.disableVertexAttribArray(a); }
      const a = this.mix.a("a"); gl.bindBuffer(gl.ARRAY_BUFFER, this.quad); gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, 2, gl.FLOAT, false, 0, 0); gl.bindTexture(gl.TEXTURE_2D, this.tex); gl.uniform2f(this.mix.u("d"), q > 1 ? 1 / W : 0, q > 1 ? 1 / H : 0); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }
    // place of a point inside a panel, in CSS pixels
    at(p, view, panel) { const [X, Y] = this.axes(view.yaw, view.pitch), d = p.map((v, i) => v - panel.mid[i]), dot = a => a[0] * d[0] + a[1] * d[1] + a[2] * d[2]; return [panel.w / 2 + dot(X) * panel.scale, panel.h / 2 + dot(Y) * panel.scale]; }
  }
  window.VerbatimRooms = Rooms;
})();
