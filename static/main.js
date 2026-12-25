(function () {
  "use strict";
  const $ = (s, e) => (e || document).querySelector(s), D = window.VERBATIM, calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const make = (tag, props, ...kids) => { const e = Object.assign(document.createElement(tag), props || {}); e.append(...kids); return e; };
  const load = src => { const i = new Image(); i.src = src; return i; };
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v)), ease = t => t < .5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;

  function thumbs(box, names, src, pick) {
    const all = names.map((n, i) => { const b = make("button", { type: "button", title: n }, make("img", { src: src(n), alt: n })); b.addEventListener("click", () => pick(i)); box.append(b); return b; });
    return i => all.forEach((b, k) => b.setAttribute("aria-pressed", String(k === i)));
  }

  // ---- blocks move from the reference that shows them onto the blurred target
  (function () {
    const N = 16, NAMES = ["books", "circus", "globe", "tearoom"].filter(n => D.hero[n]), COLOR = ["#ffffff", "#2f7fe0", "#ef7d22", "#22a366"], START = [2.3, -.1, .7, 1.5], SPREAD = 1.4, FLY = .85, DONE = 4.9, NEXT = 9.2, OPEN = 2;
    const canvas = $("#transfer canvas"), g = canvas.getContext("2d"), landed = make("canvas", { width: 1024, height: 1024 }), lg = landed.getContext("2d");
    let k = 0, clock = 0, last = 0, L, scene, visible = false, first = true, intro = false;
    const cache = {}, mark = thumbs($("#transfer .thumbs"), NAMES, n => `assets/hero/${n}/thumb.webp`, i => show(i));

    function get(n) {
      if (cache[n]) return cache[n];
      const at = m => load(`assets/hero/${n}/${m}.webp`), s = { blurred: at("blurred"), out: at("verbatim"), refs: [at("ref1"), at("ref2"), at("ref3")], blocks: [] }, v = D.hero[n];
      for (let b = 0; b < N * N; b++) {
        const x = b % N, y = Math.floor(b / N), r = v[4 * b], noise = Math.abs(Math.sin(b * 127.1 + 311.7) * 43758.5453) % 1;
        s.blocks.push({ x, y, r, cx: v[4 * b + 1], cy: v[4 * b + 2], size: v[4 * b + 3], t: START[r] + SPREAD * (.8 * (x + 1.6 * y) / (2.6 * (N - 1)) + .2 * noise), noise });
      }
      s.ready = Promise.all([s.blurred, s.out, ...s.refs].map(i => i.decode().catch(() => i.complete || new Promise(r => { i.onload = i.onerror = r; })))); return cache[n] = s;
    }
    function layout() {
      // four small photos (the blurred target and three references), an arrow, the restored picture
      const w = canvas.clientWidth, dpr = Math.min(2, devicePixelRatio || 1), narrow = w < 620, gap = 8, wide = narrow ? 0 : 74; let h, T, I, r;
      if (narrow) { r = (w - 3 * gap) / 4; I = [0, 1, 2, 3].map(i => ({ x: i * (r + gap), y: 0, s: r })); T = { x: 0, y: r + 14, s: w }; h = r + 14 + w; }
      else { const s = Math.min(348, (w - wide) / 2), x0 = (w - 2 * s - wide) / 2; r = (s - gap) / 2; I = [0, 1, 2, 3].map(i => ({ x: x0 + (i % 2) * (r + gap), y: (i >> 1) * (r + gap), s: r })); T = { x: x0 + s + wide, y: 0, s }; h = s; }
      h = Math.ceil(h) + 28; if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); canvas.style.height = h + "px"; }
      L = { w, h, dpr, T, B: I[0], R: I.slice(1), wide, narrow };
    }
    function round(b, r) { g.beginPath(); g.roundRect ? g.roundRect(b.x, b.y, b.s, b.s, r) : g.rect(b.x, b.y, b.s, b.s); }
    function note(s, x, y, strong) { g.font = `${strong ? 700 : 400} 15px "Google Sans", "Segoe UI", sans-serif`; g.fillStyle = strong ? "#17804b" : "#626a73"; g.textAlign = "center"; g.textBaseline = "alphabetic"; g.fillText(s, x, y); g.textAlign = "left"; }
    function draw(t) {
      const { T, R } = L, q = T.s / N, S = scene, u = 1024 / N; g.setTransform(L.dpr, 0, 0, L.dpr, 0, 0); g.clearRect(0, 0, L.w, L.h); g.imageSmoothingQuality = "high";
      // references: a photo turns dark except for the blocks that have been taken from it
      R.forEach((b, i) => {
        const im = S.refs[i], f = b.s / 512, dim = .55 * clamp((t - START[i + 1] + .25) / .5, 0, 1) * clamp((DONE + 1.4 - t) / .6, 0, 1); g.save(); round(b, 8); g.clip(); g.drawImage(im, b.x, b.y, b.s, b.s);
        if (dim > 0) { g.fillStyle = `rgba(14,17,21,${dim})`; g.fillRect(b.x, b.y, b.s, b.s); for (const e of S.blocks) if (e.r === i + 1 && t > e.t - .12) { const z = e.size, x = e.cx - z / 2, y = e.cy - z / 2; g.drawImage(im, x, y, z, z, b.x + x * f, b.y + y * f, z * f, z * f); } }
        g.restore(); g.lineWidth = 3; g.strokeStyle = COLOR[i + 1]; round({ x: b.x + 1.5, y: b.y + 1.5, s: b.s - 3 }, 7); g.stroke();
      });
      const B = L.B, y = L.h - 7; g.save(); round(B, 8); g.clip(); g.drawImage(S.blurred, B.x, B.y, B.s, B.s); g.restore();
      if (!L.narrow) {
        note("Blurred target and three references", B.x + T.s / 2, y); const x = T.x - L.wide / 2, m = T.s / 2; g.strokeStyle = "#8b939c"; g.lineWidth = 2.5; g.lineCap = g.lineJoin = "round"; g.beginPath(); g.moveTo(x - 17, m); g.lineTo(x + 17, m); g.moveTo(x + 9, m - 8); g.lineTo(x + 17, m); g.lineTo(x + 9, m + 8); g.stroke();
      }
      note("Verbatim", T.x + T.s / 2, y, true);
      // target
      g.save(); round(T, 10); g.clip(); g.fillStyle = "#f4f5f7"; g.fillRect(T.x, T.y, T.s, T.s); g.globalAlpha = .3; g.drawImage(S.blurred, T.x, T.y, T.s, T.s); g.globalAlpha = 1;
      for (const e of S.blocks) if (!e.down && t >= e.t + FLY) { lg.drawImage(S.out, e.x * 32, e.y * 32, 32, 32, e.x * u, e.y * u, u, u); e.down = true; }
      if (t > START[1]) g.drawImage(landed, T.x, T.y, T.s, T.s);
      if (t < 0 || t > DONE - .5) { g.globalAlpha = t < 0 ? clamp(-t / .35, 0, 1) : clamp((t - DONE + .5) / .5, 0, 1); g.drawImage(S.out, T.x, T.y, T.s, T.s); g.globalAlpha = 1; }
      g.restore();
      // blocks on their way
      for (const e of S.blocks) {
        const p = (t - e.t) / FLY; if (p <= 0 || p >= 1) continue; const m = ease(p), x1 = T.x + (e.x + .5) * q, y1 = T.y + (e.y + .5) * q;
        if (!e.r) { g.globalAlpha = m; g.drawImage(S.out, e.x * 32, e.y * 32, 32, 32, x1 - q / 2, y1 - q / 2, q, q); g.globalAlpha = 1; continue; }
        const b = R[e.r - 1], f = b.s / 512, x0 = b.x + e.cx * f, y0 = b.y + e.cy * f, lift = Math.sin(Math.PI * m), side = (e.noise - .5) * 46 * lift;
        const x = x0 + (x1 - x0) * m + (L.narrow ? side : 0), y = y0 + (y1 - y0) * m + (L.narrow ? 0 : side - 26 * lift), s = (e.size * f + (q - e.size * f) * m) * (1 + .22 * lift), mix = clamp((p - .72) / .28, 0, 1);
        g.drawImage(S.refs[e.r - 1], e.cx - e.size / 2, e.cy - e.size / 2, e.size, e.size, x - s / 2, y - s / 2, s, s);
        if (mix) { g.globalAlpha = mix; g.drawImage(S.out, e.x * 32, e.y * 32, 32, 32, x - s / 2, y - s / 2, s, s); g.globalAlpha = 1; }
        g.lineWidth = 1.5; g.strokeStyle = COLOR[e.r]; g.globalAlpha = 1 - mix; g.strokeRect(x - s / 2, y - s / 2, s, s); g.globalAlpha = 1;
      }
      if (t > NEXT - .45 && !calm) { g.fillStyle = `rgba(255,255,255,${clamp((t - NEXT + .45) / .45, 0, 1)})`; g.fillRect(0, 0, L.w, L.h); } else if (t >= 0 && t < .3 && !calm && !intro) { g.fillStyle = `rgba(255,255,255,${1 - t / .3})`; g.fillRect(0, 0, L.w, L.h); }
    }
    function show(i) {
      const n = NAMES[k = i], s = get(n); mark(i);
      s.ready.then(() => { if (NAMES[k] !== n) return; scene = s; s.blocks.forEach(e => { e.down = false; }); lg.clearRect(0, 0, 1024, 1024); clock = calm ? DONE + .1 : first ? -OPEN : 0; intro = first; first = false; layout(); draw(clock); get(NAMES[(i + 1) % NAMES.length]); });
    }
    function tick(now) {
      const d = Math.min(.05, (now - last) / 1000); last = now;
      if (scene && visible && !calm) { clock += d; if (clock > NEXT) { scene = null; show((k + 1) % NAMES.length); } else draw(clock); }
      requestAnimationFrame(tick);
    }
    new IntersectionObserver(e => { visible = e[0].isIntersecting; }).observe(canvas);
    addEventListener("resize", () => { layout(); if (scene) draw(clock); }); if (document.fonts) document.fonts.ready.then(() => { if (scene) draw(clock); });
    layout(); show(0); requestAnimationFrame(tick);
  })();

  // ---- shared by the three-dimensional blocks: a file with points, a canvas that is turned by dragging
  function points(store, key, src) {
    const box = window[store] = window[store] || {}; points.busy = points.busy || {}; if (box[key]) return Promise.resolve(box[key]);
    return points.busy[src] = points.busy[src] || new Promise((ok, no) => { document.head.append(make("script", { src, onload: () => ok(box[key]), onerror: no })); });
  }
  function drag(canvas, turn) {
    let p = null; canvas.addEventListener("pointerdown", e => { p = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); canvas.classList.add("held"); });
    canvas.addEventListener("pointermove", e => { if (!p) return; const k = 3.2 / canvas.clientWidth; turn(-(e.clientX - p[0]) * k, (e.clientY - p[1]) * k); p = [e.clientX, e.clientY]; });
    for (const x of ["pointerup", "pointercancel"]) canvas.addEventListener(x, () => { p = null; canvas.classList.remove("held"); });
  }
  function onscreen(e, enter, step) {
    let seen = false, last = 0, begun = false; new IntersectionObserver(v => { if (v[0].isIntersecting && !begun) { begun = true; enter(); } }, { rootMargin: "700px" }).observe(e);
    new IntersectionObserver(v => { seen = v[0].isIntersecting; }).observe(e); const run = now => { const d = Math.min(.05, (now - last) / 1000); last = now; if (seen) step(d, now / 1000); requestAnimationFrame(run); }; requestAnimationFrame(run);
  }

  // ---- text: places on a point cloud, and what the OCR model reads there in every picture
  (function () {
    const SCENES = [["globe", "Globe"], ["books", "Books"], ["shelf", "Shelf"]], NAMES = ["Blurred", "NAFNet", "Restormer", "SeedVR2", "VRT", "RVRT", "GARD", "SIR-Diff", "Verbatim"], W = 280, H = 116, NS = "http://www.w3.org/2000/svg";
    const root = $("#text .words"), canvas = make("canvas"), marks = make("div", { className: "marks" }), line = document.createElementNS(NS, "svg"), clean = make("figure", { className: "clean" }), left = make("div", { className: "cloud" }, canvas, line, marks, clean), reads = make("div", { className: "reads" }), strip = make("div", { className: "thumbs" });
    line.append(document.createElementNS(NS, "path")); canvas.setAttribute("aria-label", "Point cloud of the scene with numbered places"); root.append(left, reads); root.after(strip); [["back", "\u2039", "Previous place", -1], ["on", "\u203a", "Next place", 1]].forEach(([k, t, name, d]) => { const b = make("button", { type: "button", className: "turn " + k, textContent: t, title: name }); b.setAttribute("aria-label", name); b.addEventListener("click", () => { still = true; pick((part + d + dots.length) % dots.length); }); left.append(b); });
    const crop = () => make("div", { className: "crop" }), cards = NAMES.map((n, i) => { const c = { crop: crop(), count: make("span"), text: make("p") }; reads.append(make("figure", { className: i === 8 ? "ours" : "" }, c.crop, make("figcaption", {}, make("b", { textContent: n }), c.count), c.text)); return c; }), pure = crop(); clean.append(pure, make("figcaption", { textContent: "Clean photo" }));
    const cloud = new window.VerbatimCloud(canvas), view = { yaw: 0, pitch: .2, far: 3.6, look: [0, 0, 0] }, goal = { yaw: 0, pitch: .2, far: 3.6, look: [0, 0, 0] }; let s = 0, part = 0, scene = null, dots = [], still = calm, next = 0, sway = 0, range = [0, 0];
    const mark = thumbs(strip, SCENES.map(x => x[1]), n => `assets/words/${n.toLowerCase()}.webp`, i => { still = true; open(i); });
    const paint = (e, src, i) => { e.style.backgroundImage = `url(${src})`; e.style.backgroundPosition = `0 ${100 * i / 9}%`; };
    function pick(i, now) {
      part = i; next = 0; const P = scene.parts[i], src = `assets/words/${SCENES[s][0]}${i}.webp`; dots.forEach((d, k) => d.e.setAttribute("aria-pressed", String(k === i)));
      cards.forEach((c, m) => {
        paint(c.crop, src, m); const svg = document.createElementNS(NS, "svg"); svg.setAttribute("viewBox", `0 0 ${W} ${H}`); let right = 0; const said = [];
        for (const w of P.words) {
          const good = !!w.ok[m], r = (w.r[m] || "").trim(); right += good; const q = document.createElementNS(NS, "polygon"); q.setAttribute("points", w.q.join(" ")); q.setAttribute("class", good ? "good" : "bad"); svg.append(q);
          if (r) { said.push(make("span", { className: good ? "good" : "bad", textContent: r }), " "); }
        }
        c.crop.replaceChildren(svg); c.count.textContent = `${right} / ${P.words.length}`; c.count.className = right ? "good" : ""; c.text.title = said.map(e => e.textContent || "").join(" ").replace(/\s+/g, " "); c.text.replaceChildren(...(said.length ? said : [make("span", { className: "none", textContent: "nothing read" })]));
      });
      paint(pure, src, 9); const n = dots[i].n, q = dots[i].q, round = SCENES[s][0] === "globe";
      const yaw = Math.atan2(n[0], n[2]); goal.yaw = yaw; goal.pitch = clamp(Math.asin(n[1]), -.3, .9); goal.far = round ? 2.95 : SCENES[s][0] === "books" ? 1.5 : 2.5; goal.look = round ? [0, 0, 0] : q.map(v => v * (SCENES[s][0] === "books" ? .85 : .5));
      if (now) { Object.assign(view, goal, { look: goal.look.slice() }); }
    }
    function open(i) {
      s = i; mark(i); const key = SCENES[i][0]; root.classList.add("wait");
      points("VERBATIM_WORDS", key, `assets/words/${key}.js`).then(d => {
        if (s !== i) return; root.classList.remove("wait"); scene = d; d.size = d.voxel; let f = [0, 0, 0]; if (key === "globe") f = d.parts[0].n; else d.parts.forEach(p => p.n.forEach((v, j) => { f[j] += v; })); cloud.set(d, d.up, f);
        marks.replaceChildren(); dots = d.parts.map((p, j) => { const e = make("button", { type: "button", textContent: j + 1, title: p.label }); e.setAttribute("aria-label", p.label); e.addEventListener("click", () => { still = true; pick(j); }); marks.append(e); return { e, q: cloud.local(p.p), n: cloud.local(p.n) }; });
        const yaws = dots.map(p => Math.atan2(p.n[0], p.n[2])); range = [Math.min(...yaws) - .5, Math.max(...yaws) + .5]; pick(0, true); d.parts.forEach((p, j) => load(`assets/words/${key}${j}.webp`));
      });
    }
    drag(canvas, (a, b) => { still = true; goal.yaw = clamp(goal.yaw + a, ...range); goal.pitch = clamp(goal.pitch + b, -.5, 1.2); view.yaw = goal.yaw; view.pitch = goal.pitch; });
    onscreen(left, () => open(0), (d, t) => {
      if (!scene) return; const k = 1 - Math.exp(-3.4 * d); for (const x of ["yaw", "pitch", "far"]) view[x] += (goal[x] - view[x]) * k; view.look = view.look.map((v, i) => v + (goal.look[i] - v) * k);
      if (!still) { next += d; if (next > 5) pick((part + 1) % dots.length); } sway = calm || canvas.classList.contains("held") ? sway : sway + d;
      cloud.draw({ yaw: view.yaw + .1 * Math.sin(sway * .9), pitch: view.pitch, far: view.far, look: view.look }); const w = canvas.clientWidth, h = canvas.clientHeight; let on = null;
      dots.forEach((p, i) => { const a = cloud.at(p.q, p.n), show = clamp((a.facing - .12) / .2, 0, 1); p.e.style.transform = `translate(${a.x * w}px, ${a.y * h}px) translate(-50%, -50%)`; p.e.style.opacity = show; p.e.style.pointerEvents = show > .4 ? "auto" : "none"; if (i === part) on = { x: a.x * w, y: a.y * h, show }; });
      line.firstChild.setAttribute("d", `M ${on.x} ${on.y} L ${clean.offsetLeft} ${clean.offsetTop}`); line.style.opacity = on.show;
    });
  })();

  // ---- occlusion: the same target with one clear reference at a time, projected onto the target
  (function () {
    const root = $("#occlusion .choice"), C = D.choice, KEYS = Object.keys(C), COLS = [["sirdiff", "SIR-Diff"], ["gard", "GARD"], ["verbatim", "Verbatim"], ["truth", "GT"]], hue = ["#ffca0e", "#f47828"], N = 32; let n = 0, on = 0, still = calm, wait = 0, shot = null, t = 9;
    const pct = v => 100 * v + "%", frame = (i, x, y, w, h, name) => { const b = make("i", { className: "box" }); Object.assign(b.style, { left: pct(x), top: pct(y), width: pct(w), height: pct(h), borderColor: hue[i] }); if (name) b.append(make("em", { textContent: name })); return b; };
    const target = make("div", { className: "pic" }), refs = [0, 1].map(i => { const b = make("button", { type: "button", className: "pic" }); b.addEventListener("click", () => { still = true; pick(i); }); return b; }), rows = [0, 1].map(i => ({ name: make("b"), state: make("span"), cells: COLS.map(([id]) => make("div", { className: "cell " + id, style: `border-color:${hue[i]}` })) }));
    const canvas = make("canvas", { width: 512, height: 512 }), g = canvas.getContext("2d"), over = make("div", { className: "over" }), moved = make("div", { className: "pic" }, canvas, over), arrow = () => make("span", { className: "arrow", textContent: "\u2192" });
    const grid = make("div", { className: "results" }, make("span"), ...COLS.map(([id, t]) => make("h4", { textContent: t, className: id }))); rows.forEach(r => grid.append(make("div", { className: "row" }, r.name, r.state), ...r.cells));
    root.append(make("div", { className: "from" }, make("h4", { textContent: "Same blurred target" }), target), make("div", { className: "with" }, make("h4", { textContent: "Clear reference" }), ...refs), arrow(), make("div", { className: "onto" }, make("h4", { textContent: "Projected onto the target" }), moved), arrow(), grid);
    const strip = make("div", { className: "thumbs" }); root.after(strip); const mark = thumbs(strip, KEYS, k => `assets/choice/${k}/thumb.webp`, i => { still = true; open(i); });
    function open(i) {
      n = i; mark(i); const k = KEYS[i], c = C[k], at = f => `assets/choice/${k}/${f}.webp`; target.replaceChildren(make("img", { src: at("target"), alt: "Blurred target" }), ...c.regions.map((r, j) => frame(j, r.x / 512, r.y / 512, 96 / 512, 96 / 512, c.names[j]))); over.replaceChildren(...c.regions.map((r, j) => frame(j, r.x / 512, r.y / 512, 96 / 512, 96 / 512)));
      refs.forEach((b, j) => { const [x, y, w] = c.regions[j].box, p = c.photos[j]; b.replaceChildren(make("img", { src: at("photo" + j), alt: "" }), frame(j, x / 512, (y - p.top) / 256, w / 512, w / 256), make("em", { textContent: p.text, className: p.side })); });
      rows.forEach((r, j) => { r.name.textContent = c.names[j]; r.cells.forEach((e, m) => { const id = COLS[m][0], half = v => make("img", { src: at(v), alt: "", className: j ? "low" : "" }); e.replaceChildren(...(id === "truth" ? [half("truth")] : [half(id + 0), half(id + 1)])); }); }); c.moved = c.moved || [0, 1].map(j => load(at("proj" + j))); pick(0);
    }
    function pick(i) {
      on = i; wait = 0; refs.forEach((b, j) => b.setAttribute("aria-pressed", String(j === i))); const c = C[KEYS[n]], im = c.moved[i]; shot = null; im.decode().catch(() => 0).then(() => { if (c.moved[on] === im) { shot = { im, from: c.photos[i].from }; t = calm ? 9 : 0; paint(); } });
      rows.forEach((r, j) => { const seen = j === i; r.state.textContent = seen ? "visible" : "hidden"; r.state.className = seen ? "good" : ""; r.cells.forEach((e, m) => { if (m < 3) { e.children[1].style.opacity = i; e.classList.toggle("tick", m === 2 && seen); } }); });
    }
    // every block of the projected picture starts at its place in the reference photo and moves to its place in the target
    function paint() {
      const q = 512 / N, m = ease(clamp((t - .35) / 1.1, 0, 1)); over.style.opacity = clamp((t - 1.3) / .3, 0, 1); if (m >= 1) { g.drawImage(shot.im, 0, 0, 512, 512); return; }
      g.fillStyle = "#eceff1"; g.fillRect(0, 0, 512, 512); for (let b = 0; b < N * N; b++) { const u = shot.from[2 * b], v = shot.from[2 * b + 1]; if (u < 0) continue; const x = b % N * q, y = Math.floor(b / N) * q; g.drawImage(shot.im, x, y, q, q, u - q / 2 + (x + q / 2 - u) * m, v - q / 2 + (y + q / 2 - v) * m, q + 1, q + 1); }
    }
    onscreen(root, () => open(0), d => { if (shot && t < 2) { t += d; paint(); } if (still) return; wait += d; if (wait > 4.2) { if (on) { open((n + 1) % KEYS.length); } else pick(1); } });
  })();

  // ---- three dimensions: the surface seen from a clean reference (purple), then the surface of the restored target (green), all methods at once
  (function () {
    const root = $("#rooms .rooms"), SCENES = [["window", "Window"], ["floor", "Floor"], ["vase", "Vase"], ["sign", "Sign"]], ALL = [[null, "Ground truth"], ["sirdiff", "SIR-Diff"], ["gard", "GARD"], ["verbatim", "Verbatim"]], NS = "http://www.w3.org/2000/svg";
    const canvas = make("canvas"), rooms = new window.VerbatimRooms(canvas), svg = document.createElementNS(NS, "svg"), frame = document.createElementNS(NS, "polygon"); svg.append(frame); canvas.setAttribute("aria-label", "Point clouds of a clean reference and of the restored target for three methods"); root.append(canvas);
    const cards = ALL.map(([id, t]) => { const img = make("img", { alt: "" }), view = make("div", { className: "view" }); root.append(make("figure", { className: id === "verbatim" ? "ours" : "" }, make("div", { className: "shot" }, make("b", { textContent: t }), img), view)); return { id, img, view }; }); cards[0].view.append(svg);
    const strip = make("div", { className: "thumbs" }); root.after(strip); const mark = thumbs(strip, SCENES.map(x => x[1]), n => `assets/rooms3/${n.toLowerCase()}.webp`, i => { held = true; open(i); }), HOLD = 9;
    let s = 0, scene = null, t0 = 0, turn = [0, 0], free = false, held = calm, sway = 0;
    const get = k => points("VERBATIM_ROOMS", k, `assets/rooms3/${k}.js`);
    function open(i) {
      s = i; mark(i); const k = SCENES[i][0]; root.classList.add("wait"); cards.forEach(c => { c.next = load(`assets/rooms3/${k}${c.id ? "-" + c.id : ""}.webp`); });
      get(k).then(d => { if (s !== i) return; scene = rooms.prepare(d); canvas.style.visibility = "visible"; cards.forEach(c => { c.img.src = c.next.src; }); t0 = 0; turn = [0, 0]; free = false; sway = 0; root.classList.remove("wait"); get(SCENES[(i + 1) % SCENES.length][0]); });
    }
    drag(canvas, (a, b) => { held = free = true; turn = [clamp(turn[0] - .7 * a, -1.1, 1.1), clamp(turn[1] + .7 * b, -.8, .8)]; });
    onscreen(root, () => open(0), d => {
      if (!scene) return; t0 += d; if (!free && !calm) sway += d; const k = Math.min(1, sway / 3), view = { yaw: scene.angle[0] + turn[0] + .15 * k * Math.sin(.55 * sway), pitch: scene.angle[1] + turn[1] + .05 * k * Math.sin(.38 * sway), near: 1 }, o = canvas.getBoundingClientRect(), clock = calm ? 9 : (t0 - .9) * 1.05;
      const panels = cards.map(c => { const r = c.view.getBoundingClientRect(); return { x: r.left - o.left, y: r.top - o.top, w: r.width, h: r.height, method: c.id, clock }; }); rooms.draw(scene, view, panels);
      const p = panels[0]; svg.setAttribute("viewBox", `0 0 ${p.w} ${p.h}`); frame.setAttribute("points", scene.corners.map(c => rooms.at(c, view, p).map(v => v.toFixed(1)).join(",")).join(" ")); if (t0 > HOLD && !held && !root.classList.contains("wait")) open((s + 1) % SCENES.length);
    });
  })();
})();
