/* Pareto frontier explorer for the Benchmark Results section.
   Mounts into <div id="fr-app" data-src="..."> and works with Material's instant navigation.
   Data comes from one JSON file (docs/assets/frontiers/data.json); to read from an API later,
   change only the fetch() call in mount(). Each config row is
   [id, model index per role, quality, cost per 1k queries, latency in seconds (HotpotQA and MathQA only)]. */
(function () {
  'use strict';
  var TEMPLATE = "<nav class=\"rail\" id=\"rail\" aria-label=\"Benchmarks\"></nav>\n<section class=\"stage\">\n<article class=\"panel chart-card\">\n<div class=\"chart-head\">\n<h2 id=\"bname\">Loading\u2026</h2>\n<p class=\"sub\" id=\"bmeta\"></p>\n</div>\n<div class=\"viewbar\" id=\"viewbar\" role=\"group\" aria-label=\"Objectives shown\" hidden>\n<button type=\"button\" data-mode=\"2d\" aria-pressed=\"true\">Quality and cost</button>\n<button type=\"button\" data-mode=\"3d\" aria-pressed=\"false\">Quality, cost and latency</button>\n</div>\n<div class=\"sortrow\"><span class=\"sortlabel\" id=\"sortlabel\">Number frontier by</span>\n<div class=\"viewbar\" id=\"sortbar\" role=\"group\" aria-labelledby=\"sortlabel\">\n<button type=\"button\" data-sort=\"cost\" aria-pressed=\"true\">Lowest cost</button>\n<button type=\"button\" data-sort=\"quality\" aria-pressed=\"false\">Best quality</button>\n<button type=\"button\" data-sort=\"latency\" aria-pressed=\"false\" hidden>Lowest latency</button>\n</div>\n</div>\n<div class=\"legend\" aria-hidden=\"true\">\n<span><svg width=\"26\" height=\"12\" viewBox=\"0 0 26 12\"><line x1=\"2\" y1=\"6\" x2=\"24\" y2=\"6\" stroke=\"var(--accent)\" stroke-width=\"2\"/><circle cx=\"13\" cy=\"6\" r=\"4.5\" fill=\"var(--accent)\" stroke=\"var(--surface)\" stroke-width=\"2\"/></svg>On the frontier</span>\n<span><svg width=\"12\" height=\"12\" viewBox=\"0 0 12 12\"><circle cx=\"6\" cy=\"6\" r=\"3.5\" fill=\"var(--dim)\"/></svg>Other assignments</span>\n</div>\n<div class=\"plot\" id=\"plot\"></div>\n<p class=\"hint\" id=\"nolat\" hidden>Latency was not collected for this benchmark, so only the quality and cost view is available.</p>\n<p class=\"hint\">Hover or tap a point for details. Numbers follow the sort order above. With a chart focused, the arrow keys step through the numbers.</p>\n</article>\n<aside class=\"side\">\n<section class=\"panel\" id=\"sel\" aria-live=\"polite\"></section>\n<section class=\"panel\" id=\"fl\"></section>\n</aside>\n</section>";

  function mount(root) {
    root.innerHTML = TEMPLATE;
  var NS = 'http://www.w3.org/2000/svg';
  var $ = function (s) { return root.querySelector(s); };
  function h(tag, cls, text) { var n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; }
  function sv(tag, attrs) { var n = document.createElementNS(NS, tag); for (var k in attrs) n.setAttribute(k, attrs[k]); return n; }

  var status = h('p', 'hint');
  status.setAttribute('role', 'status');
  status.hidden = true;
  root.prepend(status);
  function showStatus(message) {
    status.textContent = message || '';
    status.hidden = !message;
  }

  /* Each config row is [id, model index per role, quality, cost per 1k queries, latency (seconds, HotpotQA and MathQA only)]. */
  var KEYS = { quality: { i: 2, log: false }, cost: { i: 3, log: true }, latency: { i: 4, log: true } };
  var SPECS = {
    '2d': [{ x: 'cost', y: 'quality', size: 'big' }],
    '3d': [{ x: 'cost', y: 'quality', size: 'big' }, { x: 'latency', y: 'quality', size: 'small' }, { x: 'cost', y: 'latency', size: 'small' }]
  };

  var dead = false, ro = null, onHash = null, D = null, bi = 0, mode = '2d', order = 'cost', sel = 0, panels = [], lastW = 0;

  function B() { return D.benchmarks[bi]; }
  function val(c, k) { return c[KEYS[k].i]; }
  function slug(id) { return id.replace(/_/g, '-'); }
  function roleName(r) { return r.replace(/_/g, ' '); }
  function fmtCost(c) { return c >= 100 ? '$' + Math.round(c).toLocaleString('en-US') : c >= 1 ? '$' + c.toFixed(2) : '$' + c.toFixed(3); }
  function fmtLat(s) { return (s >= 100 ? Math.round(s) : s.toFixed(1)) + ' s'; }
  function fmtQ(q) { return q.toFixed(3); }
  function modelOf(b, c, r) { var m = c[1][r]; return m < 0 ? '—' : b.models[m]; }
  function fmtAxis(k, v) {
    if (k === 'quality') return v.toFixed(2);
    var t = Number(v.toPrecision(2)).toLocaleString('en-US');
    return k === 'cost' ? '$' + t : t + ' s';
  }

  /* ---------- frontier, numbering ---------- */
  function dominates(a, b, keys) {
    var strict = false;
    for (var i = 0; i < keys.length; i++) {
      var k = keys[i], av = val(a, k), bv = val(b, k), hi = k === 'quality';
      if (hi ? av < bv : av > bv) return false;
      if (hi ? av > bv : av < bv) strict = true;
    }
    return strict;
  }
  function front3(b) {
    var keys = ['quality', 'cost', 'latency'], out = [];
    for (var i = 0; i < b.configs.length; i++) {
      var ok = true;
      for (var j = 0; j < b.configs.length && ok; j++) if (j !== i && dominates(b.configs[j], b.configs[i], keys)) ok = false;
      if (ok) out.push(i);
    }
    return out;
  }
  var SORTS = { cost: ['cost', 'quality', 'latency'], quality: ['quality', 'cost', 'latency'], latency: ['latency', 'cost', 'quality'] };
  var SORT_TEXT = { cost: 'lowest cost first', quality: 'best quality first', latency: 'lowest latency first' };
  function byOrder(b) {
    var ks = SORTS[order];
    return function (i, j) {
      var ci = b.configs[i], cj = b.configs[j];
      for (var n = 0; n < ks.length; n++) {
        var k = ks[n]; if (k === 'latency' && !b.latency) continue;
        var d = k === 'quality' ? val(cj, k) - val(ci, k) : val(ci, k) - val(cj, k);
        if (d) return d;
      }
      return 0;
    };
  }
  function ORD() {
    var b = B(), key = '_o' + mode + order;
    if (!b[key]) b[key] = (mode === '3d' ? front3(b) : b.frontier.slice()).sort(byOrder(b));
    return b[key];
  }
  function RANK() {
    var b = B(), key = '_r' + mode + order;
    if (!b[key]) { var m = new Map(); ORD().forEach(function (i, k) { m.set(i, k + 1); }); b[key] = m; }
    return b[key];
  }
  function frontierKeys() { return mode === '3d' ? ['quality', 'cost', 'latency'] : ['quality', 'cost']; }

  /* ---------- scales and ticks ---------- */
  function domain(b, k) {
    var lo = Infinity, hi = -Infinity;
    for (var i = 0; i < b.configs.length; i++) { var v = val(b.configs[i], k); if (v < lo) lo = v; if (v > hi) hi = v; }
    if (KEYS[k].log) return [Math.log10(Math.max(lo, 1e-6) / 1.15), Math.log10(Math.max(hi, 1e-6) * 1.15)];
    var pad = Math.max(0.02, (hi - lo) * 0.06);
    return [lo < 0 ? lo - pad : Math.max(0, lo - pad), hi > 1 ? hi + pad : Math.min(1, hi + pad)];
  }
  function makeMap(b, xk, yk, w, hgt, m) {
    var dx = domain(b, xk), dy = domain(b, yk), iw = w - m.l - m.r, ih = hgt - m.t - m.b;
    function t(k, d, v) { var x = KEYS[k].log ? Math.log10(Math.max(v, 1e-6)) : v; return (x - d[0]) / (d[1] - d[0]); }
    return {
      dx: dx, dy: dy, iw: iw, ih: ih, m: m,
      X: function (c) { return m.l + t(xk, dx, val(c, xk)) * iw; },
      Y: function (c) { return m.t + (1 - t(yk, dy, val(c, yk))) * ih; },
      xv: function (v) { return m.l + t(xk, dx, v) * iw; },
      yv: function (v) { return m.t + (1 - t(yk, dy, v)) * ih; }
    };
  }
  function logTicks(d, len, minGap) {
    var tiers = [[1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 5], [1]], fallback = null;
    for (var t = 0; t < tiers.length; t++) {
      var out = [];
      for (var k = Math.floor(d[0]); k <= Math.ceil(d[1]); k++) {
        tiers[t].forEach(function (mul) { var v = mul * Math.pow(10, k), lv = Math.log10(v); if (lv >= d[0] && lv <= d[1]) out.push(v); });
      }
      var gap = Infinity;
      for (var i = 1; i < out.length; i++) gap = Math.min(gap, (Math.log10(out[i]) - Math.log10(out[i - 1])) / (d[1] - d[0]) * len);
      if (out.length >= 2 && gap >= minGap) return out;
      if (t === 1) fallback = out;
    }
    return fallback || [];
  }
  function linTicks(d, len, minGap) {
    var span = d[1] - d[0], maxN = Math.max(2, Math.floor(len / minGap)), steps = [0.01, 0.02, 0.05, 0.1, 0.2], step = Math.max(0.2, Math.pow(10, Math.ceil(Math.log10(span / maxN))));
    for (var i = 0; i < steps.length; i++) { if (span / steps[i] <= maxN) { step = steps[i]; break; } }
    var out = [], v = Math.ceil(d[0] / step - 1e-9) * step;
    for (; v <= d[1] + 1e-9; v += step) out.push(Math.round(v * 100) / 100);
    return out;
  }
  function ticksFor(k, d, len, minGap) { return KEYS[k].log ? logTicks(d, len, minGap) : linTicks(d, len, minGap); }
  function axisTitle(b, k, w) {
    if (k === 'quality') return b.metric;
    if (k === 'cost') return w < 460 ? 'Cost, USD / 1k queries (log)' : 'Deployment cost, USD per 1,000 queries (log scale)';
    if (b.latency_metric === 'agent_runtime_with_cache_adjustment_seconds') return 'Agent runtime, s per query (log)';
    return w < 460 ? 'Latency, s per query (log)' : 'Server latency, seconds per query (log scale)';
  }

  /* ---------- rail with thumbnails ---------- */
  function thumb(b) {
    var W = 160, H = 84, mp = makeMap(b, 'cost', 'quality', W, H, { l: 6, r: 6, t: 6, b: 6 });
    var n = b.configs.length, fs = new Set(b.frontier), svg = sv('svg', { viewBox: '0 0 ' + W + ' ' + H, 'aria-hidden': 'true' }), d = '';
    b.configs.forEach(function (c, i) { if (!fs.has(i)) d += 'M' + mp.X(c).toFixed(1) + ' ' + mp.Y(c).toFixed(1) + 'h0'; });
    svg.appendChild(sv('path', { d: d, class: 'th-dots', 'stroke-width': n > 600 ? 2 : n > 150 ? 2.6 : 3.6, opacity: 0.8 }));
    svg.appendChild(sv('polyline', { class: 'th-line', points: b.frontier.map(function (i) { return mp.X(b.configs[i]).toFixed(1) + ',' + mp.Y(b.configs[i]).toFixed(1); }).join(' ') }));
    b.frontier.forEach(function (i) { svg.appendChild(sv('circle', { class: 'th-pt', cx: mp.X(b.configs[i]).toFixed(1), cy: mp.Y(b.configs[i]).toFixed(1), r: 2.4 })); });
    return svg;
  }
  function drawRail() {
    var rail = $('#rail'); rail.replaceChildren();
    var groups = [];
    D.benchmarks.forEach(function (b) { if (groups.indexOf(b.group) < 0) groups.push(b.group); });
    groups.forEach(function (g) {
      var sec = h('div'); sec.appendChild(h('p', 'group-label', g));
      var cards = h('div', 'cards');
      D.benchmarks.forEach(function (b, i) {
        if (b.group !== g) return;
        var btn = h('button', 'card'); btn.type = 'button'; btn.dataset.i = i; btn.setAttribute('aria-pressed', 'false');
        btn.appendChild(thumb(b));
        btn.appendChild(h('span', 'name', b.name));
        btn.appendChild(h('span', 'meta', b.configs.length.toLocaleString('en-US') + ' assignments'));
        btn.addEventListener('click', function () { chooseBenchmark(i, '2d'); });
        cards.appendChild(btn);
      });
      sec.appendChild(cards); rail.appendChild(sec);
    });
  }
  function markRail() {
    root.querySelectorAll('.card').forEach(function (c) { c.setAttribute('aria-pressed', String(Number(c.dataset.i) === bi)); });
  }

  /* ---------- chart panels ---------- */
  function renderPanels() {
    var b = B(), host = $('#plot'), specs = SPECS[mode];
    host.replaceChildren(); panels = [];
    var grid = h('div', 'panels ' + (mode === '3d' ? 'p3' : 'p2'));
    host.appendChild(grid);
    var wrappers = specs.map(function (sp, k) { var w = h('div', 'pw' + (mode === '3d' && k === 0 ? ' wide' : '')); grid.appendChild(w); return w; });
    wrappers.forEach(function (wr, k) { drawPanel(wr, specs[k], k); });
    lastW = Math.floor(host.clientWidth);
  }

  function drawPanel(wr, spec, k) {
    var b = B(), fset = new Set(ORD()), n = b.configs.length, big = spec.size === 'big';
    var w = Math.max(240, Math.floor(wr.clientWidth)), hgt;
    if (mode === '2d') hgt = Math.round(Math.min(500, Math.max(320, w * 0.58)));
    else if (big) hgt = Math.round(Math.min(380, Math.max(300, w * 0.44)));
    else hgt = Math.round(Math.min(300, Math.max(250, w * 0.68)));
    var m = { l: big ? 58 : 52, r: 16, t: 12, b: big ? 50 : 46 };
    var mp = makeMap(b, spec.x, spec.y, w, hgt, m);
    var svg = sv('svg', {
      width: w, height: hgt, viewBox: '0 0 ' + w + ' ' + hgt, class: 'chart', role: 'group', tabindex: k === 0 ? '0' : '-1',
      'aria-label': b.name + ': ' + spec.y + ' against ' + spec.x + ' for ' + n + ' model assignments, ' + fset.size + ' on the frontier. Use the arrow keys to step through the numbered frontier.'
    });
    var t, v;
    ticksFor(spec.y, mp.dy, mp.ih, 30).forEach(function (val_) {
      var y = mp.yv(val_);
      svg.appendChild(sv('line', { x1: m.l, x2: w - m.r, y1: y, y2: y, class: 'grid' }));
      t = sv('text', { x: m.l - 8, y: y + 4, 'text-anchor': 'end', class: 'tick' }); t.textContent = fmtAxis(spec.y, val_); svg.appendChild(t);
    });
    ticksFor(spec.x, mp.dx, mp.iw, 46).forEach(function (val_) {
      var x = mp.xv(val_);
      svg.appendChild(sv('line', { x1: x, x2: x, y1: m.t, y2: hgt - m.b, class: 'grid' }));
      t = sv('text', { x: x, y: hgt - m.b + 17, 'text-anchor': 'middle', class: 'tick' }); t.textContent = fmtAxis(spec.x, val_); svg.appendChild(t);
    });
    svg.appendChild(sv('line', { x1: m.l, x2: m.l, y1: m.t, y2: hgt - m.b, class: 'axis' }));
    svg.appendChild(sv('line', { x1: m.l, x2: w - m.r, y1: hgt - m.b, y2: hgt - m.b, class: 'axis' }));
    t = sv('text', { x: m.l + mp.iw / 2, y: hgt - 8, 'text-anchor': 'middle', class: 'atitle' }); t.textContent = axisTitle(b, spec.x, w); svg.appendChild(t);
    t = sv('text', { x: 14, y: m.t + mp.ih / 2, 'text-anchor': 'middle', class: 'atitle', transform: 'rotate(-90 14 ' + (m.t + mp.ih / 2) + ')' });
    t.textContent = axisTitle(b, spec.y, mp.ih + 200); svg.appendChild(t);

    var P = b.configs.map(function (c) { return { x: mp.X(c), y: mp.Y(c) }; }), d = '', i;
    for (i = 0; i < n; i++) if (!fset.has(i)) d += 'M' + P[i].x.toFixed(1) + ' ' + P[i].y.toFixed(1) + 'h0';
    svg.appendChild(sv('path', { d: d, class: 'dots', 'stroke-width': n > 600 ? 4 : n > 150 ? 5.5 : 8 }));
    if (mode === '2d') svg.appendChild(sv('polyline', { class: 'fline', points: b.frontier.map(function (j) { return P[j].x.toFixed(1) + ',' + P[j].y.toFixed(1); }).join(' ') }));
    ORD().forEach(function (j) { svg.appendChild(sv('circle', { class: 'fp', cx: P[j].x, cy: P[j].y, r: 5.5 })); });
    var selG = sv('g', {}), hovG = sv('g', {});
    svg.appendChild(hovG); svg.appendChild(selG);
    var tip = h('div', 'tip'); tip.hidden = true;
    wr.replaceChildren(svg, tip);
    var p = { svg: svg, P: P, fset: fset, selG: selG, hovG: hovG, tip: tip, w: w, h: hgt };
    panels.push(p);

    function nearest(ev) {
      var r = svg.getBoundingClientRect(), px = ev.clientX - r.left, py = ev.clientY - r.top, best = -1, bd = 28 * 28;
      for (var j = 0; j < P.length; j++) {
        var dx = P[j].x - px, dy = P[j].y - py, dd = dx * dx + dy * dy;
        if (dd < bd || (dd === bd && best >= 0 && fset.has(j) && !fset.has(best))) { bd = dd; best = j; }
      }
      return best;
    }
    svg.addEventListener('pointermove', function (ev) { setHover(nearest(ev), p); });
    svg.addEventListener('pointerleave', function () { setHover(-1, p); });
    svg.addEventListener('click', function (ev) { var j = nearest(ev); if (j >= 0) selectConfig(j); });
    svg.addEventListener('keydown', onKey);
    updateSelMarker(p);
  }

  function updateSelMarker(p) {
    var q = p.P[sel], r = RANK().get(sel);
    p.selG.replaceChildren();
    if (!p.fset.has(sel)) p.selG.appendChild(sv('circle', { class: 'sel-dot', cx: q.x, cy: q.y, r: 5.5 }));
    p.selG.appendChild(sv('circle', { class: 'sel-ring', cx: q.x, cy: q.y, r: 9.5 }));
    if (r) {
      var left = q.x > p.w - 46, t = sv('text', { x: left ? q.x - 13 : q.x + 13, y: Math.max(14, q.y - 10), 'text-anchor': left ? 'end' : 'start', class: 'sel-label' });
      t.textContent = '#' + r; p.selG.appendChild(t);
    }
  }
  function updateSelMarkers() { panels.forEach(updateSelMarker); }

  function setHover(i, src) {
    var b = B();
    panels.forEach(function (p) {
      p.hovG.replaceChildren();
      if (i >= 0) p.hovG.appendChild(sv('circle', { class: 'hov-ring', cx: p.P[i].x, cy: p.P[i].y, r: 8 }));
      if (i < 0 || p !== src) p.tip.hidden = true;
    });
    if (i < 0 || !src) return;
    var c = b.configs[i], p = src, r = RANK().get(i), tip = p.tip;
    tip.replaceChildren();
    tip.appendChild(h('div', 'v', (r ? '#' + r + ' · ' : '') + 'quality ' + fmtQ(c[2]) + ' · ' + fmtCost(c[3]) + ' / 1k' + (b.latency ? ' · ' + fmtLat(c[4]) : '')));
    b.roles.forEach(function (role, k) {
      var row = h('div', 'r'); row.appendChild(document.createTextNode(roleName(role) + ': '));
      row.appendChild(h('b', null, modelOf(b, c, k))); tip.appendChild(row);
    });
    tip.hidden = false;
    var tw = tip.offsetWidth, th = tip.offsetHeight, q = p.P[i];
    var x = q.x + 14; if (x + tw > p.w - 4) x = q.x - tw - 14; if (x < 4) x = 4;
    var y = Math.min(Math.max(q.y - th / 2, 4), p.h - th - 4);
    tip.style.left = x + 'px'; tip.style.top = y + 'px';
  }

  function onKey(ev) {
    var keys = ['ArrowRight', 'ArrowDown', 'ArrowLeft', 'ArrowUp', 'Home', 'End'];
    if (keys.indexOf(ev.key) < 0) return;
    ev.preventDefault();
    var ord = ORD(), pos = ord.indexOf(sel), np = pos < 0 ? 0 : pos;
    if (pos >= 0) {
      if (ev.key === 'ArrowRight' || ev.key === 'ArrowDown') np = Math.min(ord.length - 1, pos + 1);
      else if (ev.key === 'ArrowLeft' || ev.key === 'ArrowUp') np = Math.max(0, pos - 1);
    }
    if (ev.key === 'Home') np = 0;
    if (ev.key === 'End') np = ord.length - 1;
    selectConfig(ord[np]);
  }

  /* ---------- selection panel ---------- */
  function dominator(b, i) {
    var keys = frontierKeys(), ord = ORD();
    for (var k = 0; k < ord.length; k++) if (ord[k] !== i && dominates(b.configs[ord[k]], b.configs[i], keys)) return ord[k];
    return -1;
  }
  function icon(kind) {
    var svg = sv('svg', { width: 14, height: 14, viewBox: '0 0 14 14', 'aria-hidden': 'true' });
    svg.appendChild(sv('path', kind === 'on'
      ? { d: 'M3 7.5l2.6 2.6L11 4.6', fill: 'none', stroke: 'currentColor', 'stroke-width': 2, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }
      : { d: 'M3.5 7h7', fill: 'none', stroke: 'currentColor', 'stroke-width': 2, 'stroke-linecap': 'round' }));
    return svg;
  }
  function drawSel() {
    var b = B(), c = b.configs[sel], box = $('#sel'), r = RANK().get(sel), ord = ORD();
    box.replaceChildren();
    box.appendChild(h('p', 'kicker', 'Selected assignment'));
    var chip = h('span', 'chip ' + (r ? 'on' : 'off'));
    chip.appendChild(icon(r ? 'on' : 'off'));
    chip.appendChild(document.createTextNode(r ? 'On the frontier · #' + r + ' of ' + ord.length : 'Not on the frontier'));
    box.appendChild(chip);
    var dl = h('dl', 'roles');
    b.roles.forEach(function (role, k) {
      var row = h('div', 'role'); row.appendChild(h('dt', null, roleName(role))); row.appendChild(h('dd', null, modelOf(b, c, k))); dl.appendChild(row);
    });
    box.appendChild(dl);
    var stats = h('div', 'stats'); stats.style.setProperty('--cols', b.latency ? 3 : 2);
    var items = [['Quality', fmtQ(c[2])], ['Cost / 1k queries', fmtCost(c[3])]];
    if (b.latency) items.push(['Latency / query', fmtLat(c[4])]);
    items.forEach(function (pr) {
      var s = h('div', 'stat'); s.appendChild(h('div', 'l', pr[0])); s.appendChild(h('div', 'n', pr[1])); stats.appendChild(s);
    });
    box.appendChild(stats);
    if (!r) {
      var dom = dominator(b, sel);
      if (dom >= 0) {
        box.appendChild(h('p', 'note', mode === '3d'
          ? 'Another assignment is at least as good on quality, cost and latency.'
          : 'Another assignment costs no more and scores at least as high.'));
        var btn = h('button', 'linkbtn', 'Show that assignment'); btn.type = 'button';
        btn.addEventListener('click', function () { selectConfig(dom); });
        box.appendChild(btn);
      }
    }
    if (b.group.indexOf('SCOPE') >= 0) box.appendChild(h('p', 'cfg', 'SCOPE config ID ' + c[0]));
  }
  function drawFrontierList() {
    var b = B(), box = $('#fl'), ord = ORD(); box.replaceChildren();
    var head = h('div', 'fl-head'); head.appendChild(h('p', 'kicker', 'Frontier, ' + SORT_TEXT[order]));
    var cnt = h('p', 'kicker', ord.length + ' points'); cnt.style.whiteSpace = 'nowrap'; head.appendChild(cnt); box.appendChild(head);
    if (mode === '3d') box.appendChild(h('p', 'fl-sub', 'Not beaten on quality, cost and latency together.'));
    var list = h('div', 'fl-list'); list.setAttribute('role', 'list');
    var hd = h('div', 'fi-h'); hd.setAttribute('aria-hidden', 'true');
    ['#', 'Quality', 'Cost / 1k', mode === '3d' ? 'Latency' : ''].forEach(function (t) { hd.appendChild(h('span', null, t)); });
    list.appendChild(hd);
    ord.forEach(function (i, k) {
      var c = b.configs[i], btn = h('button', 'fi'); btn.type = 'button'; btn.setAttribute('role', 'listitem'); btn.dataset.i = i;
      btn.appendChild(h('span', 'n', '#' + (k + 1))); btn.appendChild(h('span', 'q', fmtQ(c[2]))); btn.appendChild(h('span', 'c', fmtCost(c[3])));
      btn.appendChild(h('span', 'l', mode === '3d' ? fmtLat(c[4]) : ''));
      btn.appendChild(h('span', 'm', b.roles.map(function (role, r) { return modelOf(b, c, r); }).join(' · ')));
      btn.addEventListener('click', function () { selectConfig(i); });
      list.appendChild(btn);
    });
    box.appendChild(list);
    markList();
  }
  function markList() {
    root.querySelectorAll('.fi').forEach(function (el) {
      var on = Number(el.dataset.i) === sel;
      if (on) el.setAttribute('aria-current', 'true'); else el.removeAttribute('aria-current');
      if (on) {
        var l = el.parentElement, top = el.offsetTop, bot = top + el.offsetHeight;
        if (top < l.scrollTop + 40) l.scrollTop = Math.max(0, top - 40);
        else if (bot > l.scrollTop + l.clientHeight) l.scrollTop = bot - l.clientHeight;
      }
    });
  }

  /* ---------- state changes ---------- */
  function selectConfig(i) { sel = i; setHover(-1, null); updateSelMarkers(); drawSel(); markList(); }
  function hashFor() { return slug(B().id) + (mode === '3d' ? '-3d' : ''); }
  function syncHash() { try { history.replaceState(null, '', '#' + hashFor()); } catch (e) { /* ignore */ } }
  function updateViewbar() {
    var b = B();
    $('#viewbar').hidden = !b.latency; $('#nolat').hidden = !!b.latency;
    root.querySelectorAll('#viewbar button').forEach(function (btn) { btn.setAttribute('aria-pressed', String(btn.dataset.mode === mode)); });
    root.querySelector('#sortbar [data-sort="latency"]').hidden = mode !== '3d';
    root.querySelectorAll('#sortbar button').forEach(function (btn) { btn.setAttribute('aria-pressed', String(btn.dataset.sort === order)); });
  }
  function chooseBenchmark(i, m, fromHash) {
    $('.stage').hidden = false;
    showStatus(D.submitted_runs_unavailable ? 'Submitted runs could not be loaded. Reload to retry.' : '');
    bi = i; var b = B();
    mode = (m === '3d' && b.latency) ? '3d' : '2d';
    if (order === 'latency' && !(mode === '3d')) order = 'cost';
    sel = ORD().reduce(function (a, k) { return b.configs[k][2] > b.configs[a][2] ? k : a; }, ORD()[0]);
    $('#bname').textContent = b.name;
    $('#bmeta').textContent = b.configs.length.toLocaleString('en-US') + ' assignments · ' + b.questions.toLocaleString('en-US') + ' questions · ' + b.models.length + ' models';
    if (b.submission_id) {
      var latency = b.latency_metric === 'cumulative_llm_server_seconds' ? 'cumulative LLM server latency' : 'cache-adjusted agent runtime';
      $('#bmeta').textContent += ' · ' + b.evaluated_cells.toLocaleString('en-US') + '/' +
        b.total_cells.toLocaleString('en-US') + ' cells · ' + latency + ' · Run ' + b.submission_id;
    }
    markRail(); updateViewbar(); renderPanels(); drawSel(); drawFrontierList();
    if (!fromHash) syncHash();
  }
  function setMode(m) {
    if (m === mode || (m === '3d' && !B().latency)) return;
    mode = m; if (mode !== '3d' && order === 'latency') order = 'cost';
    updateViewbar(); renderPanels(); drawSel(); drawFrontierList(); syncHash();
  }
  function setOrder(o) {
    if (o === order) return;
    order = o; updateViewbar(); renderPanels(); drawSel(); drawFrontierList();
  }
  function parseHash() {
    var hs = (location.hash || '').slice(1), m = '2d', k = -1;
    if (/-3d$/.test(hs)) { m = '3d'; hs = hs.slice(0, -3); }
    D.benchmarks.forEach(function (b, i) { if (slug(b.id) === hs) k = i; });
    return { i: k, m: m };
  }

  function selectFromHash(initial) {
    var q = parseHash();
    if (q.i < 0 && location.hash.indexOf('#run-') === 0) {
      $('.stage').hidden = true;
      root.querySelectorAll('#rail .card').forEach(function (card) { card.setAttribute('aria-pressed', 'false'); });
      showStatus(D.submitted_runs_unavailable
        ? 'Submitted runs could not be loaded. Reload to retry or choose a benchmark.'
        : 'This submitted run is unavailable in this Explorer. Choose a benchmark.');
      return;
    }
    if (initial === true || $('.stage').hidden || (q.i >= 0 && (q.i !== bi || q.m !== mode))) {
      chooseBenchmark(q.i >= 0 ? q.i : 0, q.i >= 0 ? q.m : '2d', true);
    }
  }

  fetch(root.dataset.src).then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); }).then(function (data) {
    if (dead) return;
    D = data; drawRail();
    root.querySelectorAll('#viewbar button').forEach(function (btn) { btn.addEventListener('click', function () { setMode(btn.dataset.mode); }); });
    root.querySelectorAll('#sortbar button').forEach(function (btn) { btn.addEventListener('click', function () { setOrder(btn.dataset.sort); }); });
    selectFromHash(true);
    var raf = 0;
    ro = new ResizeObserver(function () {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(function () {
        var w = Math.floor($('#plot').clientWidth);
        if (D && w > 0 && Math.abs(w - lastW) > 1) renderPanels();
      });
    });
    ro.observe($('#plot'));
    onHash = selectFromHash;
    window.addEventListener('hashchange', onHash);
  }).catch(function () {
    $('#bname').textContent = 'Could not load the data';
    $('#plot').appendChild(h('p', 'err', 'The benchmark file (data.json) did not load. Reload the page to try again.'));
  });
    return function () {
      dead = true;
      if (ro) ro.disconnect();
      if (onHash) window.removeEventListener('hashchange', onHash);
    };
  }

  var cleanup = null;
  function init() {
    if (cleanup) { cleanup(); cleanup = null; }
    var root = document.getElementById('fr-app');
    if (root) cleanup = mount(root);
  }
  if (window.document$ && window.document$.subscribe) window.document$.subscribe(init);
  else if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
