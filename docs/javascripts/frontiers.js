/* Pareto frontier explorer for the Benchmark Results section.
   Mounts into <div id="fr-app" data-src="..."> and works with Material's instant navigation.
   Data comes from one JSON file (docs/assets/frontiers/data.json); to read from an API later,
   change only the fetch() call in mount(). Each config row is
   [id, model index per role, quality, cost per 1k queries, latency in seconds (HotpotQA and MathQA only)]. */
(function () {
  'use strict';
  var TEMPLATE = `<section class="stage">
<article class="panel chart-card">
<div class="chart-head">
<label class="benchmark-label" for="dataset-picker">Benchmark</label>
<select id="dataset-picker" name="benchmark" disabled><option>Loading…</option></select>
</div>
<div class="chart-body">
<div class="run-receipt" hidden><span></span><button type="button" aria-live="polite">Copy result link</button></div>
<p class="sub" id="bmeta"></p>
<div class="viewbar" id="viewbar" role="group" aria-label="Objectives shown" hidden>
<button type="button" data-mode="2d" aria-pressed="true">Quality and cost</button>
<button type="button" data-mode="3d" aria-pressed="false">Quality, cost and latency</button>
</div>
<div class="sortrow"><span class="sortlabel" id="sortlabel">Number frontier by</span>
<div class="viewbar" id="sortbar" role="group" aria-labelledby="sortlabel">
<button type="button" data-sort="cost" aria-pressed="true">Lowest cost</button>
<button type="button" data-sort="quality" aria-pressed="false">Best quality</button>
<button type="button" data-sort="latency" aria-pressed="false" hidden>Lowest latency</button>
</div>
</div>
<div class="legend" aria-hidden="true">
<span><svg width="26" height="12" viewBox="0 0 26 12"><line x1="2" y1="6" x2="24" y2="6" stroke="var(--accent)" stroke-width="2"/><circle cx="13" cy="6" r="4.5" fill="var(--accent)" stroke="var(--surface)" stroke-width="2"/></svg>On the frontier</span>
<span><svg width="12" height="12" viewBox="0 0 12 12"><circle cx="6" cy="6" r="3.5" fill="var(--dim)"/></svg>Other assignments</span>
</div>
<div class="plot" id="plot"></div>
<p class="hint" id="nolat" hidden>Latency was not collected for this benchmark, so only the quality and cost view is available.</p>
<p class="hint">Drag a box to zoom. Use ↺ to restore that plot. Hover or tap a point for details. Numbers follow the sort order above.</p>
</div>
</article>
<aside class="side">
<section class="panel" id="sel" aria-live="polite"></section>
<section class="panel" id="fl"></section>
</aside>
</section>`;

  function mount(root) {
    root.innerHTML = TEMPLATE;
  var NS = 'http://www.w3.org/2000/svg';
  var $ = function (s) { return root.querySelector(s); };
  function h(tag, cls, text) { var n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; }
  function sv(tag, attrs) { var n = document.createElementNS(NS, tag); for (var k in attrs) n.setAttribute(k, attrs[k]); return n; }

  var status = h('div', 'hint run-status');
  const retryButton = h('button', 'run-retry', 'Retry');
  retryButton.type = 'button';
  var coverageNote = h('p', 'coverage-note');
  coverageNote.hidden = true;
  $('#bmeta').after(coverageNote);
  status.setAttribute('role', 'status');
  status.hidden = true;
  root.prepend(status);
  var views = [];

  function showStatus(message, retry) {
    status.textContent = message || '';
    status.hidden = !message;
    if (!retry && D?.submitted_runs_unavailable && message) retry = () => location.reload();
    if (retry) {
      retryButton.onclick = retry;
      status.appendChild(retryButton);
    }
  }

  /* Each config row is [id, model index per role, quality, cost per 1k queries, latency (seconds, HotpotQA and MathQA only)]. */
  var KEYS = { quality: { i: 2, log: false }, cost: { i: 3, log: true }, latency: { i: 4, log: true } };
  var SPECS = {
    '2d': [{ x: 'cost', y: 'quality', size: 'big' }],
    '3d': [{ x: 'cost', y: 'quality', size: 'big' }, { x: 'latency', y: 'quality', size: 'small' }, { x: 'cost', y: 'latency', size: 'small' }]
  };

  var dead = false, ro = null, stageObserver = null, onHash = null, D = null, bi = 0, mode = '2d', order = 'cost', sel = 0, panels = [], lastW = 0;

  function B() { return D.benchmarks[bi]; }
  function val(c, k) { return c[KEYS[k].i]; }
  function slug(id) { return id.replace(/_/g, '-'); }
  function roleName(r) { return r.replace(/_/g, ' '); }
  function formatMeasured(value, decimals) {
    var rounded = value.toFixed(decimals);
    if (value !== 0 && Number(rounded) === 0) return String(Number(value.toPrecision(3)));
    return rounded;
  }
  function fmtCost(c) {
    return '$' + (c >= 100 ? Math.round(c).toLocaleString('en-US') : formatMeasured(c, c >= 1 ? 2 : 3));
  }
  function lowerBound(b,c) {
    return b.id === 'mathqa' && modelOf(b,c,0) === 'Qwen3 32B' && modelOf(b,c,1) === 'DeepSeek R1';
  }
  function fmtLat(b,c) {
    const s = c[4];
    if (lowerBound(b,c)) return '≥ ' + s + ' s';
    return (s >= 100 ? Math.round(s) : formatMeasured(s, 1)) + ' s';
  }
  function fmtQ(q) { return formatMeasured(q, 3); }
  function modelOf(b, c, r) { var m = c[1][r]; return m < 0 ? '—' : b.models[m]; }
  function fmtAxis(k, v, gap) {
    var digits = Math.max(k === 'quality' ? 2 : 0, Math.ceil(-Math.log10(gap)));
    var t = digits > 9 ? v.toExponential(7) : v.toLocaleString('en-US', {
      minimumFractionDigits: k === 'quality' ? 2 : 0, maximumFractionDigits: digits
    });
    return k === 'cost' ? '$' + t : k === 'latency' ? t + ' s' : t;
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

  // Group by measurements, never by rounded labels or click radius. Each
  // projection can have distinct ties even when the 3D points are unique.
  const pointGroups = new Map();
  let selectedAxes;
  function coincident(i, axes) {
    const key = axes.join(',');
    if (!pointGroups.has(key)) {
      const groups = new Map();
      pointGroups.set(key, B().configs.map((c, index) => {
        const values = axes.map(axis => val(c, axis)).join(',');
        if (!groups.has(values)) groups.set(values, []);
        const group = groups.get(values);
        group.push(index);
        return group;
      }));
    }
    return pointGroups.get(key)[i];
  }
  function pickPoint(i, axes, reveal) {
    const group = coincident(i, axes);
    const current = group.indexOf(sel);
    selectConfig(current < 0 ? i : group[(current + 1) % group.length], reveal, axes);
  }

  /* ---------- scales and ticks ---------- */
  function axisScale(b, k, start, fraction) {
    var lo = Infinity, hi = -Infinity;
    b.configs.forEach(function (c) { lo = Math.min(lo, val(c, k)); hi = Math.max(hi, val(c, k)); });
    var log = KEYS[k].log && lo > 0;
    var unitInterval = k === 'quality' && lo >= 0 && hi <= 1;
    if (log) {
      lo = Math.log10(lo) - Math.log10(1.15);
      hi = Math.log10(hi) + Math.log10(1.15);
    } else {
      var pad = (hi - lo) * 0.06;
      if (k === 'quality' || pad === 0) pad = Math.max(0.02, pad);
      // Leave room for markers at both score endpoints, including zero.
      lo = unitInterval || lo < 0 ? lo - pad : Math.max(0, lo - pad);
      hi += pad;
    }
    var span = hi - lo, lower = lo + start * span, width = span * fraction;
    return { log: log, unitInterval: unitInterval, domain: [lower, lower + width],
      fraction: function (value) { return ((log ? Math.log10(value) : value) - lower) / width; } };
  }
  function makeMap(b, xk, yk, w, hgt, m, view) {
    view = view || { left: 0, bottom: 0, width: 1, height: 1 };
    var x = axisScale(b, xk, view.left, view.width), y = axisScale(b, yk, view.bottom, view.height);
    var iw = w - m.l - m.r, ih = hgt - m.t - m.b;
    function xv(v) { return m.l + x.fraction(v) * iw; }
    function yv(v) { return m.t + (1 - y.fraction(v)) * ih; }
    return { x: x, y: y, iw: iw, ih: ih, xv: xv, yv: yv,
      X: function (c) { return xv(val(c, xk)); }, Y: function (c) { return yv(val(c, yk)); } };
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
    var raw = (d[1] - d[0]) / Math.max(2, Math.floor(len / minGap));
    var unit = Math.pow(10, Math.floor(Math.log10(raw)));
    var step = [1, 2, 5, 10].find(function (n) { return n * unit >= raw; }) * unit;
    var out = [], first = Math.ceil(d[0] / step);
    for (var i = 0; i <= Math.ceil(len / minGap) + 1; i++) {
      var v = (first + i) * step;
      if (v > d[1]) break;
      out.push(v);
    }
    return out;
  }
  function ticksFor(axis, len, gap) {
    var d = axis.domain;
    if (!axis.log) {
      var ticks = linTicks(d, len, gap);
      return axis.unitInterval ? ticks.filter(function (v) { return v >= 0 && v <= 1; }) : ticks;
    }
    if (d[1] - d[0] < 0.6) return linTicks(d.map(function (v) { return Math.pow(10, v); }), len, gap);
    return logTicks(d, len, gap);
  }
  function tickGap(ticks) {
    return ticks.length > 1 ? ticks[1] - ticks[0] : Math.abs(ticks[0]) || 1;
  }
  function axisTitle(b, k, w, log) {
    if (k === 'quality') return b.metric;
    var title = k === 'cost' ? (w < 460 ? 'Cost, USD / 1k queries' : 'Deployment cost, USD per 1,000 queries')
      : b.latency_metric === 'agent_runtime_with_cache_adjustment_seconds' ? 'Agent runtime, s per query'
      : w < 460 ? 'Latency, s per query' : 'Server latency, seconds per query';
    return title + (log ? ' (log)' : '');
  }

  /* ---------- benchmark selection ---------- */
  const picker = $('#dataset-picker');
  const placeholder = h('option', null, 'Choose another benchmark');
  placeholder.value = '';
  placeholder.disabled = placeholder.hidden = true;
  const receipt = $('.run-receipt');
  const copyRun = receipt.querySelector('button');
  const copyLabel = copyRun.textContent;
  function resetCopy() {
    clearTimeout(copyRun.timer);
    copyRun.copyVersion = (copyRun.copyVersion || 0) + 1;
    copyRun.textContent = copyLabel;
    receipt.querySelector('textarea')?.remove();
  }
  copyRun.onclick = () => window.copyAgentOpt(copyRun, location.origin + location.pathname + '#' + hashFor(true));
  picker.onchange = () => chooseBenchmark(Number(picker.value), mode);

  const runLabels = new Map();
  function populatePicker(){
    picker.replaceChildren();
    const groups = new Map();
    runLabels.clear();
    const names = new Map();
    for (const b of D.benchmarks) {
      if (!names.has(b.name)) names.set(b.name, []);
      names.get(b.name).push(b);
    }
    // Keep the original benchmark name. Disambiguate repeats even with identical coverage.
    for (const matches of names.values()) {
      if (matches.length < 2) continue;
      const runs = matches.filter(b => typeof b.submission_id === 'string');
      let length = 8;
      while (length < 36 && new Set(runs.map(b => b.submission_id.slice(0, length))).size < runs.length) length++;
      for (const b of runs) runLabels.set(b.id, b.submission_id.slice(0, length));
    }
    D.benchmarks.forEach((b,i) => {
      if(!groups.has(b.group)) {
        const group = h('optgroup');
        group.label=b.group;
        groups.set(b.group,group);
        picker.appendChild(group);
      }
      const shortId = runLabels.get(b.id);
      const counts = shortId ? ' · ' + b.evaluated_cells.toLocaleString('en-US') + '/' +
        b.total_cells.toLocaleString('en-US') + ' cells' : '';
      const opt = h('option', null, shortId ? shortId + ' · ' + b.name + counts : b.name);
      opt.value=i;
      groups.get(b.group).appendChild(opt);
    });
    picker.value = bi;
    picker.disabled = false;
  }

  function copySelection(box,b,c) {
    const btn=h('button','ao-small','Copy model names');
    btn.type='button';
    btn.setAttribute('aria-live','polite');
    btn.onclick = () => {
      const models=Object.fromEntries(b.roles.map((role,k)=>[role, c[1][k]<0?null:modelOf(b,c,k)]));
      window.copyAgentOpt(btn,JSON.stringify(models,null,2));
    };
    box.appendChild(btn);
  }

  /* ---------- chart panels ---------- */
  var orbitAngles = [-53*Math.PI/180, 24*Math.PI/180], markOrbit = null;
  // Figure 6 triangulates on the plane perpendicular to the equally weighted
  // improvement direction after normalizing the three measured axis ranges.
  function frontierMesh(points, frontier) {
    var indices = Array.from(frontier);
    if (indices.length < 3) return {faces: [], edges: []};
    var minima = [Infinity, Infinity, Infinity], maxima = [-Infinity, -Infinity, -Infinity];
    points.forEach(function (point) {
      point.forEach(function (v, k) {
        minima[k] = Math.min(minima[k], v);
        maxima[k] = Math.max(maxima[k], v);
      });
    });
    var plane = indices.map(function (index) {
      var v = points[index].map(function (value, k) {
        var span = maxima[k] - minima[k];
        return span ? (value - minima[k]) / span : 0;
      });
      return [(v[1] - v[0]) / Math.sqrt(2), (-v[0] - v[1] - 2 * v[2]) / Math.sqrt(6)];
    });
    var mesh = Delaunator.from(plane), faces = [], edges = [];
    for (var e = 0; e < mesh.triangles.length; e += 3) {
      faces.push([indices[mesh.triangles[e]], indices[mesh.triangles[e+1]], indices[mesh.triangles[e+2]]]);
    }
    mesh.halfedges.forEach(function (twin, edge) {
      if (twin >= 0 && twin < edge) return;
      var next = edge % 3 === 2 ? edge - 2 : edge + 1;
      edges.push([indices[mesh.triangles[edge]], indices[mesh.triangles[next]], twin < 0]);
    });
    return {faces: faces, edges: edges};
  }
  function orbitPlot(host) {
    var b = B(), keys = ['cost', 'latency', 'quality'];
    var scales = keys.map(function (key) { return axisScale(b, key, 0, 1); });
    var points = b.configs.map(function (c) {
      return keys.map(function (key, i) { return scales[i].fraction(val(c, key)); });
    });
    var frontier = new Set(ORD());
    var mesh = frontierMesh(points, frontier);
    var svg = sv('svg', {class:'orbit-chart', viewBox:'0 0 600 470', tabindex:0, role:'group',
      'aria-label':'Three-objective frontier. Drag or use the arrow keys to rotate. Home restores the view.'});
    var reset = h('button', 'orbit-reset', 'Reset view');
    reset.type = 'button';
    var head = h('div', 'orbit-head');
    head.append(h('strong', '', 'Three-objective frontier'), reset);
    var note = h('p', 'orbit-note', 'Drag to rotate · Select a point to inspect its assignment.');
    var tip = h('div', 'tip');
    tip.hidden = true;
    host.append(head, svg, note, tip);
    if (mesh.faces.length) host.appendChild(h('p', 'orbit-caption',
      'The gray mesh connects measured frontier points. Its interior is a visual guide.'));
    var projected = [], hover = -1, held = null;
    var angle = orbitAngles;
    var markerLayer, project;
    function paint() {
      var ca=Math.cos(angle[0]), sa=Math.sin(angle[0]), ce=Math.cos(angle[1]), se=Math.sin(angle[1]);
      project = function (v) {
        var x=(v[0]-.5)*282, y=(v[1]-.5)*232, z=(v[2]-.5)*212;
        var near=x*ca+y*sa;
        return [300-x*sa+y*ca, 229+near*se-z*ce, near*ce+z*se];
      };
      function polygon(vs) { return vs.map(function(v){ return project(v).slice(0,2).join(','); }).join(' '); }
      function at(dim,t,base) { var v=base.slice(); v[dim]=t; return v; }
      svg.replaceChildren();
      function line(a,b,cls) {
        svg.appendChild(sv('polyline',{points:polygon([a,b]),class:cls}));
      }
      function label(v,txt,dx,dy,anchor,cls) {
        var p=project(v), el=sv('text',{x:p[0]+dx,y:p[1]+dy,'text-anchor':anchor,class:cls});
        el.textContent=txt; svg.appendChild(el);
      }
      // Use the far walls for the grid and the near edges for the horizontal axes.
      var fx=ca>0?0:1, fy=sa>0?0:1;
      var bases=[[0,1-fy,0],[1-fx,0,0],[sa<0?0:1,ca>0?0:1,0]];
      var names=['Cost / 1k queries','Latency (s)',b.metric || 'Mean score'];
      scales.forEach(function(scale,k) {
        var ticks=ticksFor(scale,190,60), gap=tickGap(ticks);
        ticks.forEach(function(t) {
          var n=scale.fraction(t);
          if(k===0) line([n,0,0],[n,1,0],'orbit-grid');
          if(k===1) line([0,n,0],[1,n,0],'orbit-grid');
          if(k===2) { line([fx,1-fy,n],[fx,fy,n],'orbit-grid'); line([fx,fy,n],[1-fx,fy,n],'orbit-grid'); }
          label(at(k,n,bases[k]),fmtAxis(keys[k],t,gap), k===2?-9:0,k===2?4:18,k===2?'end':'middle','orbit-tick');
        });
        line(at(k,0,bases[k]),at(k,1,bases[k]),'orbit-axis');
        var offset = k === 2 ? 0 : (project(at(k,.5,bases[k]))[0] < 300 ? -14 : 14);
        label(at(k,k===2?1:.5,bases[k]),names[k]+(scale.log?' (log)':''),offset,k===2?-15:51,'middle','orbit-label');
      });
      projected = points.map(project);
      var dots = '';
      projected.forEach(function(p,i){if(!frontier.has(i)) dots+='M'+p[0].toFixed(1)+' '+p[1].toFixed(1)+'h0';});
      svg.appendChild(sv('path', {d: dots, class: 'orbit-dots'}));
      function vertices(indices) {
        return indices.map(function (i) { return projected[i].slice(0, 2).join(','); }).join(' ');
      }
      function depth(face) {
        return projected[face[0]][2] + projected[face[1]][2] + projected[face[2]][2];
      }
      var facesLayer = sv('g', {class: 'orbit-faces'});
      mesh.faces.slice().sort(function (a, b) { return depth(a) - depth(b); }).forEach(function (face) {
        facesLayer.appendChild(sv('polygon', {points: vertices(face)}));
      });
      mesh.edges.forEach(function (edge) {
        facesLayer.appendChild(sv('polyline', {points: vertices(edge.slice(0, 2)), class: edge[2] ? 'rim' : 'seam'}));
      });
      svg.appendChild(facesLayer);
      var dotLayer = sv('g', {});
      svg.appendChild(dotLayer);
      Array.from(frontier).sort(function(a,b){return projected[a][2]-projected[b][2];}).forEach(function(i){
        var p=projected[i];
        dotLayer.appendChild(sv('circle',{cx:p[0],cy:p[1],r:4.4,class:'orbit-point'}));
      });
      markerLayer=sv('g',{}); svg.appendChild(markerLayer); markers();
    }
    function markers() {
      markerLayer.replaceChildren();
      var active = hover >= 0 ? hover : sel;
      if (active >= 0) {
        var point = points[active], top = projected[active];
        var foot = project([point[0], point[1], 0]);
        markerLayer.appendChild(sv('line', {x1:top[0], y1:top[1], x2:foot[0], y2:foot[1], class:'orbit-stem'}));
      }
      new Set([sel,hover]).forEach(function(i){
        if(i<0) return;
        var p=projected[i];
        markerLayer.appendChild(sv('circle',{cx:p[0],cy:p[1],r:7.4,class:'orbit-ring'}));
      });
    }
    function nearest(ev) {
      var matrix=svg.getScreenCTM();
      var q=new DOMPoint(ev.clientX,ev.clientY).matrixTransform(matrix.inverse());
      var limit=9/Math.hypot(matrix.a,matrix.b), best=-1;
      projected.forEach(function(p,i){
        var d=Math.hypot(p[0]-q.x,p[1]-q.y);
        if(d<limit || (d===limit && best>=0 && projected[best][2]<p[2])) {limit=d;best=i;}
      });
      return best;
    }
    function tilt(rad) { return Math.max(.09,Math.min(1.46,rad)); }
    function home() { angle[0]=-53*Math.PI/180; angle[1]=24*Math.PI/180; setHover(-1,null); paint(); }
    reset.onclick=home;
    svg.onkeydown=function(ev) {
      if(ev.key==='Home') { ev.preventDefault(); home(); return; }
      else if(ev.key==='ArrowLeft' || ev.key==='ArrowRight') angle[0]+=(ev.key==='ArrowLeft'?-1:1)*.12;
      else if(ev.key==='ArrowUp' || ev.key==='ArrowDown') angle[1]=tilt(angle[1]+(ev.key==='ArrowUp'?.1:-.1));
      else return;
      ev.preventDefault();setHover(-1,null);paint();
    };
    svg.onpointerdown=function(ev) {
      if(held || ev.button!==0) return;
      held={id:ev.pointerId,x:ev.clientX,y:ev.clientY,a:angle[0],e:angle[1],drag:false};
      svg.setPointerCapture(ev.pointerId);
    };
    svg.onpointermove=function(ev){
      if(!held) {
        var i=nearest(ev);
        setHover(i,null);
        if(i>=0) {
          var point=new DOMPoint(projected[i][0],projected[i][1]).matrixTransform(svg.getScreenCTM());
          var bounds=host.getBoundingClientRect();
          showPointTip(i,tip,point.x-bounds.left-host.clientLeft,point.y-bounds.top-host.clientTop,host.clientWidth,host.clientHeight);
        }
        return;
      }
      if(held.id!==ev.pointerId) return;
      var dx=ev.clientX-held.x,dy=ev.clientY-held.y;
      if(Math.hypot(dx,dy)>4) held.drag=true;
      if(held.drag) {angle[0]=held.a-dx*.009;angle[1]=tilt(held.e+dy*.007);setHover(-1,null);paint();}
    };
    svg.onpointerup=function(ev) {
      if(!held || held.id!==ev.pointerId) return;
      var i=held.drag?-1:nearest(ev); held=null;
      if(i>=0) pickPoint(i,frontierKeys(),true);
    };
    svg.onpointercancel=svg.onlostpointercapture=function(){held=null;};
    svg.onpointerleave=function(){if(!held) setHover(-1,null);};
    paint();
    return function(i){tip.hidden=true;hover=i;markers();};
  }


  function renderPanels() {
    var b = B(), host = $('#plot'), specs = SPECS[mode];
    host.replaceChildren(); panels = []; markOrbit = null;
    var grid = h('div', 'panels ' + (mode === '3d' ? 'p3' : 'p2'));
    host.appendChild(grid);
    var projections = grid;
    if (mode === '3d') {
      var orbit = h('section','orbit');
      projections = h('div','projections');
      grid.append(orbit, projections);
      markOrbit = orbitPlot(orbit);
    }
    var wrappers = specs.map(function () { var w = h('div','pw'); projections.appendChild(w); return w; });
    wrappers.forEach(function (wr, k) {
      drawPanel(wr, specs[k], k);
      attachBoxZoom(wr, specs[k], k);
    });
    lastW = Math.floor(host.clientWidth);
    lastPlotHeight = host.clientHeight;
  }

  var lastPlotHeight = 0;
  var siteHeader = document.querySelector('.md-header');
  function headerHeight() { return siteHeader ? siteHeader.offsetHeight : 0; }
  function fitOrbitOnScreen() {
    var plots = $('.panels.p3');
    if (!getComputedStyle(plots).getPropertyValue('--fit-orbit').trim()) return;
    var bounds = plots.getBoundingClientRect(), top = headerHeight() + 8;
    if (bounds.top < top || bounds.bottom > window.innerHeight) window.scrollBy(0, bounds.top - top);
  }

  function attachBoxZoom(wr, spec, k) {
    var drag = null, skipClick = false;
    function cancel() {
      if (!drag) return;
      var d = drag;
      drag = null;
      d.box.remove();
      if (d.svg.hasPointerCapture(d.id)) d.svg.releasePointerCapture(d.id);
    }
    function bounds(ev) {
      var p = panels[k], pos = p.position(ev);
      var x = Math.max(p.m.l, Math.min(p.m.l + p.iw, pos.x));
      var y = Math.max(p.m.t, Math.min(p.m.t + p.ih, pos.y));
      return {x: Math.min(drag.start.x, x), y: Math.min(drag.start.y, y),
              width: Math.abs(x - drag.start.x), height: Math.abs(y - drag.start.y)};
    }
    wr.addEventListener('dragstart', function (ev) { ev.preventDefault(); });
    wr.addEventListener('pointerdown', function (ev) {
      skipClick = false;
      var p = panels[k];
      if (drag || ev.pointerType !== 'mouse' || ev.button !== 0 || !p.svg.contains(ev.target)) return;
      var start = p.position(ev);
      if (!p.inside(start)) return;
      var box = sv('rect', {class: 'zoom-box', width: 0, height: 0});
      p.svg.appendChild(box);
      drag = {start: start, box: box, svg: p.svg, id: ev.pointerId};
      p.svg.focus({preventScroll: true});
      p.svg.setPointerCapture(ev.pointerId);
    });
    wr.addEventListener('pointermove', function (ev) {
      if (!drag || drag.id !== ev.pointerId) return;
      var b = bounds(ev);
      if (Math.max(b.width, b.height) >= 6) {
        skipClick = true;
        setHover(-1, null);
      }
      Object.keys(b).forEach(function (key) { drag.box.setAttribute(key, b[key]); });
    });
    wr.addEventListener('pointerup', function (ev) {
      if (!drag || drag.id !== ev.pointerId) return;
      var b = bounds(ev), p = panels[k];
      cancel();
      if (b.width < 6 || b.height < 6) return;
      skipClick = true;
      var old = views[k] || {left: 0, bottom: 0, width: 1, height: 1};
      var width = old.width * b.width / p.iw, height = old.height * b.height / p.ih;
      if (Math.min(width, height) < 1e-8) return;
      views[k] = {
        left: old.left + old.width * (b.x - p.m.l) / p.iw,
        bottom: old.bottom + old.height * (1 - (b.y + b.height - p.m.t) / p.ih),
        width: width, height: height
      };
      setHover(-1, null);
      drawPanel(wr, spec, k);
      panels[k].svg.focus({preventScroll: true});
    });
    wr.addEventListener('pointercancel', cancel);
    wr.addEventListener('lostpointercapture', cancel);
    wr.addEventListener('keydown', function (ev) {
      if (ev.key === 'Escape' && drag) { skipClick = true; cancel(); }
    });
    wr.addEventListener('click', function (ev) {
      if (skipClick && ev.detail && panels[k].svg.contains(ev.target)) { ev.stopPropagation(); skipClick = false; }
    }, true);
  }

  function restorePanel(wr, spec, k) {
    views[k] = null;
    setHover(-1, null);
    drawPanel(wr, spec, k);
    panels[k].svg.focus({preventScroll: true});
  }

  function drawPanel(wr, spec, k) {
    var b = B(), fset = new Set(ORD()), n = b.configs.length, big = spec.size === 'big';
    var w = Math.max(1, Math.floor(wr.clientWidth)), hgt;
    if (mode === '2d') hgt = Math.round(Math.min(425, Math.max(300, w * 0.50)));
    else if (getComputedStyle(wr).getPropertyValue('--fit-orbit').trim()) hgt = Math.max(1, wr.clientHeight);
    else hgt = Math.round(Math.min(220, Math.max(170, w * 0.48)));
    var m = { l: big ? 58 : 52, r: 16, t: mode === '3d' ? 16 : 38, b: big ? 50 : 46 };
    // Short projections have no space above the data for the reset button.
    // Reserve its width on the right so it cannot intercept a frontier point.
    if (mode === '3d') { m.l = 64; m.r = 44; }
    var mp = makeMap(b, spec.x, spec.y, w, hgt, m, views[k]);
    var svg = sv('svg', {
      width: w, height: hgt, viewBox: '0 0 ' + w + ' ' + hgt, class: 'chart', role: 'group', tabindex: '-1',
      'aria-label': b.name + ': ' + spec.y + ' against ' + spec.x + ' for ' + n + ' model assignments, ' + fset.size + ' on the frontier.'
    });
    var t, v;
    var yTicks = ticksFor(mp.y, mp.ih, 30);
    yTicks.forEach(function (val_) {
      var y = mp.yv(val_);
      svg.appendChild(sv('line', { x1: m.l, x2: w - m.r, y1: y, y2: y, class: 'grid' }));
      t = sv('text', { x: m.l - 8, y: y + 4, 'text-anchor': 'end', class: 'tick' }); t.textContent = fmtAxis(spec.y, val_, tickGap(yTicks)); svg.appendChild(t);
    });
    var xTicks = ticksFor(mp.x, mp.iw, 46);
    xTicks.forEach(function (val_) {
      var x = mp.xv(val_);
      svg.appendChild(sv('line', { x1: x, x2: x, y1: m.t, y2: hgt - m.b, class: 'grid' }));
      t = sv('text', { x: x, y: hgt - m.b + 17, 'text-anchor': 'middle', class: 'tick' }); t.textContent = fmtAxis(spec.x, val_, tickGap(xTicks)); svg.appendChild(t);
    });
    svg.appendChild(sv('line', { x1: m.l, x2: m.l, y1: m.t, y2: hgt - m.b, class: 'axis' }));
    svg.appendChild(sv('line', { x1: m.l, x2: w - m.r, y1: hgt - m.b, y2: hgt - m.b, class: 'axis' }));
    t = sv('text', { x: m.l + mp.iw / 2, y: hgt - 8, 'text-anchor': 'middle', class: 'atitle' }); t.textContent = axisTitle(b, spec.x, w, mp.x.log); svg.appendChild(t);
    t = sv('text', { x: 14, y: m.t + mp.ih / 2, 'text-anchor': 'middle', class: 'atitle', transform: 'rotate(-90 14 ' + (m.t + mp.ih / 2) + ')' });
    t.textContent = axisTitle(b, spec.y, mp.ih + 200, mp.y.log);
    if (mode === '3d' && spec.y === 'latency' && hgt < 205) {
      var runtime = b.latency_metric === 'agent_runtime_with_cache_adjustment_seconds';
      t.textContent = (runtime ? 'Runtime' : 'Latency') + (mp.y.log ? ' (s, log)' : ' (s)');
    }
    svg.appendChild(t);

    var P = b.configs.map(function (c) { return { x: mp.X(c), y: mp.Y(c) }; }), d = '', i;
    var clipId = 'fr-plot-clip-' + k;
    var clip = sv('clipPath', {id: clipId});
    clip.appendChild(sv('rect', {x: m.l, y: m.t, width: mp.iw, height: mp.ih}));
    svg.appendChild(clip);
    var marks = sv('g', {'clip-path': 'url(#' + clipId + ')'});
    svg.appendChild(marks);
    for (i = 0; i < n; i++) if (!fset.has(i)) d += 'M' + P[i].x.toFixed(1) + ' ' + P[i].y.toFixed(1) + 'h0';
    marks.appendChild(sv('path', { d: d, class: 'dots', 'stroke-width': n > 600 ? 4 : n > 150 ? 5.5 : 8 }));
    if (mode === '2d') marks.appendChild(sv('polyline', { class: 'fline', points: b.frontier.map(function (j) { return P[j].x.toFixed(1) + ',' + P[j].y.toFixed(1); }).join(' ') }));
    ORD().forEach(function (j) { marks.appendChild(sv('circle', { class: 'fp', cx: P[j].x, cy: P[j].y, r: 5.5 })); });
    var selG = sv('g', {}), hovG = sv('g', {});
    marks.appendChild(hovG); marks.appendChild(selG);
    var tip = h('div', 'tip'); tip.hidden = true;
    wr.replaceChildren(svg, tip);
    var fullView = h('button', 'full-view', '↺');
    fullView.type = 'button';
    fullView.disabled = !views[k];
    fullView.setAttribute('aria-label', 'Reset zoom for this plot');
    fullView.title = 'Reset zoom for this plot';
    fullView.addEventListener('click', function () { restorePanel(wr, spec, k); });
    wr.appendChild(fullView);
    var p = { svg: svg, P: P, axes: [spec.x, spec.y], fset: fset, selG: selG, hovG: hovG, tip: tip, w: w, h: hgt };
    p.m = m; p.iw = mp.iw; p.ih = mp.ih;
    p.position = function (ev) { return new DOMPoint(ev.clientX, ev.clientY).matrixTransform(svg.getScreenCTM().inverse()); };
    p.inside = function (q) { return q.x >= m.l && q.x <= w-m.r && q.y >= m.t && q.y <= hgt-m.b; };
    panels[k] = p;

    function nearest(ev) {
      var pos = p.position(ev), best = -1, bd = 28 * 28;
      if (!p.inside(pos)) return -1;
      for (var j = 0; j < P.length; j++) {
        if (!p.inside(P[j])) continue;
        var dx = P[j].x - pos.x, dy = P[j].y - pos.y, dd = dx * dx + dy * dy;
        if (dd < bd || (dd === bd && best >= 0 && fset.has(j) && !fset.has(best))) { bd = dd; best = j; }
      }
      return best;
    }
    svg.addEventListener('pointermove', function (ev) { setHover(nearest(ev), p); });
    svg.addEventListener('pointerleave', function () { setHover(-1, p); });
    svg.addEventListener('click', function (ev) { var j = nearest(ev); if (j >= 0) pickPoint(j, p.axes, false); });
    updateSelMarker(p);
  }

  function updateSelMarker(p) {
    var q = p.P[sel], r = RANK().get(sel);
    p.selG.replaceChildren();
    if (!p.inside(q)) return;
    if (!p.fset.has(sel)) p.selG.appendChild(sv('circle', { class: 'sel-dot', cx: q.x, cy: q.y, r: 5.5 }));
    p.selG.appendChild(sv('circle', { class: 'sel-ring', cx: q.x, cy: q.y, r: 9.5 }));
    if (r) {
      var y = q.y - 10;
      var label = sv('text', { x: q.x + 13, y: y, class: 'sel-label' });
      label.textContent = '#' + r;
      p.selG.appendChild(label);
      // Measure the rendered number inside the same SVG coordinate system as the clip.
      var box = label.getBBox(), pad = 2;
      if (box.x + box.width > p.m.l + p.iw - pad) {
        label.setAttribute('text-anchor', 'end');
        label.setAttribute('x', Math.max(p.m.l + pad + box.width, q.x - 13));
      }
      if (box.y < p.m.t + pad) {
        var ascent = y - box.y;
        label.setAttribute('y', Math.min(q.y + 10 + ascent, p.m.t + p.ih - pad - (box.height - ascent)));
      }
    }
  }

  function setHover(i, src) {
    if (markOrbit) markOrbit(i);
    panels.forEach(function (p) {
      p.hovG.replaceChildren();
      if (i >= 0) p.hovG.appendChild(sv('circle', { class: 'hov-ring', cx: p.P[i].x, cy: p.P[i].y, r: 8 }));
      if (i < 0 || p !== src) p.tip.hidden = true;
    });
    if (i < 0 || !src) return;
    var q = src.P[i];
    showPointTip(i, src.tip, q.x, q.y, src.w, src.h, src.axes);
  }

  function showPointTip(i, tip, pointX, pointY, width, height, axes = frontierKeys()) {
    const group = coincident(i, axes);
    if (group.includes(sel)) i = sel;
    var b = B(), c = b.configs[i], r = RANK().get(i);
    tip.replaceChildren();
    if (group.length > 1) tip.appendChild(h('div', 'v', group.length + ' configurations here · Click to switch'));
    tip.appendChild(h('div', 'v', (r ? '#' + r + ' · ' : '') + 'quality ' + fmtQ(c[2]) + ' · ' + fmtCost(c[3]) + ' / 1k' + (b.latency ? ' · ' + fmtLat(b,c) : '')));
    tip.appendChild(h('div', 'r', questionCoverage(b, c)));
    b.roles.forEach(function (role, k) {
      var row = h('div', 'r'); row.appendChild(document.createTextNode(roleName(role) + ': '));
      row.appendChild(h('b', null, modelOf(b, c, k))); tip.appendChild(row);
    });
    tip.hidden = false;
    var tw = tip.offsetWidth, th = tip.offsetHeight;
    var x = pointX + 14; if (x + tw > width - 4) x = pointX - tw - 14; if (x < 4) x = 4;
    var y = Math.max(4, Math.min(pointY - th / 2, height - th - 4));
    tip.style.left = x + 'px'; tip.style.top = y + 'px';
  }

  /* ---------- selection panel ---------- */
  function questionCoverage(b, c) {
    // Bundled benchmark rows summarize the entire question set.
    var measured = c[5] == null ? b.questions : c[5];
    return 'Evaluated on ' + measured.toLocaleString('en-US') + ' of ' +
      b.questions.toLocaleString('en-US') + ' questions.';
  }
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
    const group = coincident(sel, selectedAxes);
    const tied = !r && mode === '2d' && group.some(i => RANK().has(i));
    const onFrontier = r || tied;
    box.replaceChildren();
    box.appendChild(h('p', 'kicker', 'Selected configuration'));
    var chip = h('span', 'chip ' + (onFrontier ? 'on' : 'off'));
    chip.appendChild(icon(onFrontier ? 'on' : 'off'));
    chip.appendChild(document.createTextNode(tied ? 'Tied on the frontier' : r ? 'On the frontier · #' + r + ' of ' + ord.length : 'Not on the frontier'));
    box.appendChild(chip);
    if (group.length > 1) {
      const label = h('label', 'point-choices', group.length + ' configurations at this point');
      const choices = h('select');
      group.forEach((index, position) => {
        const row = b.configs[index];
        const names = b.roles.map((role, k) => roleName(role) + ': ' + modelOf(b, row, k));
        choices.add(new Option((position + 1) + ' · ' + names.join(' / '), index));
      });
      choices.value = String(sel);
      choices.onchange = () => {
        selectConfig(Number(choices.value), true, selectedAxes);
        $('#sel select').focus({preventScroll:true});
      };
      label.appendChild(choices);
      box.appendChild(label);
    }
    var dl = h('dl', 'roles');
    b.roles.forEach(function (role, k) {
      var row = h('div', 'role'); row.appendChild(h('dt', null, roleName(role))); row.appendChild(h('dd', null, modelOf(b, c, k))); dl.appendChild(row);
    });
    box.appendChild(dl);
    var stats = h('div', 'stats'); stats.style.setProperty('--cols', b.latency ? 3 : 2);
    var items = [['Quality', fmtQ(c[2])], ['Cost / 1k queries', fmtCost(c[3])]];
    if (b.latency) items.push(['Latency / query', fmtLat(b,c)]);
    items.forEach(function (pr) {
      var s = h('div', 'stat'); s.appendChild(h('div', 'l', pr[0])); s.appendChild(h('div', 'n', pr[1])); stats.appendChild(s);
    });
    box.appendChild(stats);
    if (b.results_kind === 'estimate') {
      box.appendChild(h('p', 'note', questionCoverage(b, c)));
    }
    if (!onFrontier) {
      var dom = dominator(b, sel);
      if (dom >= 0) {
        box.appendChild(h('p', 'note', mode === '3d'
          ? 'Another assignment is at least as good on quality, cost and latency.'
          : 'Another assignment costs no more and scores at least as high.'));
        var btn = h('button', 'linkbtn', 'Show that assignment'); btn.type = 'button';
        btn.addEventListener('click', function () { selectConfig(dom, true); });
        box.appendChild(btn);
      }
    }
    copySelection(box,b,c);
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
      btn.appendChild(h('span', 'l', mode === '3d' ? fmtLat(b,c) : ''));
      btn.appendChild(h('span', 'm', b.roles.map(function (role, r) { return modelOf(b, c, r); }).join(' · ')));
      btn.addEventListener('click', function () { selectConfig(i, true); });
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
        var list = el.parentElement, row = el.getBoundingClientRect();
        var top = list.querySelector('.fi-h').getBoundingClientRect().bottom;
        var bottom = list.getBoundingClientRect().top + list.clientTop + list.clientHeight;
        if (row.top < top || row.height > bottom - top) list.scrollTop += row.top - top;
        else if (row.bottom > bottom) list.scrollTop += row.bottom - bottom;
      }
    });
  }

  /* ---------- state changes ---------- */
  function selectConfig(i, reveal, axes = frontierKeys()) {
    selectedAxes = axes;
    sel = i;
    if (B().submission_id) syncHash();
    setHover(-1, null);
    panels.forEach(function (p, k) {
      if (reveal && views[k] && !p.inside(p.P[i])) {
        var focused = document.activeElement === p.svg;
        views[k] = null;
        drawPanel(p.svg.parentElement, SPECS[mode][k], k);
        if (focused) panels[k].svg.focus({preventScroll: true});
      } else {
        updateSelMarker(p);
      }
    });
    drawSel();
    markList();
  }
  function hashFor(withConfig) {
    let fragment = slug(B().id) + (mode === '3d' ? '-3d' : '');
    if (withConfig && B().submission_id) {
      fragment += '?' + new URLSearchParams({config: B().configs[sel][0], sort: order});
    }
    return fragment;
  }
  function syncHash() {
    resetCopy();
    try { history.replaceState(null, '', '#' + hashFor(true)); } catch (e) { /* file preview */ }
  }
  function updateViewbar() {
    var b = B();
    $('#viewbar').hidden = !b.latency; $('#nolat').hidden = !!b.latency;
    root.querySelectorAll('#viewbar button').forEach(function (btn) { btn.setAttribute('aria-pressed', String(btn.dataset.mode === mode)); });
    root.querySelector('#sortbar [data-sort="latency"]').hidden = mode !== '3d';
    root.querySelectorAll('#sortbar button').forEach(function (btn) { btn.setAttribute('aria-pressed', String(btn.dataset.sort === order)); });
  }
  function chooseBenchmark(i, m, fromHash) {
    resetCopy();
    placeholder.remove();
    views = [];
    $('.chart-body').hidden = $('.side').hidden = false;
    showStatus(feedMessage());
    bi = i; var b = B();
    pointGroups.clear();
    stopRetry();
    receipt.hidden = !b.submission_id;
    if (!receipt.hidden) {
      const label = runLabels.get(b.id);
      const coverage = b.evaluated_cells === b.total_cells ? 'Full coverage' : 'Partial coverage';
      receipt.querySelector('span').textContent = (label ? 'Run ' + label : 'Submitted run') + ' · ' + coverage;
    }
    mode = (m === '3d' && b.latency) ? '3d' : '2d';
    selectedAxes = frontierKeys();
    if (fromHash && b.submission_id) order = fromHash.sort;
    if (order === 'latency' && mode !== '3d') order = 'cost';
    sel = ORD().reduce(function (a, k) { return b.configs[k][2] > b.configs[a][2] ? k : a; }, ORD()[0]);
    if (fromHash && b.submission_id && fromHash.config !== null) {
      const index = b.configs.findIndex(c => String(c[0]) === fromHash.config);
      if (index >= 0) sel = index;
      else showStatus('This configuration is unavailable. Showing the highest quality option in this run.');
    }
    picker.value = bi;
    coverageNote.hidden = b.results_kind !== 'estimate';
    if (!coverageNote.hidden) {
      var percent = (100 * b.evaluated_cells / b.total_cells).toLocaleString('en-US', {maximumFractionDigits: 2});
      coverageNote.textContent = 'Observed frontier · ' + percent + '% coverage. Each point averages the questions evaluated for that assignment. Assignments can cover different questions.';
    }
    $('#bmeta').textContent = b.questions.toLocaleString('en-US') + ' questions in this dataset · ' +
      b.configs.length.toLocaleString('en-US') + ' assignments · ' + b.models.length + ' models';
    if (b.submission_id) {
      var latency = b.latency_metric === 'cumulative_llm_server_seconds' ? 'cumulative LLM server latency' : 'cache-adjusted agent runtime';
      $('#bmeta').textContent += ' · ' + b.evaluated_cells.toLocaleString('en-US') + '/' +
        b.total_cells.toLocaleString('en-US') + ' cells · ' + latency;
    }
    updateViewbar(); renderPanels(); drawSel(); drawFrontierList();
    if (!fromHash) syncHash();
    if (mode === '3d') fitOrbitOnScreen();
  }
  function setMode(m) {
    if (m === mode || (m === '3d' && !B().latency)) return;
    views = [];
    mode = m; selectedAxes = frontierKeys();
    if (mode !== '3d' && order === 'latency') order = 'cost';
    updateViewbar(); renderPanels(); drawSel(); drawFrontierList(); syncHash();
    if (mode === '3d') fitOrbitOnScreen();
  }
  function setOrder(o) {
    if (o === order) return;
    order = o; updateViewbar(); renderPanels(); drawSel(); drawFrontierList();
    if (B().submission_id) syncHash();
  }
  function parseHash() {
    let [hs, search] = location.hash.slice(1).split('?');
    const params = new URLSearchParams(search);
    const sort = params.get('sort');
    let m = '2d', k = -1;
    if (/-3d$/.test(hs)) { m = '3d'; hs = hs.slice(0, -3); }
    D.benchmarks.forEach(function (b, i) { if (slug(b.id) === hs) k = i; });
    return { i: k, m: m, id: hs, config: params.get('config'),
      sort: ['quality', 'latency'].includes(sort) ? sort : 'cost' };
  }

  // A direct link may be opened before the background upload reaches the feed.
  let retryTimer, retryController;
  function stopRetry() {
    clearTimeout(retryTimer);
    if (retryController) retryController.abort();
    retryController = null;
  }
  function waitForRun(id) {
    if (feedPending || (embedded && !feed) ||
        !/^run-[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/.test(id)) return;
    const hash = location.hash;
    const delays = [2, 4, 8, 12, 16];
    const active = () => !dead && location.hash === hash && $('.chart-body').hidden;
    function schedule(failed) {
      if (!active()) return;
      const delay = delays.shift();
      const message = failed
        ? 'Submitted runs could not be loaded. Check your connection.'
        : delay ? 'This result is not visible yet.'
          : 'Run unavailable. Check numerical sharing or look for a newer checkpoint.';
      showStatus(message + (delay ? ' Checking again automatically…' : ' No need to rerun the evaluation.'), check);
      if (delay) retryTimer = setTimeout(check, delay * 1000);
    }
    async function check() {
      if (!active()) return;
      stopRetry();
      showStatus('Checking for this result…');
      const request = retryController = new AbortController();
      const timer = setTimeout(() => request.abort(), 10000);
      try {
        const data = await loadJSON(feed || root.dataset.src, request.signal);
        if (request !== retryController || !active()) return;
        if (!Array.isArray(data?.benchmarks) || data.submitted_runs_unavailable) {
          schedule(true);
          return;
        }
        D.submitted_runs_unavailable = false;
        const run = data.benchmarks.find(b => b?.id === id);
        if (!run) return schedule(false);
        if (!validRun(run)) {
          showStatus('This result has incomplete chart data. Check the local evaluation files.', check);
          return;
        }
        addRuns(data);
        selectFromHash(true);
      } catch {
        if (request === retryController) schedule(true);
      } finally { clearTimeout(timer); }
    }
    schedule(D.submitted_runs_unavailable);
  }
  function selectFromHash(initial) {
    stopRetry();
    var q = parseHash();
    if (q.i < 0 && location.hash.indexOf('#run-') === 0) {
      // Keep the picker usable for a pending or unavailable shared run.
      $('.chart-body').hidden = $('.side').hidden = true;
      if (!feedPending) picker.appendChild(placeholder);
      picker.value = '';
      showStatus(feedPending ? 'Loading submitted runs…' : D.submitted_runs_unavailable
        ? 'Submitted runs could not be loaded. Reload to retry or choose a benchmark.'
        : 'This submitted run is unavailable in this Explorer. Choose a benchmark.');
      waitForRun(q.id);
      return;
    }
    if (initial === true || $('.chart-body').hidden || q.i >= 0) {
      chooseBenchmark(q.i >= 0 ? q.i : 0, q.i >= 0 ? q.m : '2d', q);
    }
  }

  function loadJSON(url, signal) {
    return fetch(url, {credentials: 'omit', cache: 'no-store', signal: signal}).then(function (response) {
      if (!response.ok) throw new Error(response.status);
      return response.json();
    });
  }
  // A partial feed must not turn absent measurements into a free/fast option,
  // or prevent other submitted runs and bundled benchmarks from loading.
  function validRun(b) {
    return b && typeof b.id === 'string' && b.id.startsWith('run-') &&
      typeof b.name === 'string' && typeof b.group === 'string' && Number.isInteger(b.questions) &&
      b.questions > 0 && Array.isArray(b.roles) && b.roles.length && b.roles.every(r => typeof r === 'string') &&
      Array.isArray(b.models) && b.models.every(m => typeof m === 'string') &&
      Array.isArray(b.configs) && b.configs.length &&
      b.configs.every(c => Array.isArray(c) && Array.isArray(c[1]) && c[1].length === b.roles.length &&
        c[1].every(i => Number.isInteger(i) && i >= -1 && i < b.models.length) &&
        Number.isFinite(c[2]) && Number.isFinite(c[3]) && c[3] >= 0 &&
        (!b.latency || (Number.isFinite(c[4]) && c[4] >= 0)) &&
        (c[5] == null || (Number.isInteger(c[5]) && c[5] > 0 && c[5] <= b.questions))) &&
      Array.isArray(b.frontier) && b.frontier.length &&
      b.frontier.every(i => Number.isInteger(i) && i >= 0 && i < b.configs.length) &&
      (!(b.submission_id || b.results_kind === 'estimate') ||
        (Number.isInteger(b.evaluated_cells) && Number.isInteger(b.total_cells) && b.total_cells > 0));
  }
  let skippedRuns = false;
  function addRuns(runs) {
    var ids = new Set(D.benchmarks.map(function (b) { return b.id; }));
    var added = runs.benchmarks.filter(function (b) {
      if (!validRun(b)) { skippedRuns = true; return false; }
      if (ids.has(b.id)) return false;
      ids.add(b.id);
      return true;
    });
    if (added.length) {
      D.benchmarks = D.benchmarks.concat(added);
      populatePicker();
    }
  }

  function feedMessage() {
    if (D.submitted_runs_unavailable) return 'Submitted runs could not be loaded. Check your connection.';
    return skippedRuns ? 'Some submitted runs had incomplete data and were skipped.' : '';
  }
  var feed = root.dataset.runsSrc;
  var feedPending = Boolean(feed), controller = null, feedTimer = null;
  const embedded = document.getElementById('ao-measurements');
  Promise.resolve().then(() => embedded ? JSON.parse(embedded.textContent) : loadJSON(root.dataset.src)).then(function (data) {
    if (dead) return;
    D = data; populatePicker();
    // Runs loaded from a local file (frontiers-local.js) are added to the picker and selected.
    root.addEventListener('ao:add-run', function (e) {
      var run = e.detail;
      if (dead || !validRun(run)) return showStatus('This file has incomplete chart data.');
      addRuns({benchmarks: [run]});
      stopRetry();
      location.hash = slug(run.id);
    });
    root.dataset.ready = '1';
    root.dispatchEvent(new Event('ao:ready'));
    root.querySelectorAll('#viewbar button').forEach(function (btn) { btn.addEventListener('click', function () { setMode(btn.dataset.mode); }); });
    root.querySelectorAll('#sortbar button').forEach(function (btn) { btn.addEventListener('click', function () { setOrder(btn.dataset.sort); }); });
    root.style.setProperty('--explorer-header', headerHeight() + 'px');
    selectFromHash(true);
    var raf = 0;
    ro = new ResizeObserver(function () {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(function () {
        if (dead) return;
        root.style.setProperty('--explorer-header', headerHeight() + 'px');
        var plot = $('#plot'), w = Math.floor(plot.clientWidth);
        if (D && w > 0 && (Math.abs(w - lastW) > 1 ||
            (mode === '3d' && Math.abs(plot.clientHeight - lastPlotHeight) > 1))) renderPanels();
      });
    });
    ro.observe($('#plot'));
    if (siteHeader) ro.observe(siteHeader);
    // Keep Material's floating Back to top button off the chart and its controls.
    if (document.querySelector('.md-top')) {
      stageObserver = new IntersectionObserver(entries => {
        if (!dead) root.classList.toggle('stage-visible', entries[0].isIntersecting);
      });
      stageObserver.observe($('.stage'));
    }
    onHash = selectFromHash;
    window.addEventListener('hashchange', onHash);
    if (feed) {
      controller = new AbortController();
      feedTimer = setTimeout(function () { controller.abort(); }, 15000);
      loadJSON(feed, controller.signal).then(function (runs) {
        if (dead) return;
        if (!runs || !Array.isArray(runs.benchmarks)) throw new Error('Invalid Explorer feed');
        addRuns(runs);
      }).catch(function () {
        if (!dead) D.submitted_runs_unavailable = true;
      }).finally(function () {
        clearTimeout(feedTimer);
        if (dead) return;
        feedPending = false;
        if ($('.chart-body').hidden) selectFromHash(false);
        else if (feedMessage()) showStatus(feedMessage());
      });
    }
  }).catch(function () {
    picker.disabled = true;
    picker.replaceChildren(h('option', null, 'Could not load the data'));
    showStatus('The benchmark data could not be loaded. Check your connection.', () => location.reload());
  });
    return function () {
      dead = true;
      stopRetry();
      clearTimeout(feedTimer);
      if (controller) controller.abort();
      if (ro) ro.disconnect();
      if (stageObserver) stageObserver.disconnect();
      root.classList.remove("stage-visible");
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
