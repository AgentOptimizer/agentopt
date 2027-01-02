/* "Open your own results" for the Pareto Explorer.
   Reads a local submission file (schema 1.0 or 1.1) in the browser and hands the computed run to the
   Explorer through an 'ao:add-run' event on #fr-app. Nothing is uploaded: the file never leaves this page. */
(function () {
  'use strict';
  var MAX_BYTES = 150 * 1024 * 1024;
  var counter = 0;

  function fail(message) { var e = new Error(message); e.friendly = true; return e; }
  function isObject(v) { return v !== null && typeof v === 'object' && !Array.isArray(v); }
  function finite(v) { return typeof v === 'number' && isFinite(v); }
  function mean(values) {
    var total = 0;
    for (var i = 0; i < values.length; i++) total += values[i];
    return total / values.length;
  }

  // Same frontier rule as the hosted Explorer (src/agentopt/submission_projection.py).
  function finish(configs, doc, extra) {
    configs.sort(function (a, b) { return (a[3] - b[3]) || (b[2] - a[2]) || (a[0] - b[0]); });
    var frontier = [];
    configs.forEach(function (c, i) {
      var last = frontier.length ? configs[frontier[frontier.length - 1]] : null;
      if (!last || c[2] > last[2] || (c[2] === last[2] && c[3] === last[3])) frontier.push(i);
    });
    var bench = doc.benchmark;
    var run = {
      id: 'run-local-' + (++counter), name: String(bench.name || 'Your results'), group: 'Loaded from your file',
      metric: bench.metric || 'Mean score', roles: bench.roles, models: extra.models, configs: configs,
      questions: bench.num_questions, frontier: frontier, latency: true,
      evaluated_cells: doc.run.evaluated_cells, results_kind: doc.run.results_kind,
      total_cells: extra.totalCells
    };
    if (extra.latencyMetric) run.latency_metric = extra.latencyMetric;
    return run;
  }

  function checkCommon(doc) {
    if (!isObject(doc) || !isObject(doc.benchmark) || !isObject(doc.run) || !Array.isArray(doc.numerical_results)) {
      throw fail('This does not look like an AgentOpt submission file. Use the submission.json that AgentOpt saved for your run.');
    }
    if (!isObject(doc.consent) || doc.consent.numerical_results !== true) {
      throw fail('This file has no numerical results, so there is nothing to plot. Run again with numerical results saved.');
    }
    var bench = doc.benchmark;
    if (!Array.isArray(bench.roles) || !bench.roles.length || !bench.roles.every(function (r) { return typeof r === 'string'; }) ||
        !Number.isInteger(bench.num_questions) || bench.num_questions < 1) {
      throw fail('The benchmark section of this file is incomplete (roles or number of questions).');
    }
    if (!isObject(doc.run) || !Number.isInteger(doc.run.evaluated_cells) || doc.run.evaluated_cells < 0) {
      throw fail('The run section of this file is incomplete.');
    }
  }

  function modelIndexer() {
    var indices = new Map();
    return {
      index: function (model) {
        if (model == null) return -1;
        if (!indices.has(model)) indices.set(model, indices.size);
        return indices.get(model);
      },
      list: function () { return Array.from(indices.keys()); }
    };
  }

  // Version 1.1: a sparse matrix of observed cells.
  function fromMatrix(doc) {
    var bench = doc.benchmark, roles = bench.roles, matrix = doc.matrix;
    if (!isObject(matrix) || !Array.isArray(matrix.configurations)) throw fail('The evaluation matrix in this file is incomplete.');
    var sparse = doc.run.results_kind === 'estimate';
    var ids = new Map();
    matrix.configurations.forEach(function (item) {
      ids.set(JSON.stringify(roles.map(function (r) { return item.roles && item.roles[r] != null ? item.roles[r] : null; })), item.id);
    });
    var models = modelIndexer(), configs = [], seen = new Set();
    doc.numerical_results.forEach(function (row) {
      var assignment = roles.map(function (r) { return row.config && row.config[r] != null ? row.config[r] : null; });
      var key = JSON.stringify(assignment);
      var points = Array.isArray(row.datapoints) ? row.datapoints : [];
      if (seen.has(key) || !ids.has(key)) throw fail('A model assignment in this file is repeated or missing from the matrix.');
      if (!sparse && points.length !== bench.num_questions) throw fail('A full run must cover every question for each assignment. This file is incomplete.');
      seen.add(key);
      if (!points.length) return;
      points.forEach(function (p) {
        if (p.deployment_cost_usd == null) throw fail('Some cells in this file have an unknown cost, so the chart cannot compare them.');
        if (!finite(p.score) || !finite(p.deployment_cost_usd) || p.deployment_cost_usd < 0 ||
            !finite(p.latency_seconds) || p.latency_seconds < 0) throw fail('A measurement in this file is not a valid number.');
      });
      configs.push([
        ids.get(key), assignment.map(models.index),
        mean(points.map(function (p) { return p.score; })),
        mean(points.map(function (p) { return p.deployment_cost_usd; })) * 1000,
        mean(points.map(function (p) { return p.latency_seconds; })),
        points.length
      ]);
    });
    if (!configs.length || (!sparse && seen.size !== ids.size)) throw fail('This file does not contain a complete set of measurements.');
    return finish(configs, doc, {
      models: models.list(), totalCells: bench.num_questions * ids.size,
      latencyMetric: matrix.latency_metric
    });
  }

  // Version 1.0: one summary row per assignment.
  function fromSummary(doc) {
    var bench = doc.benchmark, roles = bench.roles;
    var models = modelIndexer(), configs = [];
    doc.numerical_results.forEach(function (row, i) {
      var cost = row.cost_usd_per_sample;
      if (cost == null) throw fail('Some assignments in this file have an unknown cost, so the chart cannot compare them.');
      if (!finite(row.accuracy) || !finite(cost) || cost < 0 || !finite(row.latency_seconds) || row.latency_seconds < 0 ||
          !Number.isInteger(row.num_samples) || row.num_samples < 1 || row.num_samples > bench.num_questions || !isObject(row.config)) {
        throw fail('A row in this file has a missing or invalid measurement.');
      }
      configs.push([
        i, roles.map(function (r) { return models.index(row.config[r]); }),
        row.accuracy, cost * 1000, row.latency_seconds, row.num_samples
      ]);
    });
    if (!configs.length) throw fail('This file does not contain any results.');
    var total = Number.isInteger(doc.run.total_configurations) ? doc.run.total_configurations : configs.length;
    return finish(configs, doc, { models: models.list(), totalCells: bench.num_questions * Math.max(total, configs.length) });
  }

  function convert(doc) {
    checkCommon(doc);
    if (doc.schema_version === '1.1') return fromMatrix(doc);
    if (doc.schema_version === '1.0') return fromSummary(doc);
    throw fail('This file uses schema version ' + String(doc.schema_version) + ', which this page cannot read. It supports versions 1.0 and 1.1.');
  }
  window.aoConvertSubmission = convert;

  function bind() {
    var zone = document.getElementById('fr-local');
    if (!zone || zone.dataset.bound) return;
    zone.dataset.bound = '1';
    var input = zone.querySelector('input[type=file]');
    var message = zone.querySelector('.fr-local-msg');
    var app = function () { return document.getElementById('fr-app'); };

    function say(text, isError) {
      message.textContent = text;
      message.classList.toggle('is-error', !!isError);
    }
    function deliver(run, fileName) {
      var root = app();
      if (!root) return say('The Explorer is not on this page.', true);
      var send = function () {
        root.dispatchEvent(new CustomEvent('ao:add-run', { detail: run }));
        say('Showing ' + fileName + '. It stays in this browser tab; reload the page to clear it.');
      };
      if (root.dataset.ready) send();
      else { say('Waiting for the Explorer to load…'); root.addEventListener('ao:ready', send, { once: true }); }
    }
    function handle(file) {
      if (!file) return;
      if (file.size > MAX_BYTES) return say('This file is larger than 150 MB. Use the numbers-only submission file instead.', true);
      say('Reading ' + file.name + '…');
      file.text().then(function (text) {
        var doc;
        try { doc = JSON.parse(text); } catch (e) { throw fail('This file is not valid JSON.'); }
        var run = convert(doc);
        run.name += ' · ' + file.name; // tell several loaded files apart in the picker
        deliver(run, file.name);
      }).catch(function (e) {
        say(e && e.friendly ? e.message : 'The file could not be read.', true);
      });
      input.value = '';
    }
    input.addEventListener('change', function () { handle(input.files[0]); });
    ['dragenter', 'dragover'].forEach(function (t) {
      zone.addEventListener(t, function (e) { e.preventDefault(); zone.classList.add('is-over'); });
    });
    ['dragleave', 'drop'].forEach(function (t) {
      zone.addEventListener(t, function (e) { e.preventDefault(); zone.classList.remove('is-over'); });
    });
    zone.addEventListener('drop', function (e) { handle(e.dataTransfer && e.dataTransfer.files[0]); });
  }

  if (window.document$ && window.document$.subscribe) window.document$.subscribe(bind);
  else if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', bind);
  else bind();
})();
