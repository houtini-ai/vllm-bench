// vllm-bench results explorer. Plain JS, no build step, no network beyond our own JSON.
// A results.csv the viewer loads is read with FileReader and never leaves the browser.
(function () {
  'use strict';

  var NS = 'http://www.w3.org/2000/svg';
  var state = {
    ours: null,        // our September data (JSON)
    models: [],        // what the four main charts show
    failed: [],
    longName: '16k',
    user: false,
    ctx: 'short',
    sort: 'desc',
    gpus: 'all',
    filter: ''
  };
  var $ = function (id) { return document.getElementById(id); };

  // ------------------------------------------------------------ helpers

  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }
  function fmt(v) {
    if (v == null || isNaN(v)) return '';
    if (v >= 1) return v.toLocaleString('en-GB', { minimumFractionDigits: 1, maximumFractionDigits: 1 });
    return v.toFixed(2);
  }
  function niceTicks(max, target) {
    target = target || 5;
    if (!(max > 0)) return [0, 1];
    var raw = max / target, mag = Math.pow(10, Math.floor(Math.log10(raw)));
    var steps = [1, 2, 2.5, 5, 10], step = mag;
    for (var i = 0; i < steps.length; i++) { if (steps[i] * mag >= raw) { step = steps[i] * mag; break; } }
    var top = Math.ceil(max / step) * step, out = [];
    for (var v = 0; v <= top + step / 2; v += step) out.push(Math.round(v * 1e6) / 1e6);
    return out;
  }
  function textW(s, size) { return String(s).length * (size || 12) * 0.56; }
  function frac(v) {
    var m = /^\s*(\d+)\s*\/\s*(\d+)\s*$/.exec(v || '');
    return m && +m[2] > 0 ? [+m[1], +m[2]] : null;
  }
  function num(v) {
    if (v == null || String(v).trim() === '') return null;
    var n = Number(v);
    return isNaN(n) ? null : n;
  }
  function widthOf(el) { return Math.max(300, Math.floor(el.getBoundingClientRect().width)); }

  function svgOpen(w, h, label) {
    return '<svg xmlns="' + NS + '" viewBox="0 0 ' + w + ' ' + h + '" width="' + w + '" height="' + h +
      '" role="img" aria-label="' + esc(label) + '"><defs>' +
      '<linearGradient id="g-' + label.length + '" x1="0" x2="1"><stop offset="0" stop-color="#10b981"/>' +
      '<stop offset="1" stop-color="#84cc16"/></linearGradient>' +
      '<pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">' +
      '<line x1="0" y1="0" x2="0" y2="6" stroke="#0f0f14" stroke-width="2.4" stroke-opacity="0.75"/></pattern></defs>';
  }

  // ------------------------------------------------------------ horizontal bars
  // rows: {label, tag, v, v2, tick, whisk:[lo,hi], note}. v2 makes a paired row
  // (v pale on top, v2 green below). Wide screens put the label left of the bar;
  // narrow ones put it above, so text stays a real, readable size on a phone.
  function hbar(el, rows, opt) {
    if (!rows.length) { el.innerHTML = '<p class="empty">' + esc(opt.empty || 'No rows to show.') + '</p>'; return; }
    var w = widthOf(el), paired = rows.some(function (r) { return r.v2 != null; });
    var stacked = w < 600;
    var labelW = stacked ? 0 : Math.min(250, Math.max.apply(null, rows.map(function (r) { return textW(r.label); })) + 16);
    var valueRoom = stacked ? Math.min(opt.valueRoom || 120, 130) : (opt.valueRoom || 120);
    var x0 = stacked ? 4 : labelW + 8, x1 = w - valueRoom;
    var barH = paired ? 10 : 14, labelH = stacked ? 18 : 0;
    var rowH = labelH + (paired ? 26 : 24);
    var top = 6, h = top + rows.length * rowH + 40;
    var max = 0;
    rows.forEach(function (r) {
      max = Math.max(max, r.v || 0, r.v2 || 0, r.tick || 0, r.whisk ? r.whisk[1] : 0);
    });
    var ticks = niceTicks(max), sx = function (v) { return x0 + (x1 - x0) * v / ticks[ticks.length - 1]; };
    var gid = 'g-' + opt.title.length;
    var s = svgOpen(w, h, opt.title);
    ticks.forEach(function (t) {
      s += '<line class="' + (t === 0 ? 'zero' : 'grid') + '" x1="' + sx(t) + '" x2="' + sx(t) + '" y1="' + top +
        '" y2="' + (h - 34) + '"/>';
      s += '<text class="muted" x="' + sx(t) + '" y="' + (h - 18) + '" text-anchor="middle">' +
        t.toLocaleString('en-GB') + '</text>';
    });
    s += '<text class="muted" x="' + x1 + '" y="' + (h - 2) + '" text-anchor="end">' + esc(opt.axis) + '</text>';
    rows.forEach(function (r, i) {
      var y = top + i * rowH, by = y + labelH + (paired ? 3 : 5);
      var labelY = stacked ? y + 13 : by + (paired ? 13 : 11);
      s += '<text x="' + (stacked ? x0 : labelW) + '" y="' + labelY + '" text-anchor="' + (stacked ? 'start' : 'end') +
        '">' + esc(r.label) + (stacked && r.tag ? '<tspan class="muted" dx="6">' + esc(r.tag) + '</tspan>' : '') + '</text>';
      if (paired) {
        [[r.v, '#d4d4d8', 0], [r.v2, 'url(#' + gid + ')', 1]].forEach(function (b) {
          if (b[0] == null) return;
          var yy = by + b[2] * (barH + 1);
          s += '<rect class="bar" x="' + x0 + '" y="' + yy + '" width="' + Math.max(0, sx(b[0]) - x0) + '" height="' +
            barH + '" fill="' + b[1] + '"/>';
          s += '<text class="' + (b[2] ? '' : 'muted') + '" x="' + (sx(b[0]) + 6) + '" y="' + (yy + 9) + '">' +
            fmt(b[0]) + (b[2] && r.note ? '<tspan class="muted" dx="8">' + esc(r.note) + '</tspan>' : '') + '</text>';
        });
        return;
      }
      var bw = Math.max(0, sx(r.v) - x0);
      s += '<rect class="bar" x="' + x0 + '" y="' + by + '" width="' + bw + '" height="' + barH + '" fill="url(#' + gid + ')"/>';
      if (r.hatch) s += '<rect x="' + x0 + '" y="' + by + '" width="' + bw + '" height="' + barH + '" fill="url(#hatch)"/>';
      var end = sx(r.v);
      if (r.whisk) {
        var a = sx(r.whisk[0]), b = sx(r.whisk[1]), m = by + barH / 2;
        s += '<g stroke="#f4f4f5" stroke-width="1.5"><line x1="' + a + '" x2="' + b + '" y1="' + m + '" y2="' + m + '"/>' +
          '<line x1="' + a + '" x2="' + a + '" y1="' + (m - 5) + '" y2="' + (m + 5) + '"/>' +
          '<line x1="' + b + '" x2="' + b + '" y1="' + (m - 5) + '" y2="' + (m + 5) + '"/></g>';
        end = Math.max(end, b);
      }
      var tail = [];
      if (!stacked && r.tag) tail.push(r.tag);
      if (r.note) tail.push(r.note);
      s += '<text x="' + (end + 8) + '" y="' + (by + 11) + '">' + fmt(r.v) +
        (tail.length ? '<tspan class="muted" dx="8">' + esc(tail.join(', ')) + '</tspan>' : '') + '</text>';
    });
    el.innerHTML = s + '</svg>';
  }

  // ------------------------------------------------------------ scatter

  var tip = null;
  function showTip(target, html) {
    var r = target.getBoundingClientRect();
    tip.innerHTML = html;
    tip.hidden = false;
    var x = r.left + r.width / 2 + window.scrollX + 12, y = r.top + window.scrollY - 8;
    var tw = tip.offsetWidth;
    if (x + tw > window.scrollX + document.documentElement.clientWidth - 8) x = r.left + window.scrollX - tw - 12;
    tip.style.left = Math.max(8, x) + 'px';
    tip.style.top = y + 'px';
  }
  function hideTip() { tip.hidden = true; }

  function scatter(el, models) {
    var pts = models.filter(function (m) { return m.tool && m.decode.short != null; });
    if (!pts.length) { el.innerHTML = '<p class="empty">No tool_eval scores in this data, so there is nothing to plot.</p>'; return; }
    var w = widthOf(el), h = Math.round(Math.min(520, Math.max(340, w * 0.62)));
    var x0 = 48, x1 = w - 16, y0 = 14, y1 = h - 40;
    var xt = niceTicks(Math.max.apply(null, pts.map(function (m) { return m.decode.short; })));
    var sx = function (v) { return x0 + (x1 - x0) * v / xt[xt.length - 1]; };
    var sy = function (p) { return y1 - (y1 - y0) * p / 100; };
    var s = svgOpen(w, h, 'Decode speed against tool-eval pass rate');
    [0, 20, 40, 60, 80, 100].forEach(function (p) {
      s += '<line class="' + (p === 0 ? 'zero' : 'grid') + '" x1="' + x0 + '" x2="' + x1 + '" y1="' + sy(p) + '" y2="' + sy(p) + '"/>';
      s += '<text class="muted" x="' + (x0 - 6) + '" y="' + (sy(p) + 4) + '" text-anchor="end">' + p + '%</text>';
    });
    xt.forEach(function (t) {
      s += '<line class="' + (t === 0 ? 'zero' : 'grid') + '" x1="' + sx(t) + '" x2="' + sx(t) + '" y1="' + y0 + '" y2="' + y1 + '"/>';
      s += '<text class="muted" x="' + sx(t) + '" y="' + (y1 + 16) + '" text-anchor="middle">' + t.toLocaleString('en-GB') + '</text>';
    });
    s += '<text class="muted" x="' + x1 + '" y="' + (h - 4) + '" text-anchor="end">decode tok/s, short prompt</text>';
    // Isolated points get a direct label; points in a cluster rely on hover and focus.
    var xy = pts.map(function (m) { return [sx(m.decode.short), sy(100 * m.tool[0] / m.tool[1])]; });
    var boxes = [];
    xy.forEach(function (a, i) {
      var alone = xy.every(function (b, j) { return i === j || Math.abs(a[0] - b[0]) > 60 || Math.abs(a[1] - b[1]) > 24; });
      if (!alone) return;
      var lw = textW(pts[i].label, 11), right = a[0] + 9 + lw < x1;
      var bx = right ? a[0] + 9 : a[0] - 9 - lw, box = [bx, a[1] - 8, bx + lw, a[1] + 6];
      var clash = boxes.some(function (b) { return box[0] < b[2] && box[2] > b[0] && box[1] < b[3] && box[3] > b[1]; }) ||
        xy.some(function (b, j) { return j !== i && b[0] > box[0] - 6 && b[0] < box[2] + 6 && b[1] > box[1] - 6 && b[1] < box[3] + 6; });
      if (clash) return;
      boxes.push(box);
      s += '<text class="muted" aria-hidden="true" x="' + (right ? a[0] + 9 : a[0] - 9) + '" y="' + (a[1] + 4) +
        '" text-anchor="' + (right ? 'start' : 'end') + '">' + esc(pts[i].label) + '</text>';
    });
    pts.forEach(function (m) {
      var x = sx(m.decode.short), p = 100 * m.tool[0] / m.tool[1], y = sy(p);
      var aria = m.label + ': ' + fmt(m.decode.short) + ' tok/s, tool-eval ' + m.tool[0] + ' of ' + m.tool[1] +
        (m.cards > 1 ? ', ' + m.cards + ' GPUs' : '');
      s += '<g class="pt" tabindex="0" role="img" aria-label="' + esc(aria) + '" data-tip="' + esc(m.label) + '|' +
        esc(fmt(m.decode.short) + ' tok/s, ' + m.tool[0] + '/' + m.tool[1] + ' tool-eval' + (m.cards > 1 ? ', ' + m.cards + ' GPUs' : '')) + '">';
      s += '<circle cx="' + x + '" cy="' + y + '" r="11" fill="transparent"/>';
      s += m.cards > 1
        ? '<rect class="ring" x="' + (x - 5) + '" y="' + (y - 5) + '" width="10" height="10" fill="#0f0f14" stroke="#f4f4f5" stroke-width="2"/>'
        : '<circle class="ring" cx="' + x + '" cy="' + y + '" r="5.5" fill="#84cc16" stroke="#0f0f14" stroke-width="1.5"/>';
      s += '</g>';
    });
    el.innerHTML = s + '</svg>';
    el.querySelectorAll('.pt').forEach(function (g) {
      var parts = g.getAttribute('data-tip').split('|');
      var html = '<b>' + esc(parts[0]) + '</b>' + esc(parts[1]);
      var on = function () { showTip(g, html); };
      g.addEventListener('mouseenter', on);
      g.addEventListener('focus', on);
      g.addEventListener('mouseleave', hideTip);
      g.addEventListener('blur', hideTip);
    });
    var skipped = models.length - pts.length;
    $('scatter-foot').textContent = skipped ? skipped + ' model' + (skipped === 1 ? '' : 's') +
      ' without a tool-eval score (n/a means launched without a tool parser, which is not a score of zero).' : '';
  }

  // ------------------------------------------------------------ the charts

  function tag(m) { return m.cards > 1 ? m.cards + ' GPUs' : ''; }

  function renderRank() {
    var ctx = state.ctx, q = state.filter.toLowerCase();
    var rows = state.models.filter(function (m) {
      if (m.decode[ctx] == null) return false;
      if (state.gpus === '1' && m.cards !== 1) return false;
      if (state.gpus === '2' && m.cards < 2) return false;
      return !q || (m.label + ' ' + (m.quant || '')).toLowerCase().indexOf(q) !== -1;
    });
    rows.sort(function (a, b) {
      if (state.sort === 'name') return a.label.localeCompare(b.label);
      return state.sort === 'asc' ? a.decode[ctx] - b.decode[ctx] : b.decode[ctx] - a.decode[ctx];
    });
    hbar($('rank'), rows.map(function (m) {
      var runs = ctx === 'short' && m.runsShort && m.runsShort.length > 1 ? m.runsShort : null;
      return {
        label: m.label, tag: tag(m), v: m.decode[ctx], hatch: m.cards > 1,
        whisk: runs ? [Math.min.apply(null, runs), Math.max.apply(null, runs)] : null,
        note: runs ? 'runs ' + runs.map(fmt).join(' / ') : (m.spread != null ? 'spread ' + m.spread + '%' : '')
      };
    }), { title: 'Decode speed ranking', axis: 'decode tok/s', valueRoom: 190,
      empty: 'No models match the filter.' });
    var foot = [];
    if (state.failed.length) {
      foot.push('Not charted: ' + state.failed.map(function (f) { return f.label + ' (' + f.error + ')'; }).join('; ') + '.');
    }
    foot.push('Spread is (highest minus lowest) divided by the median, across runs, worst context.');
    $('rank-foot').textContent = foot.join(' ');
  }

  function renderConc() {
    var rows = state.models.filter(function (m) { return m.conc != null; })
      .sort(function (a, b) { return b.conc - a.conc; });
    hbar($('conc'), rows.map(function (m) {
      return { label: m.label + (m.cards > 1 ? ' (' + m.cards + ' GPUs)' : ''), v: m.decode.short, v2: m.conc };
    }), { title: 'One request against four at once', axis: 'output tok/s', empty: 'No concurrency column in this data.' });
  }

  function renderWatt() {
    var rows = state.models.filter(function (m) { return m.watts && m.decode.short != null; })
      .map(function (m) { return { m: m, v: m.decode.short / m.watts }; })
      .sort(function (a, b) { return b.v - a.v; });
    hbar($('watt'), rows.map(function (r) {
      return { label: r.m.label, tag: tag(r.m), v: r.v, hatch: r.m.cards > 1, note: Math.round(r.m.watts) + ' W' };
    }), { title: 'Decode tokens per watt', axis: 'tok/s per watt', valueRoom: 170, empty: 'No power column in this data.' });
  }

  function findOurs(label) {
    return state.ours.models.filter(function (m) { return m.label === label; })[0];
  }

  function renderStudies() {
    var hasStudies = !!(state.ours.ladder && state.ours.layout);
    var ls = $('sec-ladder'), ly = $('sec-layout');
    if (ls) ls.hidden = !hasStudies;
    if (ly) ly.hidden = !hasStudies;
    if (!hasStudies) return;   // a focused dataset (e.g. the coding bake-off) has no quant ladder / card layout
    var has = function (st) { return !!findOurs(st.label); };
    hbar($('ladder'), state.ours.ladder.steps.filter(has).map(function (st) {
      var m = findOurs(st.label);
      return { label: st.step, v: m.decode.short, note: m.spread != null ? 'spread ' + m.spread + '%' : '' };
    }), { title: 'Qwen3.6-27B quantisation ladder', axis: 'decode tok/s', valueRoom: 150 });
    hbar($('layout'), state.ours.layout.steps.filter(has).map(function (st) {
      var m = findOurs(st.label);
      return { label: st.step, v: m.decode.short, v2: m.conc, note: 'cold 16k TTFT ' + m.ttft16k.toFixed(1) + ' s' };
    }), { title: 'Qwen3.8-27B card layout', axis: 'output tok/s', valueRoom: 200 });
    document.querySelectorAll('.ours').forEach(function (e) { e.hidden = !state.user; });
  }

  function renderTable() {
    var cols = [['Model', function (m) { return m.label; }], ['Quant', function (m) { return m.quant || ''; }],
      ['GPUs', function (m) { return m.cards; }],
      ['Decode short', function (m) { return fmt(m.decode.short); }],
      ['Decode ' + state.longName, function (m) { return fmt(m.decode.long); }],
      ['4 at once', function (m) { return fmt(m.conc); }],
      ['Cold 16k TTFT s', function (m) { return m.ttft16k != null ? m.ttft16k.toFixed(2) : ''; }],
      ['W', function (m) { return m.watts != null ? Math.round(m.watts) : ''; }],
      ['Spread %', function (m) { return m.spread != null ? m.spread : ''; }],
      ['Extraction', function (m) { return m.extraction ? m.extraction.join('/') : ''; }],
      ['Coding', function (m) { return m.coding ? m.coding.join('/') : ''; }],
      ['Code accuracy', function (m) { return m.probe ? m.probe.join('/') : 'n/a'; }],
      ['Tool-eval', function (m) { return m.tool ? m.tool.join('/') : (m.toolNote || ''); }]];
    var h = '<table><caption class="sr-only">All figures</caption><thead><tr>' +
      cols.map(function (c) { return '<th scope="col">' + esc(c[0]) + '</th>'; }).join('') + '</tr></thead><tbody>';
    state.models.slice().sort(function (a, b) { return (b.decode.short || 0) - (a.decode.short || 0); })
      .forEach(function (m) {
        h += '<tr>' + cols.map(function (c) { return '<td>' + esc(c[1](m)) + '</td>'; }).join('') + '</tr>';
      });
    $('table').innerHTML = h + '</tbody></table>';
  }

  function renderAll() {
    $('ctx-long-label').textContent = state.longName;
    renderRank();
    scatter($('scatter'), state.models);
    renderConc();
    renderWatt();
    renderStudies();
    renderTable();
  }

  // ------------------------------------------------------------ CSV (bench.py results.csv)

  function parseCSV(text) {
    var rows = [], row = [], field = '', q = false;
    text = text.replace(/^﻿/, '');
    for (var i = 0; i < text.length; i++) {
      var c = text[i];
      if (q) {
        if (c === '"') { if (text[i + 1] === '"') { field += '"'; i++; } else q = false; }
        else field += c;
      } else if (c === '"') q = true;
      else if (c === ',') { row.push(field); field = ''; }
      else if (c === '\n' || c === '\r') {
        if (c === '\r' && text[i + 1] === '\n') i++;
        row.push(field); field = '';
        if (row.length > 1 || row[0] !== '') rows.push(row);
        row = [];
      } else field += c;
    }
    if (field !== '' || row.length) { row.push(field); rows.push(row); }
    if (!rows.length) return [];
    var head = rows[0].map(function (h) { return h.trim(); });
    return rows.slice(1).map(function (r) {
      var o = {};
      head.forEach(function (h, j) { o[h] = r[j] != null ? r[j].trim() : ''; });
      return o;
    });
  }

  function ctxTokens(col) {
    var raw = col.slice('decode_ctx'.length);
    return /k$/.test(raw) ? parseFloat(raw) * 1024 : (isNaN(+raw) ? 1e9 : +raw);
  }

  function fromCSV(recs) {
    if (!recs.length) throw new Error('The file has no data rows.');
    var cols = Object.keys(recs[0]);
    var dec = cols.filter(function (c) { return c.indexOf('decode_ctx') === 0; })
      .sort(function (a, b) { return ctxTokens(a) - ctxTokens(b); });
    if (!dec.length) throw new Error('No decode_ctx columns found. Is this a results.csv from bench.py?');
    var shortC = dec[0], longC = dec.length > 1 ? dec[dec.length - 1] : null;
    var concC = cols.filter(function (c) { return /^conc\d+_agg$/.test(c); }).sort()[0];
    var models = [], failed = [];
    recs.forEach(function (r) {
      var label = r.label || r.preset || r.model || '?';
      var short = num(r[shortC]);
      if (short == null) { failed.push({ label: label, error: r.error || 'no decode figure' }); return; }
      var cards = (r.gpus || '').split(',').filter(function (g) { return g.trim(); }).length || 1;
      var tool = frac(r.tool_eval);
      models.push({
        label: label, quant: r.quant || '', cards: cards,
        decode: { short: short, long: longC ? num(r[longC]) : null },
        conc: concC ? num(r[concC]) : null, ttft16k: num(r.ttft_16k_s), watts: num(r.power_w_median),
        spread: num(r.spread_pct), extraction: frac(r.extraction), coding: frac(r.coding), tool: tool,
        toolNote: !tool && /^n\/a/i.test(r.tool_eval || '') ? 'n/a' : null
      });
    });
    if (!models.length) throw new Error('No rows with a decode figure.');
    var longTok = longC ? ctxTokens(longC) : 0;
    return { models: models, failed: failed,
      longName: longC ? (longTok % 1024 === 0 ? longTok / 1024 + 'k' : String(longTok)) : 'long' };
  }

  function useOurs() {
    state.models = state.ours.models;
    state.failed = state.ours.failed || [];
    state.longName = state.ours.contexts.long;
    state.user = false;
    $('reset').hidden = true;
    $('status').textContent = '';
    $('status').className = 'status';
    renderAll();
  }

  function loadFile(file) {
    var reader = new FileReader();
    reader.onload = function () {
      try {
        var d = fromCSV(parseCSV(String(reader.result)));
        state.models = d.models;
        state.failed = d.failed;
        state.longName = d.longName;
        state.user = true;
        $('reset').hidden = false;
        $('status').className = 'status';
        $('status').textContent = 'Showing ' + file.name + ': ' + d.models.length + ' model' +
          (d.models.length === 1 ? '' : 's') + (d.failed.length ? ', ' + d.failed.length + ' without a decode figure' : '') +
          '. The two study panels at the bottom still show our data.';
        renderAll();
      } catch (e) {
        $('status').className = 'status error';
        $('status').textContent = 'Could not read ' + file.name + ': ' + e.message;
      }
    };
    reader.onerror = function () {
      $('status').className = 'status error';
      $('status').textContent = 'Could not read the file.';
    };
    reader.readAsText(file);
  }

  // ------------------------------------------------------------ wiring

  function applyDataset(data) {
    state.ours = data;
    var meta = $('meta');
    if (meta) {
      meta.innerHTML = esc(data.hardware || '') + (data.engine ? ', ' + esc(data.engine) : '') +
        (data.date ? ', ' + esc(data.date) : '') + ', ' + (data.runs || 3) + ' runs per figure (medians). ' +
        '<a href="https://houtini.com/articles/how-to-benchmark-vllm/">Full write-up</a> &middot; ' +
        '<a href="https://github.com/houtini-ai/vllm-bench">The repo</a>';
    }
    useOurs();
  }

  function loadDataset(name) {
    $('status').className = 'status';
    $('status').textContent = 'Loading…';
    fetch('data/' + name)
      .then(function (r) { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
      .then(applyDataset)
      .catch(function (e) {
        $('status').className = 'status error';
        $('status').textContent = 'Could not load ' + name + ' (' + e.message + '). You can still load your own results.csv.';
        state.ours = { models: [], failed: [], contexts: { long: '16k' } };
        renderAll();
      });
  }

  function wire() {
    tip = $('tip');
    document.querySelectorAll('input[name="ctx"]').forEach(function (r) {
      r.addEventListener('change', function () { state.ctx = r.value; renderRank(); });
    });
    $('sort').addEventListener('change', function (e) { state.sort = e.target.value; renderRank(); });
    $('gpus').addEventListener('change', function (e) { state.gpus = e.target.value; renderRank(); });
    $('filter').addEventListener('input', function (e) { state.filter = e.target.value; renderRank(); });
    $('csv').addEventListener('change', function (e) { if (e.target.files[0]) loadFile(e.target.files[0]); });
    $('reset').addEventListener('click', function () { $('csv').value = ''; useOurs(); });
    var ds = $('dataset');
    if (ds) ds.addEventListener('change', function (e) { loadDataset(e.target.value); });
    var last = 0, timer = null;
    window.addEventListener('resize', function () {
      var w = document.documentElement.clientWidth;
      if (w === last) return;
      last = w;
      clearTimeout(timer);
      timer = setTimeout(renderAll, 120);
    });
  }

  wire();
  loadDataset($('dataset') ? $('dataset').value : 'sweep-2026-09.json');
})();
