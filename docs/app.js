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
    filter: '',
    tfilter: '',                         // the dense table's own filter
    tsort: { key: 'decode.short', dir: 'desc' }
  };
  var $ = function (id) { return document.getElementById(id); };

  // Live theme palette — read the CSS custom properties so SVG charts match the
  // active (dark/light) theme. Called at render time.
  function pal() {
    var s = getComputedStyle(document.documentElement);
    var g = function (n, d) { var v = s.getPropertyValue(n).trim(); return v || d; };
    return {
      bg: g('--bg', '#0B0D10'), text: g('--text', '#E8EDF4'), muted: g('--muted', '#8B95A5'),
      pale: g('--pale', '#9aa4b2'), accent: g('--accent', '#38BDF8'),
      gradA: g('--grad-a', '#34D399'), gradB: g('--grad-b', '#38BDF8')
    };
  }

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
    var P = pal();
    return '<svg xmlns="' + NS + '" viewBox="0 0 ' + w + ' ' + h + '" width="' + w + '" height="' + h +
      '" role="img" aria-label="' + esc(label) + '"><defs>' +
      '<linearGradient id="g-' + label.length + '" x1="0" x2="1"><stop offset="0" stop-color="' + P.gradA + '"/>' +
      '<stop offset="1" stop-color="' + P.gradB + '"/></linearGradient>' +
      '<pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">' +
      '<line x1="0" y1="0" x2="0" y2="6" stroke="' + P.bg + '" stroke-width="2.4" stroke-opacity="0.75"/></pattern></defs>';
  }

  // ------------------------------------------------------------ horizontal bars
  // rows: {label, tag, v, v2, tick, whisk:[lo,hi], note}. v2 makes a paired row
  // (v pale on top, v2 green below). Wide screens put the label left of the bar;
  // narrow ones put it above, so text stays a real, readable size on a phone.
  function hbar(el, rows, opt) {
    if (!rows.length) { el.innerHTML = '<p class="empty">' + esc(opt.empty || 'No rows to show.') + '</p>'; return; }
    var P = pal();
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
        [[r.v, P.pale, 0], [r.v2, 'url(#' + gid + ')', 1]].forEach(function (b) {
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
        s += '<g stroke="' + P.text + '" stroke-width="1.5"><line x1="' + a + '" x2="' + b + '" y1="' + m + '" y2="' + m + '"/>' +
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
    var P = pal();
    var w = widthOf(el), h = Math.round(Math.min(520, Math.max(340, w * 0.62)));
    var x0 = 48, x1 = w - 16, y0 = 14, y1 = h - 40;
    var xt = niceTicks(Math.max.apply(null, pts.map(function (m) { return m.decode.short; })));
    var sx = function (v) { return x0 + (x1 - x0) * v / xt[xt.length - 1]; };
    var sy = function (p) { return y1 - (y1 - y0) * p / 100; };
    var s = svgOpen(w, h, 'Speed against tool-calling pass rate');
    [0, 20, 40, 60, 80, 100].forEach(function (p) {
      s += '<line class="' + (p === 0 ? 'zero' : 'grid') + '" x1="' + x0 + '" x2="' + x1 + '" y1="' + sy(p) + '" y2="' + sy(p) + '"/>';
      s += '<text class="muted" x="' + (x0 - 6) + '" y="' + (sy(p) + 4) + '" text-anchor="end">' + p + '%</text>';
    });
    xt.forEach(function (t) {
      s += '<line class="' + (t === 0 ? 'zero' : 'grid') + '" x1="' + sx(t) + '" x2="' + sx(t) + '" y1="' + y0 + '" y2="' + y1 + '"/>';
      s += '<text class="muted" x="' + sx(t) + '" y="' + (y1 + 16) + '" text-anchor="middle">' + t.toLocaleString('en-GB') + '</text>';
    });
    s += '<text class="muted" x="' + x1 + '" y="' + (h - 4) + '" text-anchor="end">tok/s, short prompt</text>';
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
        ? '<rect class="ring" x="' + (x - 5) + '" y="' + (y - 5) + '" width="10" height="10" fill="' + P.bg + '" stroke="' + P.text + '" stroke-width="2"/>'
        : '<circle class="ring" cx="' + x + '" cy="' + y + '" r="5.5" fill="' + P.accent + '" stroke="' + P.bg + '" stroke-width="1.5"/>';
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
    $('scatter-foot').textContent = skipped ? skipped + (skipped === 1 ? ' model is left out because it wasn\'t' : ' models are left out because they weren\'t') +
      ' scored on tool-calling.' : '';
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
    }), { title: 'Speed, one request at a time', axis: 'tok/s', valueRoom: 190,
      empty: 'No models match the filter.' });
    var foot = [];
    if (state.failed.length) {
      foot.push('Not charted: ' + state.failed.map(function (f) { return f.label + ' (' + f.error + ')'; }).join('; ') + '.');
    }
    foot.push('Spread is how far apart the fastest and slowest runs were, as a share of the middle one. Our figures are for the short prompt, except Qwen4\'s, which is its widest across the three prompt lengths.');
    $('rank-foot').textContent = foot.join(' ');
  }

  function renderConc() {
    var rows = state.models.filter(function (m) { return m.conc != null; })
      .sort(function (a, b) { return b.conc - a.conc; });
    hbar($('conc'), rows.map(function (m) {
      return { label: m.label + (m.cards > 1 ? ' (' + m.cards + ' GPUs)' : ''), v: m.decode.short, v2: m.conc };
    }), { title: 'One request against four at once', axis: 'tok/s', empty: 'This data has no figure for four at once.' });
  }

  function renderWatt() {
    var rows = state.models.filter(function (m) { return m.watts && m.decode.short != null; })
      .map(function (m) { return { m: m, v: m.decode.short / m.watts }; })
      .sort(function (a, b) { return b.v - a.v; });
    hbar($('watt'), rows.map(function (r) {
      return { label: r.m.label, tag: tag(r.m), v: r.v, hatch: r.m.cards > 1, note: Math.round(r.m.watts) + ' W' };
    }), { title: 'Tokens per watt', axis: 'tok/s per watt', valueRoom: 170, empty: 'No power column in this data.' });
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
    }), { title: 'Qwen3.6-27B, five versions', axis: 'tok/s', valueRoom: 150 });
    hbar($('layout'), state.ours.layout.steps.filter(has).map(function (st) {
      var m = findOurs(st.label);
      return { label: st.step, v: m.decode.short, v2: m.conc, note: '16k prompt: ' + m.ttft16k.toFixed(1) + ' s wait' };
    }), { title: 'Qwen3.8-27B, one card or two', axis: 'tok/s', valueRoom: 200 });
    document.querySelectorAll('.ours').forEach(function (e) { e.hidden = !state.user; });
  }

  // ---- headline stat tiles ----
  function renderTiles() {
    var el = $('tiles'); if (!el) return;
    var ms = state.models;
    function best(pick, better) {
      var out = null;
      ms.forEach(function (m) {
        var v = pick(m); if (v == null || isNaN(v)) return;
        if (out == null || (better === 'lo' ? v < out.v : v > out.v)) out = { v: v, m: m };
      });
      return out;
    }
    function tile(label, valueHtml, sub, cls) {
      return '<div class="tile"><div class="t-label">' + esc(label) + '</div>' +
        '<div class="t-value' + (cls ? ' ' + cls : '') + '">' + valueHtml + '</div>' +
        '<div class="t-sub">' + esc(sub) + '</div></div>';
    }
    var pk = best(function (m) { return m.decode ? m.decode.short : null; }, 'hi');
    var tt = best(function (m) { return m.ttft16k; }, 'lo');
    var tc = best(function (m) { return m.tool ? m.tool[0] / m.tool[1] : null; }, 'hi');
    // prefer the un-saturated v2 (/96); fall back to v1 (/39) only if no model has v2
    var accKey = ms.some(function (m) { return m.probe2; }) ? 'probe2' : 'probe';
    var probeRows = ms.filter(function (m) { return m[accKey]; });
    var ca = null;
    probeRows.forEach(function (m) { var r = m[accKey][0] / m[accKey][1]; if (ca == null || r > ca.r) ca = { r: r, m: m }; });
    var caTies = ca ? probeRows.filter(function (m) { return Math.abs(m[accKey][0] / m[accKey][1] - ca.r) < 1e-9; }) : [];

    var out = [];
    out.push(tile('Fastest answer, short prompt', pk ? fmt(pk.v) + '<span class="t-unit">tok/s</span>' : '—', pk ? pk.m.label : '', ''));
    out.push(tile('Shortest wait, 16k-token prompt', tt ? tt.v.toFixed(2) + '<span class="t-unit">s</span>' : '—', tt ? tt.m.label : '', ''));
    var bj = !state.user && state.ours && state.ours.bigjobs;
    if (bj) {
      var bt = bj.models.reduce(function (a, b) { return b.share > a.share ? b : a; });
      out.unshift(tile('Bigger jobs, hidden tests passed', bt.share + '<span class="t-unit">%</span>', bt.label, 'is-best'));
    } else if (ca) out.push(tile('Top score, short code test', ca.m[accKey][0] + ' <span class="t-unit">/ ' + ca.m[accKey][1] + '</span>',
      caTies.length > 1 ? caTies.length + '-way tie' : ca.m.label, 'is-best'));
    out.push(tile('Top score, tool-calling', tc ? tc.m.tool[0] + ' <span class="t-unit">/ ' + tc.m.tool[1] + '</span>' : '—',
      tc ? tc.m.label : '', ''));
    el.innerHTML = out.join('');
  }

  // ---- dense benchmark table ----
  var TCOLS = [
    { k: 'decode.short', g: 'Speed (tok/s)', h: 'Short', get: function (m) { return m.decode ? m.decode.short : null; }, better: 'hi', bar: true },
    { k: 'decode.mid', g: 'Speed (tok/s)', h: '4k', get: function (m) { return m.decode ? m.decode.mid : null; }, better: 'hi', bar: true },
    { k: 'decode.long', g: 'Speed (tok/s)', h: '16k', get: function (m) { return m.decode ? m.decode.long : null; }, better: 'hi', bar: true },
    { k: 'conc', g: 'Four at once', h: 'Total tok/s', get: function (m) { return m.conc; }, better: 'hi', bar: true, edge: true },
    { k: 'ttft16k', g: 'Wait', h: '16k prompt (s)', get: function (m) { return m.ttft16k; }, better: 'lo', fmt: function (v) { return v.toFixed(2); }, edge: true },
    { k: 'vram', g: 'Hardware', h: 'GB per card', get: function (m) { return m.vram; }, better: 'lo', fmt: function (v) { return fmt(v); }, edge: true },
    { k: 'watts', g: 'Hardware', h: 'Power (W)', get: function (m) { return m.watts; }, better: 'lo', fmt: function (v) { return String(Math.round(v)); } },
    { k: 'probe2', g: 'Scores', h: 'Code /96', frac: true, get: function (m) { return m.probe2; }, better: 'hi', bar: true, edge: true },
    { k: 'probe', g: 'Scores', h: 'Code /39', frac: true, get: function (m) { return m.probe; }, better: 'hi', bar: true },
    { k: 'coding', g: 'Scores', h: 'Code /12', frac: true, get: function (m) { return m.coding; }, better: 'hi', bar: true },
    { k: 'tool', g: 'Scores', h: 'Tools /147', frac: true, get: function (m) { return m.tool; }, better: 'hi', bar: true }
  ];
  // Show only the columns this data has figures for; the harder /96 code test replaces the two older ones.
  function liveCols() {
    var has = function (c) { return state.models.some(function (m) { return tval(c, m) != null; }); };
    var hard = has(colByKey('probe2'));
    return TCOLS.filter(function (c) { return has(c) && !(hard && (c.k === 'probe' || c.k === 'coding')); });
  }
  function colByKey(k) { for (var i = 0; i < TCOLS.length; i++) if (TCOLS[i].k === k) return TCOLS[i]; return null; }
  function tval(col, m) {
    var v = col.get(m); if (v == null) return null;
    if (col.frac) return v[1] > 0 ? v[0] / v[1] : null;
    return (typeof v === 'number' && !isNaN(v)) ? v : null;
  }

  function renderBenchTable() {
    var el = $('benchtable'); if (!el) return;
    var q = state.tfilter.toLowerCase(), cols = liveCols();
    var rows = state.models.filter(function (m) {
      return !q || (m.label + ' ' + (m.quant || '') + ' ' + (m.role || '')).toLowerCase().indexOf(q) !== -1;
    });
    // per-column scale (bar max) and best value
    var colMax = {}, colBest = {};
    cols.forEach(function (c) {
      var vs = rows.map(function (m) { return tval(c, m); }).filter(function (v) { return v != null; });
      colMax[c.k] = vs.length ? Math.max.apply(null, vs) : 0;
      colBest[c.k] = vs.length ? (c.better === 'lo' ? Math.min.apply(null, vs) : Math.max.apply(null, vs)) : null;
    });
    // sort
    var sc = colByKey(state.tsort.key), dir = state.tsort.dir;
    rows.sort(function (a, b) {
      if (!sc) return a.label.localeCompare(b.label);
      var va = tval(sc, a), vb = tval(sc, b);
      if (va == null && vb == null) return a.label.localeCompare(b.label);
      if (va == null) return 1; if (vb == null) return -1;
      return dir === 'asc' ? va - vb : vb - va;
    });

    // group header row
    var groups = [];
    cols.forEach(function (c) {
      var last = groups[groups.length - 1];
      if (last && last.g === c.g) last.n++; else groups.push({ g: c.g, n: 1 });
    });
    var h = '<table class="bench"><caption class="sr-only">Benchmark figures</caption><thead>';
    h += '<tr class="grp"><th class="col-model" rowspan="2" scope="col">Model</th>';
    groups.forEach(function (gr, i) { h += '<th class="grp' + (i > 0 ? ' grp-edge' : '') + '" colspan="' + gr.n + '" scope="colgroup">' + esc(gr.g) + '</th>'; });
    h += '</tr><tr class="sub">';
    cols.forEach(function (c) {
      var on = state.tsort.key === c.k;
      var arrow = on ? '<span class="arrow">' + (dir === 'asc' ? '▲' : '▼') + '</span>' : '';
      h += '<th class="sortable' + (c.edge ? ' grp-edge' : '') + (on ? ' sorted' : '') + '" data-key="' + c.k +
        '" scope="col" role="button" tabindex="0" aria-sort="' + (on ? (dir === 'asc' ? 'ascending' : 'descending') : 'none') +
        '">' + esc(c.h) + arrow + '</th>';
    });
    h += '</tr></thead><tbody>';

    rows.forEach(function (m) {
      h += '<tr' + (m.default ? ' class="is-default"' : '') + '>';
      var sub = [m.quant, m.role].filter(Boolean).join(' · ');
      h += '<td class="col-model"><span class="m-name">' + esc(m.label) + '</span>' +
        (sub ? '<span class="m-sub">' + esc(sub) + '</span>' : '') + '</td>';
      cols.forEach(function (c) {
        var raw = c.get(m), v = tval(c, m);
        var edge = c.edge ? ' grp-edge' : '';
        if (v == null) { h += '<td class="na' + edge + '">' + (c.frac ? 'n/a' : '—') + '</td>'; return; }
        var isBest = colBest[c.k] != null && Math.abs(v - colBest[c.k]) < (c.frac ? 1e-9 : 0.05);
        var disp, den = '';
        if (c.frac) { disp = String(raw[0]); den = '<span class="den">/ ' + raw[1] + '</span>'; }
        else disp = c.fmt ? c.fmt(raw) : fmt(raw);
        var bar = '';
        if (c.bar) {
          var pct = c.frac ? v * 100 : (colMax[c.k] > 0 ? v / colMax[c.k] * 100 : 0);
          pct = Math.max(0, Math.min(100, pct));
          bar = '<div class="mb"><span style="width:' + pct.toFixed(1) + '%"></span></div>';
        }
        h += '<td class="' + edge.trim() + '"><span class="cellv">' +
          (isBest ? '<i class="best-dot" title="best in column"></i>' : '') + esc(disp) + den + '</span>' + bar + '</td>';
      });
      h += '</tr>';
    });
    el.innerHTML = h + '</tbody></table>';
    var meta = $('table-meta');
    if (meta) meta.textContent = rows.length + ' model' + (rows.length === 1 ? '' : 's') +
      (state.ours && state.ours.engine ? ' · ' + engineShort(state.ours.engine) : '');
    el.querySelectorAll('th.sortable').forEach(function (th) {
      var go = function () {
        var k = th.getAttribute('data-key'), c = colByKey(k);
        if (state.tsort.key === k) state.tsort.dir = state.tsort.dir === 'asc' ? 'desc' : 'asc';
        else { state.tsort.key = k; state.tsort.dir = c && c.better === 'lo' ? 'asc' : 'desc'; }
        renderBenchTable();
      };
      th.addEventListener('click', go);
      th.addEventListener('keydown', function (e) { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } });
    });
  }

  // ------------------------------------------------------------ Reproduce: copy-paste vLLM settings
  // One card per model that ships a `launch` block in the dataset: the exact `vllm serve` line we
  // ran, its env vars and engine, and a Copy button that yields a ready-to-paste shell snippet.
  // Bigger coding jobs: our own data only, and only in sweeps that carry it.
  function renderBigJobs() {
    var b = state.ours && state.ours.bigjobs;
    $('sec-bigjobs').hidden = !b;
    if (!b) return;
    var h = '<table class="bench"><thead><tr class="sub"><th class="col-model" scope="col">Model</th>' +
      '<th scope="col">Hidden tests passed</th><th scope="col">Tries finished</th><th scope="col">Broke a test</th>' +
      '<th scope="col">Minutes a try</th>';
    b.tasks.forEach(function (t, i) {
      h += '<th scope="col"' + (i ? '' : ' class="grp-edge"') + '><a href="' + esc(t.url) + '">' + esc(t.label) + '</a> /' + t.of + '</th>';
    });
    h += '</tr></thead><tbody>';
    var top = Math.max.apply(null, b.models.map(function (m) { return m.share; }));
    b.models.forEach(function (m) {
      h += '<tr><td class="col-model"><span class="m-name">' + esc(m.label) + '</span></td>' +
        '<td><span class="cellv">' + (m.share === top ? '<i class="best-dot"></i>' : '') + m.share + '%</span>' +
        '<div class="mb"><span style="width:' + m.share + '%"></span></div></td>' +
        '<td>' + m.solved + ' of ' + m.tries + '</td><td>' + m.broke + ' of ' + m.tries + '</td>' +
        '<td>' + m.minutes[0] + ' to ' + m.minutes[1] + '</td>';
      b.tasks.forEach(function (t, i) { 
        h += '<td' + (i ? '' : ' class="grp-edge"') + '>' + m.got[t.key].map(function (v, n) {
          return v + (m.idle && m.idle[t.key][n] ? '<abbr title="Changed no files on this try">†</abbr>' : '');
        }).join(', ') + '</td>';
      });
      h += '</tr>';
    });
    $('bigjobs').innerHTML = h + '</tbody></table>';
  }

  function reproSnippet(L) {
    var lines = [];
    if (L.engine) lines.push('# engine: ' + L.engine);
    (L.env || []).forEach(function (e) { lines.push('export ' + e); });
    lines.push(L.cmd);
    return lines.join('\n');
  }
  function renderReproduce() {
    var el = $('repro'); if (!el) return;
    var ms = state.models.filter(function (m) { return m && m.launch && m.launch.cmd; });
    if (!ms.length) {
      el.innerHTML = '<p class="empty">There are no launch commands for this set.</p>';
      return;
    }
    var html = ms.map(function (m) {
      var L = m.launch, snippet = reproSnippet(L);
      var eng = L.engine ? esc(L.engine) : 'vLLM 0.26.0';
      var dflt = m.default ? '<span class="repro-default">default coding model</span>' : '';
      return '<article class="repro-card' + (m.default ? ' is-default' : '') + '">' +
        '<header class="repro-head">' +
          '<div class="repro-id"><span class="repro-name">' + esc(m.label) + '</span>' +
            '<span class="repro-quant mono">' + esc(m.quant || '') + '</span>' + dflt + '</div>' +
          '<button type="button" class="copy-btn" data-copy="' + esc(snippet) + '">Copy</button>' +
        '</header>' +
        '<div class="repro-meta mono">' +
          '<span>serves as <b>' + esc(L.served) + '</b></span>' +
          '<span>engine ' + eng + '</span>' +
          (L.env && L.env.length ? '<span>env ' + esc(L.env.join('  ')) + '</span>' : '') +
        '</div>' +
        '<pre class="cmd mono"><code>' + esc(snippet) + '</code></pre>' +
        (L.note ? '<p class="repro-note">' + esc(L.note) + '</p>' : '') +
      '</article>';
    }).join('');
    el.innerHTML = html;
    el.querySelectorAll('.copy-btn').forEach(function (b) {
      b.addEventListener('click', function () {
        var txt = b.getAttribute('data-copy');
        var done = function () { b.textContent = 'Copied'; b.classList.add('ok'); setTimeout(function () { b.textContent = 'Copy'; b.classList.remove('ok'); }, 1600); };
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(txt).then(done, function () { fallbackCopy(txt); done(); });
        } else { fallbackCopy(txt); done(); }
      });
    });
  }
  function fallbackCopy(txt) {
    var ta = document.createElement('textarea');
    ta.value = txt; ta.setAttribute('readonly', ''); ta.style.position = 'absolute'; ta.style.left = '-9999px';
    document.body.appendChild(ta); ta.select();
    try { document.execCommand('copy'); } catch (e) {}
    document.body.removeChild(ta);
  }

  function renderAll() {
    $('ctx-long-label').textContent = state.longName;
    renderTiles();
    renderBenchTable();
    renderBigJobs();
    renderRank();
    scatter($('scatter'), state.models);
    renderConc();
    renderWatt();
    renderStudies();
    renderReproduce();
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
          '. Any chart marked "Our data" still shows our results.';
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

  // 'vLLM 0.26.0 (frontier models on 0.34.0); ...' -> 'vLLM 0.26.0 and others', so the header never hides a mixed sweep
  function engineShort(e) {
    var first = (e || '').split('(')[0].trim();
    return first && first !== (e || '').trim() ? first + ' and others' : first;
  }

  function monthYear(d) {
    var m = /^(\d{4})-(\d{2})/.exec(d);
    return m ? ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'][m[2] - 1] + ' ' + m[1] : d;
  }

  function applyDataset(data) {
    state.ours = data;
    var engShort = engineShort(data.engine);
    var badge = $('hwbadge');
    if (badge) badge.textContent = '2× RTX 4090, 48GB each · 96GB' + (engShort ? ' · ' + engShort : '');
    var rd = $('run-date');
    if (rd) rd.textContent = data.date ? 'Tested ' + monthYear(data.date) : '';
    var method = $('method');
    if (method) method.textContent = [
      data.hardware || '',
      data.engine || '',
      'speeds are the middle of ' + (data.runs || 3) + ' runs, up to ' + (data.concurrency || 4) + ' requests at once'
    ].filter(Boolean).join(' · ');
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

    // dataset segmented control
    var seg = $('dataset-seg');
    if (seg) seg.querySelectorAll('button').forEach(function (b) {
      b.addEventListener('click', function () {
        if (b.classList.contains('seg-on')) return;
        seg.querySelectorAll('button').forEach(function (x) { x.classList.remove('seg-on'); x.setAttribute('aria-selected', 'false'); });
        b.classList.add('seg-on'); b.setAttribute('aria-selected', 'true');
        state.tsort = { key: 'decode.short', dir: 'desc' };   // reset table sort per sweep
        loadDataset(b.getAttribute('data-file'));
      });
    });

    // dense-table filter
    var tf = $('tfilter');
    if (tf) tf.addEventListener('input', function (e) { state.tfilter = e.target.value; renderBenchTable(); });

    // theme toggle (persisted); charts re-read the palette on toggle
    var themeBtn = $('theme');
    try { var saved = localStorage.getItem('vb-theme'); if (saved) document.documentElement.setAttribute('data-theme', saved); } catch (e) {}
    if (themeBtn) themeBtn.addEventListener('click', function () {
      var next = document.documentElement.getAttribute('data-theme') === 'light' ? 'dark' : 'light';
      document.documentElement.setAttribute('data-theme', next);
      try { localStorage.setItem('vb-theme', next); } catch (e) {}
      renderAll();
    });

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
  var seg0 = document.querySelector('#dataset-seg button.seg-on');
  loadDataset(seg0 ? seg0.getAttribute('data-file') : 'sweep-2026-12.json');
})();
