'use strict';

/* ==========================================================================
 * Ultragrametry workbench client.
 * Plain JavaScript, raw WebGL 1, no frameworks and no CDN.
 * ========================================================================== */

const $ = (s) => document.querySelector(s);
const els = {};
for (const id of ['dataset', 'dsmeta', 'presets', 'threads', 'maximages',
                  'markersize', 'markerdict', 'run', 'runs',
                  'runcount', 'products', 'topstats', 'serverstate', 'metrics', 'stages',
                  'camcount', 'camtable', 'log', 'fill', 'msg', 'pill', 'clock', 'gl',
                  'hud', 'overlay', 'cloudsel', 'psize', 'showcam', 'showgrid', 'showaxes',
                  'viewsel', 'gallery', 'report', 'img-ortho', 'img-hill', 'img-dsm',
                  'img-conf', 'orthoinfo', 'dsminfo', 'opt-dense', 'opt-ortho', 'opt-dfm',
                  'opt-eval', 'lightbox', 'lightbox-img', 'lightbox-cap', 'strip',
                  'stereodist', 'opt-stereo',
                  'inspectBtn', 'railBtn', 'lbPrev', 'lbNext', 'drop', 'files', 'uplist',
                  'upname', 'upnameField', 'upmeta', 'upbar', 'upfill', 'upclear',
                  'upcount', 'runhint', 'stop', 'meshtype', 'meshlod', 'meshsmooth',
                  'meshsmoothv', 'meshlargest', 'meshbuild', 'meshbar', 'meshfill',
                  'meshhint', 'exportfiles', 'meshgl', 'meshhud', 'meshoverlay',
                  'livevideo', 'livestart', 'livecapture', 'livestop', 'liveauto',
                  'livestatus', 'livecount', 'hintcount', 'hintopen', 'hintclear',
                  'hintlist', 'hintmodal', 'hintcanvas', 'hintname', 'hintnames',
                  'hintimage', 'hintprev', 'hintnext', 'hintadd', 'hintstatus',
                  'hintobjects', 'hintclose', 'hintdone', 'hintwrap']) {
  els[id] = document.getElementById(id);
}

const PRESETS = {
  fast: { label: 'Fast', features: 4000, mvs: 800, ortho: 1200, note: 'preview' },
  balanced: { label: 'Balanced', features: 6000, mvs: 1100, ortho: 1600, note: 'default work' },
  high: { label: 'High', features: 8000, mvs: 1400, ortho: 2000, note: 'final model' },
  ultra: { label: 'Ultra', features: 12000, mvs: 1800, ortho: 2800, note: 'slow' },
};

const STAGES = [
  ['load', 'Load images'],
  ['sfm', 'Structure from motion'],
  ['dense', 'Dense multi-view stereo'],
  ['ortho', 'Orthophoto and DSM'],
  ['dfm', 'Depth from motion'],
  ['evaluate', 'Accuracy check'],
  ['done', 'Finished'],
];

const state = {
  datasets: [], runs: [], quality: 'balanced', run: null,
  report: null, info: null, cameras: [], cloudKind: 'dense',
  points: 0, folder: null, galleryIndex: 0, startedAt: 0, ticker: 0, running: false,
  uploadFiles: [], uploadUrls: [], uploading: false, sizeToken: 0,
  stopRequested: false, stopUpload: false, currentXhr: null,
  stages: {}, lastMsg: '', live: { sparse: false, dense: false, ortho: false },
  mesh: { mode: 'solid', detail: 'standard', smooth: 2, busy: false, info: null,
          preview: false, key: '' },
  hints: { objects: [] }, hintImages: [], hintIndex: 0, hintBox: null,
  hintImg: null, hintDrag: null, hintLoadedFor: null, hintError: null,
  hintSaving: false,
};

/* --------------------------------------------------------------------------
 * Small helpers
 * ------------------------------------------------------------------------ */

const FORMATS = new Map();

function fmt(v, d = 2) {
  if (typeof v !== 'number' || !isFinite(v)) return '—';
  let f = FORMATS.get(d);
  if (!f) {
    f = new Intl.NumberFormat('en-US', { maximumFractionDigits: d });
    FORMATS.set(d, f);
  }
  return f.format(v);
}

function setProgress(fraction, running) {
  const pct = Math.max(0, Math.min(100, (fraction || 0) * 100));
  els.fill.style.width = `${pct}%`;
  els.strip.style.setProperty('--p', `${pct}%`);
  els.strip.classList.toggle('on', !!running);
}

function setRunningUI(active) {
  els.run.disabled = !!active || state.mesh.busy;
  if (els.meshbuild) els.meshbuild.disabled = !!active || state.mesh.busy;
  els.stop.hidden = !active;
  els.stop.disabled = false;
  if (els.hintopen) els.hintopen.disabled = !!active || !els.dataset.value;
  if (els.hintclear) els.hintclear.disabled = !!active;
  if (els.hintadd) els.hintadd.disabled = !!active || state.hintSaving ||
                                      !state.hintBox || !els.hintname.value.trim();
}

function fmtBytes(n) {
  if (!n && n !== 0) return '';
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`;
  return `${(n / 1048576).toFixed(1)} MB`;
}

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).error || msg; } catch (e) { /* not json */ }
    throw new Error(msg);
  }
  return r;
}
const getJSON = async (path) => (await api(path)).json();

function setStatus(text, cls) {
  els.pill.textContent = text;
  els.pill.className = 'pill ' + (cls || 'idle');
}

function logLine(text, cls) {
  const line = document.createElement('div');
  if (cls) line.className = cls;
  const t = new Date().toLocaleTimeString([], { hour12: false });
  line.innerHTML = `<span class="t">${t}</span>  ` + escapeHtml(text);
  els.log.appendChild(line);
  while (els.log.childNodes.length > 180) els.log.removeChild(els.log.firstChild);
  els.log.scrollTop = els.log.scrollHeight;
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function clockText() {
  if (!state.startedAt) return '';
  const s = Math.round((Date.now() - state.startedAt) / 1000);
  return s >= 60 ? `${Math.floor(s / 60)}m ${s % 60}s` : `${s}s`;
}

function startClock() {
  stopClock();
  state.startedAt = Date.now();
  els.clock.textContent = clockText();
  state.ticker = setInterval(() => { els.clock.textContent = clockText(); }, 1000);
}

function stopClock() {
  if (state.ticker) clearInterval(state.ticker);
  state.ticker = 0;
  els.clock.textContent = state.startedAt ? `${clockText()} total` : '';
}

/* --------------------------------------------------------------------------
 * Quality presets
 * ------------------------------------------------------------------------ */

function renderPresets() {
  els.presets.innerHTML = '';
  for (const [key, p] of Object.entries(PRESETS)) {
    const b = document.createElement('button');
    b.className = 'preset' + (key === state.quality ? ' on' : '');
    b.type = 'button';
    b.innerHTML = `<b>${p.label}</b><small>${fmt(p.features / 1000, 0)}k feat · ${p.mvs}px</small>`;
    b.title = `${p.label}: ${p.features} features, ${p.mvs} px MVS width, ` +
              `${p.ortho} px orthophoto (${p.note})`;
    b.addEventListener('click', () => { state.quality = key; renderPresets(); });
    els.presets.appendChild(b);
  }
}

/* --------------------------------------------------------------------------
 * Server lists
 * ------------------------------------------------------------------------ */

async function loadLists() {
  const prev = els.dataset.value;
  const data = await getJSON('/api/datasets');
  state.datasets = data.datasets || [];
  state.runs = data.runs || [];

  els.dataset.innerHTML = '';
  if (!state.datasets.length) {
    const o = document.createElement('option');
    o.value = '';
    o.textContent = 'no image sets';
    els.dataset.appendChild(o);
  }
  for (const d of state.datasets) {
    const o = document.createElement('option');
    o.value = d.id;
    o.textContent = `${d.name} · ${d.images} images`;
    els.dataset.appendChild(o);
  }
  if (prev && state.datasets.some((d) => d.id === prev)) els.dataset.value = prev;
  updateDatasetMeta();
  renderRuns();
}

function updateDatasetMeta() {
  const d = state.datasets.find((x) => x.id === els.dataset.value);
  els.dsmeta.textContent = d
    ? `${d.images} images${d.hints ? ' · ' + d.hints + ' object hint' + (d.hints === 1 ? '' : 's') : ''}` +
      `${d.gt ? ' · ground truth available' : ''}`
    : 'no image sets found';
  refreshHints();
}

function renderRuns() {
  els.runs.innerHTML = '';
  els.runcount.textContent = state.runs.length;
  if (!state.runs.length) {
    els.runs.innerHTML = '<div class="empty">no results yet</div>';
    return;
  }
  for (let i = state.runs.length - 1; i >= 0; i--) {
    const r = state.runs[i];
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'run' + (state.run === r.id ? ' on' : '');
    b.innerHTML = `<span class="head"><span class="n">${escapeHtml(r.name)}</span>` +
      `<span class="q">${escapeHtml(r.quality || '—')}</span></span>` +
      `<span class="m">${r.registered ?? '?'}/${r.images ?? '?'} cams · ` +
      `${fmt(r.dense || r.points, 0)} pts · ${fmt(r.seconds, 0)} s</span>`;
    b.addEventListener('click', () => selectRun(r.id));
    els.runs.appendChild(b);
  }
}

/* --------------------------------------------------------------------------
 * Result selection
 * ------------------------------------------------------------------------ */

async function selectRun(runId) {
  state.run = runId || null;
  renderRuns();
  if (!state.run) return;
  gl.autoFit = true;
  await Promise.all([loadCloud(), loadCameras(), loadInfo(), loadReport()]);
  const rep = state.report || {};
  if (state.cloudKind === 'dense' && !((rep.dense || {}).points) && ((rep.sfm || {}).points)) {
    setCloudKind('sparse');
    await loadCloud();
  }
  loadMeshInfo();
  renderGallery();
  showTab(document.querySelector('.tabs button.on')?.dataset.tab || 'model');
}

async function loadReport() {
  try {
    state.report = await getJSON(`/files/${state.run}/report.json`);
  } catch (e) {
    state.report = null;
  }
  renderReport();
  renderMetrics();
  renderTopStats();
  loadImages();
  if (state.report && !state.running) {
    renderStages('done');
    setProgress(1, false);
  }
}

async function loadInfo() {
  try {
    state.info = await getJSON(`/api/runinfo?run=${encodeURIComponent(state.run)}`);
  } catch (e) {
    state.info = null;
  }
  renderProducts();
}

function renderProducts() {
  els.products.innerHTML = '';
  const items = (state.info && state.info.products) || [];
  if (!items.length) {
    els.products.innerHTML = '<div class="empty">no products</div>';
    return;
  }
  for (const p of items) {
    const a = document.createElement('a');
    a.className = 'product';
    a.href = p.url;
    a.download = p.path.split('/').pop();
    a.innerHTML = `<span class="lbl">${escapeHtml(p.label)}</span>` +
      `<span class="sz">${fmtBytes(p.bytes)}</span><span class="dl">↓</span>`;
    els.products.appendChild(a);
  }
}

/* --------------------------------------------------------------------------
 * Cloud, cameras, images
 * ------------------------------------------------------------------------ */

async function loadCloud() {
  els.overlay.textContent = 'loading point cloud …';
  try {
    const r = await api(`/api/cloud?run=${encodeURIComponent(state.run)}&kind=${state.cloudKind}`);
    if ((r.headers.get('content-type') || '').includes('application/json')) {
      const info = await r.json();
      state.points = 0;
      glCloud(new Float32Array(0), new Uint8Array(0));
      els.overlay.textContent = state.cloudKind === 'dense'
        ? `no dense cloud for this result\n${info.note || 'run with dense MVS enabled'}`
        : `no sparse cloud for this result\n${info.note || ''}`;
      updateHud();
      return;
    }
    const buf = await r.arrayBuffer();
    if (buf.byteLength < 4) {
      state.points = 0;
      glCloud(new Float32Array(0), new Uint8Array(0));
      els.overlay.textContent = state.cloudKind === 'dense'
        ? 'no dense cloud for this result\nrun with dense MVS enabled'
        : 'no sparse cloud for this result';
      els.hud.textContent = '';
      return;
    }
    const n = new DataView(buf).getInt32(0, true);
    const pos = new Float32Array(buf, 4, n * 3);
    const col = new Uint8Array(buf, 4 + n * 12, n * 3);
    state.points = n;
    glCloud(pos, col);
    els.overlay.textContent = '';
    updateHud();
    fitView();
  } catch (e) {
    els.overlay.textContent = 'could not load cloud:\n' + e.message;
  }
}

function updateHud() {
  const live = state.running ? ' · live preview' : '';
  els.hud.textContent = state.points
    ? `${fmt(state.points, 0)} points · ${state.cloudKind} cloud${live}` : '';
  renderTopStats();
}

async function loadCameras() {
  try {
    const data = await getJSON(`/api/cameras?run=${encodeURIComponent(state.run)}`);
    state.cameras = data.cameras || [];
  } catch (e) {
    state.cameras = [];
  }
  renderCameraTable();
  glCameras(state.cameras);
  fitView();
}

function renderCameraTable() {
  els.camcount.textContent = state.cameras.length;
  const t = els.camtable;
  if (!state.cameras.length) {
    t.innerHTML = '<tbody><tr><td>no camera poses</td></tr></tbody>';
    return;
  }
  const head = '<thead><tr><th>#</th><th>file</th><th>x</th><th>y</th><th>z</th><th>f</th></tr></thead>';
  const rows = state.cameras.map((c) => {
    const p = c.center.map((v) => fmt(v, 1)).join('</td><td>');
    return `<tr data-i="${c.index}" title="${escapeHtml(c.name)}"><td>${c.index}</td>` +
      `<td>${escapeHtml(shortName(c.name))}</td><td>${p}</td><td>${fmt(c.f, 0)}</td></tr>`;
  }).join('');
  t.innerHTML = head + `<tbody>${rows}</tbody>`;
  t.querySelectorAll('tbody tr').forEach((tr) => {
    tr.addEventListener('click', () => {
      const c = state.cameras.find((x) => String(x.index) === tr.dataset.i);
      if (c) centreOn(c.center);
    });
  });
}

const shortName = (name) => String(name || '').split('/').pop();

function renderGallery() {
  const imgs = (state.info && state.info.images) || [];
  els.gallery.innerHTML = '';
  if (!imgs.length) {
    els.gallery.innerHTML = '<div class="empty">no input images for this result</div>';
    return;
  }
  imgs.forEach((im, i) => {
    const d = document.createElement('div');
    d.className = 'thumb';
    d.innerHTML = `<img loading="lazy" src="${im.url}" alt="${escapeHtml(im.name)}">` +
      `<span>${escapeHtml(im.name)}</span>`;
    d.addEventListener('click', () => openLightbox(i));
    els.gallery.appendChild(d);
  });
}

let lightboxList = [];
function openLightbox(i) {
  lightboxList = (state.info && state.info.images) || [];
  if (!lightboxList[i]) return;
  state.galleryIndex = i;
  els['lightbox-img'].src = lightboxList[i].url;
  els['lightbox-cap'].textContent = `${lightboxList[i].name}  ·  ${i + 1} / ${lightboxList.length}`;
  els.lightbox.classList.add('on');
}
function closeLightbox() { els.lightbox.classList.remove('on'); }

function stepLightbox(delta) {
  if (!lightboxList.length) return;
  const n = lightboxList.length;
  openLightbox((state.galleryIndex + delta + n) % n);
}

/* --------------------------------------------------------------------------
 * Metrics, top stats, report
 * ------------------------------------------------------------------------ */

function renderMetrics() {
  const r = state.report;
  if (!r) { els.metrics.innerHTML = '<div class="empty">no report for this result</div>'; return; }
  const s = r.sfm || {};
  const a = r.accuracy || {};
  const p = a.poses || {};
  const items = [
    ['cameras', `${s.registered ?? '—'}/${s.images ?? r.images ?? '—'}`],
    ['sparse points', fmt(s.points, 0)],
    ['reprojection', s.reproj_median_px != null ? `${fmt(s.reproj_median_px, 2)} px` : '—'],
    ['dense points', fmt((r.dense || {}).points, 0)],
    ['pose error', p.position_median_m != null ? `${fmt(p.position_median_m, 2)} m` : '—'],
    ['total time', r.seconds != null ? `${fmt(r.seconds, 0)} s` : '—'],
  ];
  if (r.orthophoto && r.orthophoto.gsd) {
    items.push(['ground sample', `${fmt(r.orthophoto.gsd, 4)} m`]);
  }
  if (r.quality) items.push(['quality', r.quality]);
  if (s.markers) {
    items.push(['ArUco markers', `${s.markers.markers || 0} in ${s.markers.images || 0} images`]);
    items.push(['marker scale', s.markers.scale ? fmt(s.markers.scale, 4) : 'not fixed']);
  }
  if (s.stereo) {
    items.push(['stereo pairs', `${s.stereo.pairs_registered || 0}/${s.stereo.pairs || 0}`]);
    items.push(['stereo scale', s.stereo.scale ? fmt(s.stereo.scale, 4) : 'not fixed']);
  }
  els.metrics.innerHTML = items.map(([k, v]) =>
    `<div class="metric"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
}

function renderTopStats() {
  const r = state.report;
  if (!r) { els.topstats.innerHTML = ''; return; }
  const s = r.sfm || {};
  els.topstats.innerHTML =
    `<span>images <b>${r.images ?? '—'}</b></span>` +
    `<span>cameras <b>${s.registered ?? '—'}</b></span>` +
    `<span>points <b>${fmt((r.dense || {}).points || s.points, 0)}</b></span>` +
    `<span>time <b>${fmt(r.seconds, 0)} s</b></span>`;
}

function cells(pairs) {
  return `<div class="cells">${pairs.map(([k, v]) =>
    `<div class="cell"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('')}</div>`;
}

function renderReport() {
  const r = state.report;
  if (!r) {
    els.report.innerHTML = '<div class="empty">no report for this result</div>';
    return;
  }
  const s = r.sfm || {};
  const d = r.dense || {};
  const o = r.orthophoto || {};
  const f = r.depth_from_motion || {};
  const a = r.accuracy || {};
  const p = a.poses || {};
  const c = a.cloud || {};
  const ao = a.orthophoto || {};
  const out = [];

  out.push('<h2>Overview</h2>');
  out.push(cells([
    ['images', `${r.images ?? '—'} <small>${(r.image_size || []).join(' × ')} px</small>`],
    ['quality preset', r.quality || '—'],
    ['total time', `${fmt(r.seconds, 1)} <small>s</small>`],
    ['mean track length', `${fmt(s.mean_track_length, 2)} <small>views</small>`],
    ['focal length', `${fmt(s.focal_px, 1)} <small>px</small>`],
    ['distortion k1', fmt(s.k1, 4)],
  ]));

  out.push('<h2>Structure from motion</h2>');
  out.push(cells([
    ['cameras solved', `${s.registered ?? '—'} / ${s.images ?? '—'}`],
    ['verified pairs', fmt(s.pairs, 0)],
    ['features tracked', fmt(s.tracks, 0)],
    ['observations', fmt(s.observations, 0)],
    ['sparse points', fmt(s.points, 0)],
    ['reprojection RMS', `${fmt(s.reproj_rms_px, 3)} <small>px</small>`],
    ['reprojection median', `${fmt(s.reproj_median_px, 3)} <small>px</small>`],
    ['inlier ratio', `${fmt((s.inlier_ratio || 0) * 100, 1)} <small>%</small>`],
  ]));

  if (r.hints && r.hints.objects) {
    out.push('<h2>Object hints</h2>');
    out.push(cells([
      ['objects', fmt(r.hints.objects, 0)],
      ['marked boxes', fmt(r.hints.regions, 0)],
      ['objects used', fmt(r.hints.objects_used, 0)],
      ['objects skipped', fmt(r.hints.objects_skipped, 0)],
      ['extra features', fmt(r.hints.features_added, 0)],
      ['region matches', fmt(r.hints.region_matches, 0)],
      ['pairs added', fmt(r.hints.pairs_added, 0)],
      ['pairs extended', fmt(r.hints.pairs_extended, 0)],
    ]));
  }

  if (s.markers) {
    out.push('<h2>ArUco markers</h2>');
    out.push(cells([
      ['markers found', fmt(s.markers.markers, 0)],
      ['images with markers', `${fmt(s.markers.images, 0)} / ${s.images ?? '—'}`],
      ['dictionary', s.markers.dictionary || '—'],
      ['marker side', `${fmt(s.markers.size_m, 3)} <small>m</small>`],
      ['scale factor', s.markers.scale ? fmt(s.markers.scale, 4) : 'not fixed'],
      ['sides measured', fmt(s.markers.scale_samples, 0)],
    ]));
  }

  if (s.stereo) {
    out.push('<h2>Stereo photos</h2>');
    out.push(cells([
      ['camera distance', `${fmt(s.stereo.distance_m, 3)} <small>m</small>`],
      ['L/R pairs', fmt(s.stereo.pairs, 0)],
      ['pairs both solved', fmt(s.stereo.pairs_registered, 0)],
      ['scale factor', s.stereo.scale ? fmt(s.stereo.scale, 4) : 'not fixed'],
      ['scale check', s.stereo.agreement != null ? `${fmt(s.stereo.agreement, 3)} <small>x</small>` : '—'],
      ['baseline spread', s.stereo.spread != null ? `${fmt(s.stereo.spread * 100, 1)} <small>%</small>` : '—'],
    ]));
  }

  if (d && d.points) {
    out.push('<h2>Dense multi-view stereo</h2>');
    out.push(cells([
      ['points', fmt(d.points, 0)],
      ['mesh triangles', fmt(d.mesh_triangles, 0)],
      ['valid pixels', `${fmt((d.valid_fraction || 0) * 100, 1)} <small>%</small>`],
      ['views used', fmt(d.views, 0)],
      ['second sweep', d.mid_scale ? `${fmt(d.mid_scale, 2)} scale · ${fmt(d.mid_planes, 0)} planes` : 'off'],
      ['confidence kept', d.confidence_kept != null ? `${fmt(d.confidence_kept * 100, 0)} <small>%</small>` : '—'],
      ['time', `${fmt(d.seconds, 1)} <small>s</small>`],
    ]));
  }

  if (o && o.size) {
    out.push('<h2>Orthophoto</h2>');
    out.push(cells([
      ['size', `${o.size[0]} × ${o.size[1]} <small>px</small>`],
      ['ground sample distance', `${fmt(o.gsd, 4)} <small>m</small>`],
      ['coverage', `${fmt((o.coverage || 0) * 100, 1)} <small>%</small>`],
      ['DSM coverage', `${fmt((o.dsm_coverage || 0) * 100, 1)} <small>%</small>`],
    ]));
  }

  if (Object.keys(f).length) {
    out.push('<h2>Depth from motion</h2>');
    out.push(cells([
      ['pair', (f.pair || []).join(' ↔ ') || '—'],
      ['angle', `${fmt(f.angle_deg, 1)} <small>deg</small>`],
      ['flow points', fmt(f.points, 0)],
      ['valid pixels', `${fmt((f.valid_fraction || 0) * 100, 1)} <small>%</small>`],
      ['median depth', `${fmt(f.median_depth, 2)} <small>units</small>`],
    ]));
  }

  out.push('<h2>Accuracy against ground truth</h2>');
  const items = [];
  if (p.position_median_m != null) {
    items.push(['pose position error', `${fmt(p.position_median_m, 3)} <small>m</small>`]);
    items.push(['pose rotation error', `${fmt(p.rotation_median_deg, 2)} <small>deg</small>`]);
  }
  if (c.accuracy_median_m != null) {
    items.push(['cloud accuracy', `${fmt(c.accuracy_median_m, 3)} <small>m</small>`]);
    items.push(['cloud completeness', `${fmt((c.completeness || 0) * 100, 1)} <small>%</small>`]);
  }
  if (ao.ncc_intensity != null) {
    items.push(['orthophoto NCC', fmt(ao.ncc_intensity, 3)]);
    items.push(['orthophoto gradient NCC', fmt(ao.ncc_gradient, 3)]);
  }
  if (!items.length) items.push(['result', 'no ground truth for this set']);
  out.push(cells(items));

  els.report.innerHTML = out.join('');
}

function loadImages() {
  const out = (state.report && state.report.outputs) || {};
  const base = `/files/${state.run}`;
  const put = (img, path) => {
    if (!path) { img.removeAttribute('src'); return; }
    img.src = `${base}/${path}?t=${Date.now()}`;
  };
  put(els['img-ortho'], out.orthophoto);
  put(els['img-hill'], out.hillshade);
  put(els['img-dsm'], out.orthophoto ? 'ortho/dsm.png' : null);
  put(els['img-conf'], out.orthophoto ? 'ortho/orthophoto_confidence.png' : null);

  const o = state.report && state.report.orthophoto;
  els.orthoinfo.textContent = o && o.size
    ? `ground sample distance ${fmt(o.gsd, 4)} m · ${o.size[0]} × ${o.size[1]} px · ` +
      `coverage ${fmt((o.coverage || 0) * 100, 1)} % · scroll to zoom, drag to pan`
    : 'no orthophoto in this result';
  els.dsminfo.textContent = o && o.size
    ? `height in model units · dsm.tif is a 32-bit GeoTIFF with world file · ` +
      `scroll to zoom, drag to pan`
    : 'no elevation model in this result';
}

/* --------------------------------------------------------------------------
 * WebGL point-cloud viewer
 * ------------------------------------------------------------------------ */

const gl = {
  ctx: null, pointProg: null, lineProg: null,
  cloudPos: null, cloudCol: null, cloudCount: 0,
  lineBuf: null, lineCount: 0, bounds: null, camBounds: null,
  view: { yaw: -0.9, pitch: 0.42, dist: 10, target: [0, 0, 0] },
  radius: 10, autoFit: true, dirty: true, size: 0.7,
};

const V_POINT = `
attribute vec3 aPos; attribute vec3 aCol;
uniform mat4 uVP; uniform float uSize; uniform float uScale;
varying vec3 vCol;
void main() {
  vec4 p = uVP * vec4(aPos, 1.0);
  gl_Position = p;
  gl_PointSize = clamp(uSize * uScale / max(p.w, 0.01), 1.0, 22.0);
  vCol = aCol;
}`;
const F_POINT = `
precision mediump float;
varying vec3 vCol;
void main() {
  vec2 d = gl_PointCoord - 0.5;
  if (dot(d, d) > 0.25) discard;
  gl_FragColor = vec4(vCol, 1.0);
}`;
const V_LINE = `
attribute vec3 aPos; attribute vec3 aCol;
uniform mat4 uVP;
varying vec3 vCol;
void main() { gl_Position = uVP * vec4(aPos, 1.0); vCol = aCol; }`;
const F_LINE = `
precision mediump float;
varying vec3 vCol;
void main() { gl_FragColor = vec4(vCol, 1.0); }`;

function compile(type, src) {
  const c = gl.ctx.createShader(type);
  gl.ctx.shaderSource(c, src);
  gl.ctx.compileShader(c);
  if (!gl.ctx.getShaderParameter(c, gl.ctx.COMPILE_STATUS)) {
    throw new Error(gl.ctx.getShaderInfoLog(c));
  }
  return c;
}

function program(vs, fs) {
  const p = gl.ctx.createProgram();
  gl.ctx.attachShader(p, compile(gl.ctx.VERTEX_SHADER, vs));
  gl.ctx.attachShader(p, compile(gl.ctx.FRAGMENT_SHADER, fs));
  gl.ctx.linkProgram(p);
  if (!gl.ctx.getProgramParameter(p, gl.ctx.LINK_STATUS)) {
    throw new Error(gl.ctx.getProgramInfoLog(p));
  }
  return p;
}

function initGL() {
  gl.ctx = els.gl.getContext('webgl', { antialias: true, alpha: true, depth: true });
  if (!gl.ctx) {
    els.overlay.textContent = 'WebGL is not available in this browser.';
    return;
  }
  gl.pointProg = program(V_POINT, F_POINT);
  gl.lineProg = program(V_LINE, F_LINE);
  window.addEventListener('resize', () => { resize(); gl.dirty = true; });
  bindViewerControls();
  resize();
  requestAnimationFrame(frame);
}

function resize() {
  const c = els.gl;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.floor(c.clientWidth * dpr));
  const h = Math.max(1, Math.floor(c.clientHeight * dpr));
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; gl.dirty = true; }
}

function glCloud(pos, col) {
  const ctx = gl.ctx;
  if (!ctx) return;
  gl.cloudCount = pos.length / 3;
  if (gl.cloudPos) ctx.deleteBuffer(gl.cloudPos);
  if (gl.cloudCol) ctx.deleteBuffer(gl.cloudCol);
  gl.cloudPos = ctx.createBuffer();
  ctx.bindBuffer(ctx.ARRAY_BUFFER, gl.cloudPos);
  ctx.bufferData(ctx.ARRAY_BUFFER, pos, ctx.STATIC_DRAW);
  gl.cloudCol = ctx.createBuffer();
  ctx.bindBuffer(ctx.ARRAY_BUFFER, gl.cloudCol);
  ctx.bufferData(ctx.ARRAY_BUFFER, col, ctx.STATIC_DRAW);
  gl.bounds = null;
  if (gl.cloudCount) {
    const mn = [1e30, 1e30, 1e30], mx = [-1e30, -1e30, -1e30];
    const stride = Math.max(1, Math.floor(gl.cloudCount / 60000));
    for (let i = 0; i < gl.cloudCount; i += stride) {
      for (let k = 0; k < 3; k++) {
        const v = pos[i * 3 + k];
        if (v < mn[k]) mn[k] = v;
        if (v > mx[k]) mx[k] = v;
      }
    }
    gl.bounds = { mn, mx };
  }
  glCameras(state.cameras);
  gl.dirty = true;
}

function glCameras(cams) {
  if (!gl.ctx) return;
  const data = [];
  const seg = (a, b, r, g, bl) =>
    data.push(a[0], a[1], a[2], r, g, bl, b[0], b[1], b[2], r, g, bl);

  let span = 1;
  if (gl.bounds) {
    span = Math.hypot(gl.bounds.mx[0] - gl.bounds.mn[0],
                      gl.bounds.mx[1] - gl.bounds.mn[1],
                      gl.bounds.mx[2] - gl.bounds.mn[2]) || 1;
  }
  const depth = Math.max(0.02 * span, 1e-4);

  let camMin = null, camMax = null;
  for (const c of cams || []) {
    const R = c.R, C = c.center, f = c.f || 800, w = c.width || 768, h = c.height || 576;
    const dep = depth * 0.55;
    const xs = [-0.5, 0.5, 0.5, -0.5].map((u) => u * w / f * dep);
    const ys = [0.5, 0.5, -0.5, -0.5].map((v) => v * h / f * dep);
    const zs = dep;
    const world = (x, y, z) => [
      C[0] + R[0][0] * x + R[1][0] * y + R[2][0] * z,
      C[1] + R[0][1] * x + R[1][1] * y + R[2][1] * z,
      C[2] + R[0][2] * x + R[1][2] * y + R[2][2] * z,
    ];
    const P = [0, 1, 2, 3].map((i) => world(xs[i], ys[i], zs));
    for (const p of P) seg(C, p, 0.95, 0.62, 0.2);
    for (let i = 0; i < 4; i++) seg(P[i], P[(i + 1) % 4], 0.95, 0.62, 0.2);
    const top = world(0, ys[0], zs);
    const up = world(0, ys[0] * 1.45, zs);
    seg(top, up, 0.35, 0.85, 0.78);
    const s = depth * 0.05;
    seg([C[0] - s, C[1], C[2]], [C[0] + s, C[1], C[2]], 0.85, 0.9, 0.95);
    seg([C[0], C[1] - s, C[2]], [C[0], C[1] + s, C[2]], 0.85, 0.9, 0.95);
    seg([C[0], C[1], C[2] - s], [C[0], C[1], C[2] + s], 0.85, 0.9, 0.95);
    camMin = camMin ? [Math.min(camMin[0], C[0]), Math.min(camMin[1], C[1]), Math.min(camMin[2], C[2])]
                    : C.slice();
    camMax = camMax ? [Math.max(camMax[0], C[0]), Math.max(camMax[1], C[1]), Math.max(camMax[2], C[2])]
                    : C.slice();
  }
  gl.camBounds = camMin ? { mn: camMin, mx: camMax } : null;

  const origin = gl.bounds ? gl.bounds.mn.slice() : [-1, -1, -1];
  if (els.showaxes.checked) {
    const L = depth * 2.2;
    seg(origin, [origin[0] + L, origin[1], origin[2]], 0.95, 0.35, 0.35);
    seg(origin, [origin[0], origin[1] + L, origin[2]], 0.4, 0.9, 0.45);
    seg(origin, [origin[0], origin[1], origin[2] + L], 0.4, 0.6, 1.0);
  }
  if (els.showgrid.checked) {
    const lo = gl.bounds ? gl.bounds.mn : [-1, -1, -1];
    const hi = gl.bounds ? gl.bounds.mx : [1, 1, 1];
    const half = Math.max(hi[0] - lo[0], hi[1] - lo[1]) * 0.65 || 1;
    const cx = (lo[0] + hi[0]) / 2, cy = (lo[1] + hi[1]) / 2, cz = lo[2];
    const step = (half * 2) / 12;
    for (let i = 0; i <= 12; i++) {
      const t = -half + i * step;
      const major = i === 6;
      const v = major ? 0.24 : 0.14;
      seg([cx + t, cy - half, cz], [cx + t, cy + half, cz], v, v, v * 1.25);
      seg([cx - half, cy + t, cz], [cx + half, cy + t, cz], v, v, v * 1.25);
    }
  }

  const ctx = gl.ctx;
  gl.lineCount = data.length / 6;
  if (gl.lineBuf) ctx.deleteBuffer(gl.lineBuf);
  gl.lineBuf = ctx.createBuffer();
  ctx.bindBuffer(ctx.ARRAY_BUFFER, gl.lineBuf);
  ctx.bufferData(ctx.ARRAY_BUFFER, new Float32Array(data), ctx.STATIC_DRAW);
  gl.dirty = true;
}

function fitView() {
  if (!gl.autoFit) return;
  let lo, hi;
  if (gl.bounds) {
    lo = gl.bounds.mn.slice(); hi = gl.bounds.mx.slice();
  } else if (gl.camBounds) {
    lo = gl.camBounds.mn.slice(); hi = gl.camBounds.mx.slice();
  } else {
    return;
  }
  for (let k = 0; k < 3; k++) {
    lo[k] = Math.min(lo[k], gl.bounds ? gl.bounds.mn[k] : lo[k]);
    hi[k] = Math.max(hi[k], gl.bounds ? gl.bounds.mx[k] : hi[k]);
  }
  gl.view.target = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
  gl.radius = 0.5 * Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) || 1;
  gl.view.dist = gl.radius * 2.3;
  gl.dirty = true;
}

function centreOn(point) {
  gl.view.target = point.slice();
  gl.view.dist = Math.max(gl.radius * 0.35, 0.05);
  gl.autoFit = false;
  gl.dirty = true;
}

const mat4 = () => new Float32Array(16);

function perspective(out, fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2);
  out[0] = f / aspect; out[5] = f; out[10] = (far + near) / (near - far);
  out[11] = -1; out[14] = 2 * far * near / (near - far);
  return out;
}

function lookAt(out, eye, target, up) {
  let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
  let len = Math.hypot(zx, zy, zz) || 1; zx /= len; zy /= len; zz /= len;
  let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
  len = Math.hypot(xx, xy, xz) || 1; xx /= len; xy /= len; xz /= len;
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  out[0] = xx; out[1] = yx; out[2] = zx; out[3] = 0;
  out[4] = xy; out[5] = yy; out[6] = zy; out[7] = 0;
  out[8] = xz; out[9] = yz; out[10] = zz; out[11] = 0;
  out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  out[15] = 1;
  return out;
}

function multiply(out, a, b) {
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1]
        + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
  }
  return out;
}

function draw() {
  const ctx = gl.ctx;
  if (!ctx) return;
  const c = els.gl;
  ctx.viewport(0, 0, c.width, c.height);
  ctx.clearColor(0, 0, 0, 0);
  ctx.enable(ctx.DEPTH_TEST);
  ctx.depthFunc(ctx.LEQUAL);
  ctx.clear(ctx.COLOR_BUFFER_BIT | ctx.DEPTH_BUFFER_BIT);

  const aspect = c.width / Math.max(c.height, 1);
  const proj = perspective(mat4(), 45 * Math.PI / 180, aspect,
                           gl.radius * 0.005, gl.radius * 60);
  const { yaw, pitch, dist, target } = gl.view;
  const eye = [
    target[0] + dist * Math.cos(pitch) * Math.cos(yaw),
    target[1] + dist * Math.cos(pitch) * Math.sin(yaw),
    target[2] + dist * Math.sin(pitch),
  ];
  const vp = multiply(mat4(), proj, lookAt(mat4(), eye, target, [0, 0, 1]));

  if (gl.pointProg && gl.cloudCount) {
    const p = gl.pointProg;
    ctx.useProgram(p);
    ctx.uniformMatrix4fv(ctx.getUniformLocation(p, 'uVP'), false, vp);
    ctx.uniform1f(ctx.getUniformLocation(p, 'uSize'), gl.size);
    ctx.uniform1f(ctx.getUniformLocation(p, 'uScale'), c.height * 0.12);
    const aPos = ctx.getAttribLocation(p, 'aPos');
    const aCol = ctx.getAttribLocation(p, 'aCol');
    ctx.bindBuffer(ctx.ARRAY_BUFFER, gl.cloudPos);
    ctx.enableVertexAttribArray(aPos);
    ctx.vertexAttribPointer(aPos, 3, ctx.FLOAT, false, 0, 0);
    ctx.bindBuffer(ctx.ARRAY_BUFFER, gl.cloudCol);
    ctx.enableVertexAttribArray(aCol);
    ctx.vertexAttribPointer(aCol, 3, ctx.UNSIGNED_BYTE, true, 0, 0);
    ctx.drawArrays(ctx.POINTS, 0, gl.cloudCount);
  }

  if (gl.lineProg && gl.lineCount) {
    const p = gl.lineProg;
    ctx.useProgram(p);
    ctx.uniformMatrix4fv(ctx.getUniformLocation(p, 'uVP'), false, vp);
    const aPos = ctx.getAttribLocation(p, 'aPos');
    const aCol = ctx.getAttribLocation(p, 'aCol');
    ctx.bindBuffer(ctx.ARRAY_BUFFER, gl.lineBuf);
    ctx.enableVertexAttribArray(aPos);
    ctx.vertexAttribPointer(aPos, 3, ctx.FLOAT, false, 24, 0);
    ctx.enableVertexAttribArray(aCol);
    ctx.vertexAttribPointer(aCol, 3, ctx.FLOAT, false, 24, 12);
    ctx.drawArrays(ctx.LINES, 0, gl.lineCount);
  }
}

function frame() {
  if (gl.dirty && els.gl.clientWidth) {
    resize();
    draw();
    gl.dirty = false;
  }
  if (glMesh.dirty) {
    resizeMesh();
    drawMesh();
    glMesh.dirty = false;
  }
  requestAnimationFrame(frame);
}

function setView(name) {
  if (name === 'fit') { gl.autoFit = true; fitView(); gl.dirty = true; return; }
  gl.autoFit = false;
  if (name === 'top') { gl.view.pitch = 1.5; gl.view.yaw = -Math.PI / 2; }
  if (name === 'front') { gl.view.pitch = 0.02; gl.view.yaw = -Math.PI / 2; }
  if (name === 'side') { gl.view.pitch = 0.02; gl.view.yaw = 0; }
  gl.dirty = true;
}

function bindViewerControls() {
  const c = els.gl;
  let drag = null;
  c.addEventListener('pointerdown', (e) => {
    drag = { x: e.clientX, y: e.clientY, pan: e.shiftKey || e.button === 2 };
    c.setPointerCapture(e.pointerId);
  });
  c.addEventListener('pointermove', (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    drag.x = e.clientX; drag.y = e.clientY;
    if (drag.pan) {
      const { yaw, pitch, dist } = gl.view;
      const right = [-Math.sin(yaw), Math.cos(yaw), 0];
      const upv = [-Math.cos(yaw) * Math.sin(pitch), -Math.sin(yaw) * Math.sin(pitch), Math.cos(pitch)];
      const s = dist * 0.0016;
      for (let k = 0; k < 3; k++) gl.view.target[k] += (-right[k] * dx + upv[k] * dy) * s;
    } else {
      gl.view.yaw += dx * 0.006;
      gl.view.pitch = Math.max(-1.52, Math.min(1.52, gl.view.pitch - dy * 0.006));
    }
    gl.autoFit = false;
    gl.dirty = true;
  });
  c.addEventListener('pointerup', () => { drag = null; });
  c.addEventListener('pointercancel', () => { drag = null; });
  c.addEventListener('wheel', (e) => {
    e.preventDefault();
    gl.view.dist = Math.max(gl.radius * 0.02,
      Math.min(gl.radius * 40, gl.view.dist * Math.exp(e.deltaY * 0.0012)));
    gl.autoFit = false;
    gl.dirty = true;
  }, { passive: false });
  c.addEventListener('contextmenu', (e) => e.preventDefault());
  c.addEventListener('dblclick', () => setView('fit'));

  els.psize.addEventListener('input', () => {
    gl.size = parseFloat(els.psize.value) || 1;
    gl.dirty = true;
  });
  for (const box of [els.showaxes, els.showgrid, els.showcam]) {
    box.addEventListener('change', () => {
      glCameras(box === els.showcam && !els.showcam.checked ? [] : state.cameras);
      gl.dirty = true;
    });
  }
  els.viewsel.querySelectorAll('button').forEach((b) =>
    b.addEventListener('click', () => setView(b.dataset.view)));
}

/* --------------------------------------------------------------------------
 * Orthophoto and elevation panes: wheel zoom, drag pan
 * ------------------------------------------------------------------------ */

function bindPanes() {
  document.querySelectorAll('.zoomable').forEach((pane) => {
    const img = pane.querySelector('img');
    const badge = pane.querySelector('.zoomval');
    const grid = pane.closest('.pane-grid');
    let scale = 1, tx = 0, ty = 0, drag = null;

    const apply = () => {
      img.style.transform = `translate(${tx}px, ${ty}px) scale(${scale})`;
      pane.classList.toggle('zoomed', scale > 1);
      if (badge) badge.textContent = `${Math.round(scale * 100)}%`;
    };
    const reset = () => { scale = 1; tx = 0; ty = 0; apply(); };

    pane.addEventListener('wheel', (e) => {
      e.preventDefault();
      const box = pane.getBoundingClientRect();
      const cx = e.clientX - box.left - box.width / 2;
      const cy = e.clientY - box.top - box.height / 2;
      const next = Math.min(12, Math.max(1, scale * Math.exp(-e.deltaY * 0.0015)));
      if (next === 1) {
        tx = 0; ty = 0;
      } else {
        const k = next / scale;
        tx = cx - (cx - tx) * k;
        ty = cy - (cy - ty) * k;
      }
      scale = next;
      apply();
    }, { passive: false });

    pane.addEventListener('pointerdown', (e) => {
      if (scale === 1 || e.button !== 0) return;
      drag = { x: e.clientX - tx, y: e.clientY - ty };
      pane.setPointerCapture(e.pointerId);
    });
    pane.addEventListener('pointermove', (e) => {
      if (!drag) return;
      tx = e.clientX - drag.x;
      ty = e.clientY - drag.y;
      apply();
    });
    pane.addEventListener('pointerup', () => { drag = null; });
    pane.addEventListener('pointercancel', () => { drag = null; });
    pane.addEventListener('dblclick', reset);

    const expand = pane.querySelector('.expand');
    if (expand && grid) {
      expand.addEventListener('click', (e) => {
        e.stopPropagation();
        const alone = pane.classList.contains('focused-pane');
        grid.querySelectorAll('.pane').forEach((p) => p.classList.remove('focused-pane'));
        grid.classList.toggle('focused', !alone);
        if (!alone) pane.classList.add('focused-pane');
        expand.textContent = alone || !grid.classList.contains('focused') ? '⤢' : '⤡';
      });
    }
  });
}

/* --------------------------------------------------------------------------
 * Tabs
 * ------------------------------------------------------------------------ */

function showTab(name) {
  document.querySelectorAll('.tabs button').forEach((b) =>
    b.classList.toggle('on', b.dataset.tab === name));
  document.querySelectorAll('.tab').forEach((t) =>
    t.classList.toggle('on', t.id === 'tab-' + name));
  if (name === 'model') { resize(); gl.dirty = true; }
  if (name === 'export') {
    resizeMesh();
    glMesh.dirty = true;
    if (state.run) loadMeshInfo();
  }
}

/* --------------------------------------------------------------------------
 * Pipeline stages
 * ------------------------------------------------------------------------ */

function renderStages(active, failed) {
  const at = STAGES.findIndex((s) => s[0] === active);
  const map = state.stages || {};
  els.stages.innerHTML = STAGES.map(([key, label], i) => {
    let frac = 0;
    if (typeof map[key] === 'number') frac = map[key];
    else if (active === 'done') frac = 1;
    else if (at >= 0 && i < at) frac = 1;
    if (frac > 1) frac = 1;
    if (frac < 0) frac = 0;
    let cls = '';
    if (failed && key === active) cls = 'err';
    else if (frac >= 0.999) cls = 'done';
    else if (key === active) cls = 'active';
    const pct = frac >= 0.999 ? '100%'
      : frac > 0.004 ? `${(frac * 100).toFixed(frac < 0.1 ? 1 : 0)}%` : '';
    return `<li class="${cls}"><span class="nm">${label}</span>` +
      `<span class="pc">${pct}</span>` +
      `<span class="sb"><i style="width:${(frac * 100).toFixed(1)}%"></i></span></li>`;
  }).join('');
}

/* --------------------------------------------------------------------------
 * Events from the server (SSE)
 * ------------------------------------------------------------------------ */

function connectEvents() {
  const es = new EventSource('/api/events');
  const online = (ok) => {
    els.serverstate.className = 'link ' + (ok ? 'on' : 'off');
    els.serverstate.innerHTML = `<i></i> ${ok ? 'server online' : 'server offline'}`;
  };
  es.onopen = () => online(true);
  es.onmessage = (ev) => {
    let data;
    try { data = JSON.parse(ev.data); } catch (e) { return; }
        if (data.type === 'progress') {
      setProgress(data.fraction, true);
      els.msg.textContent = data.message;
      if (data.stages) state.stages = data.stages;
      if (!state.stopRequested) {
        setStatus(data.stage, 'run');
        renderStages(data.stage);
      }
      if (data.message && data.message !== state.lastMsg) {
        state.lastMsg = data.message;
        logLine(`[${data.stage}] ${data.message}`);
      }
      startLivePoll();
    } else if (data.type === 'state') {
      if (data.stages) state.stages = data.stages;
      if (data.running) {
        state.running = true;
        if (data.run && data.run !== state.run) state.run = data.run;
        startLivePoll();
        if (!state.stopRequested) {
          setStatus(data.stage || 'run', 'run');
          renderStages(data.stage);
        }
        setProgress(data.fraction, true);
        els.msg.textContent = data.message || '';
        setRunningUI(true);
        if (!state.ticker) startClock();
      } else if (data.stage === 'done') {
        state.running = false;
        setRunningUI(false);
        setStatus('done', 'ok');
        if (state.report) {
          renderStages('done');
          setProgress(1, false);
        }
      } else if (data.stage === 'stopped') {
        state.running = false;
        state.stopRequested = false;
        setRunningUI(false);
        setStatus('stopped', 'stop');
      }
    } else if (data.type === 'mesh') {
      meshEvent(data);
    } else if (data.type === 'done') {
      state.running = false;
      stopLivePoll();
      setStatus('done', 'ok');
      setProgress(1, true);
      setTimeout(() => els.strip.classList.remove('on'), 1500);
      els.msg.textContent = `finished in ${fmt(data.report.seconds, 0)} s`;
      state.stopRequested = false;
      setRunningUI(false);
      stopClock();
      renderStages('done');
      logLine('reconstruction finished', 'd');
      loadLists().then(() => selectRun(data.run));
    } else if (data.type === 'stopped') {
      state.running = false;
      stopLivePoll();
      state.stopRequested = false;
      setRunningUI(false);
      setStatus('stopped', 'stop');
      setProgress(0, false);
      stopClock();
      els.msg.textContent = 'stopped by user';
      const activeStage = els.stages.querySelector('li.active');
      if (activeStage) activeStage.className = 'stop';
      logLine('run stopped by user', 'e');
    } else if (data.type === 'error') {
      state.running = false;
      stopLivePoll();
      state.stopRequested = false;
      setStatus('error', 'err');
      setProgress(0, false);
      setRunningUI(false);
      stopClock();
      els.msg.textContent = data.message;
      renderStages(state.report ? 'dense' : 'sfm', true);
      logLine('error: ' + data.message, 'e');
      if (data.trace) console.error(data.trace);
    }
  };
  es.onerror = () => {
    online(false);
    setStatus('offline', 'err');
    es.close();
    setTimeout(connectEvents, 2500);
  };
}

/* --------------------------------------------------------------------------
 * Browser upload: the photos live in this page until a run starts
 * ------------------------------------------------------------------------ */

const IMAGE_RE = /\.(jpe?g|png|tiff?|bmp|webp)$/i;
const MB = 1048576;

function addFiles(list) {
  const known = new Set(state.uploadFiles.map((f) => `${f.name}:${f.size}`));
  let added = 0;
  for (const f of list) {
    if (!(f.type.startsWith('image/') || IMAGE_RE.test(f.name))) continue;
    const key = `${f.name}:${f.size}`;
    if (known.has(key)) continue;
    known.add(key);
    state.uploadFiles.push(f);
    added += 1;
  }
  if (added) renderUpload();
}

function clearUpload() {
  state.uploadFiles = [];
  renderUpload();
}

function imageDims(file) {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => { resolve([img.naturalWidth, img.naturalHeight]); URL.revokeObjectURL(url); };
    img.onerror = () => { resolve(null); URL.revokeObjectURL(url); };
    img.src = url;
  });
}

async function checkSizes(files) {
  const token = ++state.sizeToken;
  const dims = new Set();
  for (const f of files.slice(0, 12)) {
    const d = await imageDims(f);
    if (token !== state.sizeToken) return;
    if (d) dims.add(d.join('x'));
    if (dims.size > 1) break;
  }
  if (dims.size > 1) {
    els.upmeta.textContent = 'warning: the images do not all have the same size';
    els.upmeta.classList.add('warn');
  }
}

function renderUpload() {
  const files = state.uploadFiles;
  for (const url of state.uploadUrls) URL.revokeObjectURL(url);
  state.uploadUrls = [];
  els.uplist.innerHTML = '';

  for (const f of files.slice(0, 5)) {
    const url = URL.createObjectURL(f);
    state.uploadUrls.push(url);
    const cell = document.createElement('div');
    cell.className = 'upthumb';
    cell.title = f.name;
    cell.innerHTML = `<img src="${url}" alt="">`;
    els.uplist.appendChild(cell);
  }
  if (files.length > 5) {
    const cell = document.createElement('div');
    cell.className = 'upthumb more';
    cell.textContent = `+${files.length - 5}`;
    els.uplist.appendChild(cell);
  }

  els.uplist.hidden = !files.length;
  els.upnameField.hidden = !files.length;
  els.upclear.hidden = !files.length;
  els.upcount.textContent = files.length;
  els.upmeta.classList.remove('warn');
  if (!files.length) {
    els.upmeta.textContent = 'photos stay in this browser until you start a reconstruction';
  } else {
    const bytes = files.reduce((sum, f) => sum + f.size, 0);
    els.upmeta.textContent = `${files.length} images · ${(bytes / MB).toFixed(1)} MB held in this browser`;
  }
  els.run.textContent = files.length ? 'Upload images' : 'Run reconstruction';
  els.runhint.textContent = files.length
    ? 'upload first; then mark objects or run'
    : '';
  if (files.length > 1) checkSizes(files);
}

function setUploadProgress(fraction, text) {
  if (fraction == null) {
    els.upbar.hidden = true;
    els.upfill.style.width = '0%';
    return;
  }
  els.upbar.hidden = false;
  els.upfill.style.width = `${Math.round(fraction * 100)}%`;
  if (text) els.msg.textContent = text;
}

function sendFile(url, file, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', url);
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && e.total) onProgress(e.loaded / e.total);
    };
    xhr.onload = () => {
      state.currentXhr = null;
      if (xhr.status >= 200 && xhr.status < 300) return resolve();
      let msg = `upload failed (${xhr.status})`;
      try { msg = JSON.parse(xhr.responseText).error || msg; } catch (e) { /* not json */ }
      reject(new Error(msg));
    };
    xhr.onerror = () => reject(new Error('the local server closed the connection'));
    xhr.onabort = () => reject(new Error('upload stopped'));
    state.currentXhr = xhr;
    xhr.send(file);
  });
}

async function uploadImages() {
  const files = state.uploadFiles.slice();
  if (!files.length) return null;
  state.uploading = true;
  state.stopUpload = false;
  setRunningUI(true);
  setStatus('upload', 'run');
  startClock();
  setProgress(0, true);
  const name = (els.upname.value || '').trim() || 'upload';
  try {
    const begin = await (await api('/api/upload/begin', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name }),
    })).json();
    let done = 0;
    for (const file of files) {
      if (state.stopUpload) throw new Error('upload stopped');
      await sendFile(
        `/api/upload/file?folder=${encodeURIComponent(begin.folder)}` +
        `&name=${encodeURIComponent(file.name)}`,
        file,
        (part) => {
          const pct = (done + part) / files.length;
          setUploadProgress(pct, `uploading ${done + 1} / ${files.length}: ${file.name}`);
          setProgress(pct, true);
        },
      );
      done += 1;
      setUploadProgress(done / files.length, `uploaded ${done} / ${files.length}`);
      setProgress(done / files.length, true);
    }
    const fin = await (await api(`/api/upload/finish?folder=${encodeURIComponent(begin.folder)}`,
      { method: 'POST' })).json();
    logLine(`uploaded ${fin.images} image${fin.images === 1 ? '' : 's'} to ${fin.folder}`, 'd');
    clearUpload();
    await loadLists();
    els.dataset.value = fin.dataset;
    updateDatasetMeta();
    setUploadProgress(null);
    state.uploading = false;
    setRunningUI(false);
    return fin.dataset;
  } catch (e) {
    state.uploading = false;
    setRunningUI(false);
    setUploadProgress(null);
    setProgress(0, false);
    stopClock();
    const stopped = /stopped/i.test(e.message);
    setStatus(stopped ? 'stopped' : 'error', stopped ? 'stop' : 'err');
    els.msg.textContent = stopped ? 'upload stopped by user' : e.message;
    els.upmeta.textContent = stopped ? 'upload stopped by user' : 'upload failed: ' + e.message;
    els.upmeta.classList.toggle('warn', !stopped);
    logLine(stopped ? 'upload stopped by user' : 'upload failed: ' + e.message, 'e');
    return null;
  }
}

/* --------------------------------------------------------------------------
 * Object hints: mark the same object in two or more photos
 * ------------------------------------------------------------------------ */

let hintRequest = 0;
let hintImageToken = 0;
let hintOpenedAt = 0;

function hintSay(text, warn) {
  if (!els.hintstatus) return;
  els.hintstatus.textContent = text;
  els.hintstatus.classList.toggle('warn', !!warn);
}

async function refreshHints(force) {
  const ds = els.dataset.value;
  const token = ++hintRequest;
  if (!ds) {
    state.hints = { objects: [] };
    state.hintImages = [];
    state.hintLoadedFor = null;
    renderHints();
    return;
  }
  if (!force && state.hintLoadedFor === ds) { renderHints(); return; }
  try {
    const d = await getJSON(`/api/hints?dataset=${encodeURIComponent(ds)}`);
    if (token !== hintRequest) return;
    state.hints = { objects: d.objects || [] };
    state.hintImages = d.images || [];
    state.hintLoadedFor = ds;
    state.hintError = null;
  } catch (e) {
    if (token !== hintRequest) return;
    state.hints = { objects: [] };
    state.hintImages = [];
    state.hintLoadedFor = ds;
    state.hintError = e && e.message ? e.message : 'request failed';
  }
  renderHints();
}

function renderHints() {
  const objs = state.hints.objects || [];
  els.hintcount.textContent = objs.length;
  els.hintclear.hidden = !objs.length;
  els.hintopen.disabled = state.running || !els.dataset.value;
  els.hintlist.innerHTML = '';
  if (!objs.length) {
    els.hintlist.innerHTML = '<div class="empty">no objects marked</div>';
  }
  for (const o of objs) {
    const row = document.createElement('div');
    row.className = 'hintchip';
    const n = (o.regions || []).length;
    row.innerHTML = `<span class="hn">${escapeHtml(o.name)}</span>` +
      `<span class="hc">${n} photo${n === 1 ? '' : 's'}${n < 2 ? ' · needs 2' : ''}</span>` +
      `<button type="button" title="remove this object">×</button>`;
    row.querySelector('button').addEventListener('click', () => removeHint(o.name));
    els.hintlist.appendChild(row);
  }
  renderHintObjects();
  updateHintAdd();
}

function renderHintObjects() {
  const objs = state.hints.objects || [];
  els.hintobjects.innerHTML = '';
  if (!objs.length) {
    els.hintobjects.textContent = 'no boxes saved yet';
  } else {
    for (const o of objs) {
      const n = (o.regions || []).length;
      const line = document.createElement('div');
      line.textContent = `${o.name} · ${n} photo${n === 1 ? '' : 's'}${n < 2 ? ' (needs 2)' : ''}`;
      els.hintobjects.appendChild(line);
    }
  }
  els.hintnames.innerHTML = '';
  for (const o of objs) {
    const op = document.createElement('option');
    op.value = o.name;
    els.hintnames.appendChild(op);
  }
}

async function saveHints(objects, clear) {
  const ds = els.dataset.value;
  if (!ds) { hintSay('choose an image set first', true); return false; }
  try {
    const d = await (await api('/api/hints', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dataset: ds, objects, clear: !!clear }),
    })).json();
    state.hints = { objects: d.objects || [] };
    state.hintLoadedFor = ds;
    const entry = state.datasets.find((x) => x.id === ds);
    if (entry) entry.hints = state.hints.objects.length;
    renderHints();
    updateDatasetMeta();
    return true;
  } catch (e) {
    hintSay('could not save: ' + e.message, true);
    return false;
  }
}

async function removeHint(name) {
  const objects = (state.hints.objects || []).filter(
    (o) => o.name.toLowerCase() !== String(name).toLowerCase());
  await saveHints(objects, !objects.length);
  drawHintCanvas();
}

async function clearHints() {
  if (!window.confirm('remove all object hints?')) return;
  await saveHints([], true);
  state.hintBox = null;
  drawHintCanvas();
}

async function openHints() {
  if (!els.dataset.value) {
    els.msg.textContent = 'choose an image set first';
    return;
  }
  await refreshHints(true);
  if (!state.hintImages.length) {
    els.msg.textContent = state.hintError
      ? 'cannot read this image set: ' + state.hintError
      : 'this image set has no images';
    return;
  }
  state.hintIndex = 0;
  state.hintBox = null;
  state.hintDrag = null;
  state.hintImg = null;
  els.hintname.value = '';
  hintSay('drag a box, type a name, then press Enter');
  els.hintmodal.classList.add('on');
  hintOpenedAt = Date.now();
  loadHintImage();
  setTimeout(() => els.hintname.focus(), 60);
}

function closeHints() {
  els.hintmodal.classList.remove('on');
  state.hintBox = null;
  state.hintDrag = null;
  state.hintImg = null;
  const ctx = els.hintcanvas.getContext('2d');
  ctx.clearRect(0, 0, els.hintcanvas.width, els.hintcanvas.height);
}

function loadHintImage() {
  const list = state.hintImages;
  if (!list.length) return;
  state.hintImg = null;
  state.hintBox = null;
  state.hintDrag = null;
  els.hintadd.disabled = true;
  const ctx = els.hintcanvas.getContext('2d');
  ctx.clearRect(0, 0, els.hintcanvas.width, els.hintcanvas.height);
  state.hintIndex = Math.max(0, Math.min(state.hintIndex, list.length - 1));
  const item = list[state.hintIndex];
  els.hintimage.textContent = `${state.hintIndex + 1} / ${list.length} · ${item.name}`;
  const token = ++hintImageToken;
  const img = new Image();
  img.onload = () => {
    if (token !== hintImageToken) return;
    state.hintImg = img;
    const c = els.hintcanvas;
    const scale = Math.min(1, 1000 / img.naturalWidth, 680 / img.naturalHeight);
    c.width = Math.max(1, Math.round(img.naturalWidth * scale));
    c.height = Math.max(1, Math.round(img.naturalHeight * scale));
    drawHintCanvas();
  };
  img.onerror = () => {
    if (token !== hintImageToken) return;
    state.hintImg = null;
    drawHintCanvas();
    hintSay('cannot load this image', true);
  };
  img.src = item.url;
}

const HINT_COLORS = ['#6edcff', '#ffb454', '#9cff8f', '#ff7ad9',
                     '#ffe36e', '#b79cff', '#ff9c9c', '#7affd4'];

function drawHintCanvas() {
  const c = els.hintcanvas;
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  if (!state.hintImg) return;
  ctx.drawImage(state.hintImg, 0, 0, c.width, c.height);
  const item = state.hintImages[state.hintIndex];
  const current = els.hintname.value.trim().toLowerCase();
  if (item) {
    (state.hints.objects || []).forEach((o, idx) => {
      const saved = (o.regions || []).find((r) => r.image === item.name);
      if (!saved) return;
      const color = HINT_COLORS[idx % HINT_COLORS.length];
      const x = saved.x * c.width;
      const y = saved.y * c.height;
      const w = saved.w * c.width;
      const h = saved.h * c.height;
      const active = !!current && o.name.toLowerCase() === current;
      const n = (o.regions || []).length;
      const label = `${o.name}${n < 2 ? ' · 1 photo' : ''}`;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = active ? 3 : 2;
      ctx.setLineDash(active ? [] : [6, 4]);
      ctx.strokeRect(x, y, w, h);
      ctx.font = '600 12px Inter, system-ui, sans-serif';
      const lw = Math.max(28, ctx.measureText(label).width + 10);
      const ly = y > 20 ? y - 18 : y + 2;
      ctx.fillStyle = 'rgba(12, 16, 24, 0.85)';
      ctx.fillRect(x, ly, lw, 18);
      ctx.fillStyle = color;
      ctx.fillText(label, x + 5, ly + 13);
      ctx.restore();
    });
  }
  if (state.hintBox) {
    const b = state.hintBox;
    const x = b.x * c.width;
    const y = b.y * c.height;
    const w = b.w * c.width;
    const h = b.h * c.height;
    ctx.save();
    ctx.fillStyle = 'rgba(255, 180, 80, 0.18)';
    ctx.strokeStyle = '#ffb454';
    ctx.lineWidth = 2;
    ctx.fillRect(x, y, w, h);
    ctx.strokeRect(x, y, w, h);
    ctx.fillStyle = 'rgba(255, 180, 80, 0.9)';
    ctx.fillRect(x - 3, y - 3, 6, 6);
    ctx.fillRect(x + w - 3, y - 3, 6, 6);
    ctx.fillRect(x - 3, y + h - 3, 6, 6);
    ctx.fillRect(x + w - 3, y + h - 3, 6, 6);
    ctx.restore();
  }
}

function hintPoint(e) {
  const c = els.hintcanvas;
  const r = c.getBoundingClientRect();
  const x = (e.clientX - r.left) * (c.width / Math.max(1, r.width));
  const y = (e.clientY - r.top) * (c.height / Math.max(1, r.height));
  return { x: Math.max(0, Math.min(c.width, x)),
           y: Math.max(0, Math.min(c.height, y)) };
}

function setHintBox() {
  const d = state.hintDrag;
  if (!d) return;
  const c = els.hintcanvas;
  const x = Math.min(d.x0, d.x1);
  const y = Math.min(d.y0, d.y1);
  const w = Math.abs(d.x1 - d.x0);
  const h = Math.abs(d.y1 - d.y0);
  state.hintBox = { x: x / c.width, y: y / c.height,
                    w: w / c.width, h: h / c.height };
  drawHintCanvas();
  updateHintAdd();
}

function hintDown(e) {
  if (state.hintSaving || !state.hintImg) return;
  e.preventDefault();
  const p = hintPoint(e);
  state.hintDrag = { x0: p.x, y0: p.y, x1: p.x, y1: p.y };
  els.hintcanvas.setPointerCapture(e.pointerId);
}

function hintMove(e) {
  if (!state.hintDrag) return;
  e.preventDefault();
  const p = hintPoint(e);
  state.hintDrag.x1 = p.x;
  state.hintDrag.y1 = p.y;
  setHintBox();
}

function hintUp(e) {
  if (!state.hintDrag) return;
  e.preventDefault();
  setHintBox();
  state.hintDrag = null;
  if (state.hintBox && (state.hintBox.w < 0.01 || state.hintBox.h < 0.01 ||
                        state.hintBox.w * els.hintcanvas.width < 8 ||
                        state.hintBox.h * els.hintcanvas.height < 8)) {
    state.hintBox = null;
    hintSay('the box is too small; drag a larger one', true);
  }
  drawHintCanvas();
  updateHintAdd();
}

function stepHint(delta) {
  if (state.hintSaving || !state.hintImages.length) return;
  const n = state.hintImages.length;
  state.hintIndex = (state.hintIndex + delta + n) % n;
  state.hintBox = null;
  state.hintDrag = null;
  hintSay('drag a box, type a name, then press Enter');
  loadHintImage();
}

function updateHintAdd() {
  els.hintadd.disabled = state.running || state.hintSaving || !state.hintBox ||
                         !els.hintname.value.trim();
}

function setHintBusy(busy) {
  state.hintSaving = busy;
  els.hintprev.disabled = busy;
  els.hintnext.disabled = busy;
  els.hintname.disabled = busy;
  els.hintcanvas.style.pointerEvents = busy ? 'none' : '';
  updateHintAdd();
}

async function saveCurrentHint() {
  if (state.hintSaving) return;
  const name = els.hintname.value.trim();
  if (!name) { hintSay('type a name for the object', true); return; }
  if (!state.hintBox) { hintSay('drag a box around the object first', true); return; }
  const item = state.hintImages[state.hintIndex];
  if (!item) return;
  const objects = JSON.parse(JSON.stringify(state.hints.objects || []));
  let obj = objects.find((o) => o.name.toLowerCase() === name.toLowerCase());
  if (!obj) { obj = { name, regions: [] }; objects.push(obj); }
  const replacing = (obj.regions || []).some((r) => r.image === item.name);
  if (replacing && !window.confirm(
      `"${name}" already has a box on this photo. Replace it?`)) return;
  obj.regions = (obj.regions || []).filter((r) => r.image !== item.name);
  obj.regions.push({ image: item.name, ...state.hintBox });
  const index = state.hintIndex;
  setHintBusy(true);
  hintSay('saving box …');
  const ok = await saveHints(objects);
  setHintBusy(false);
  if (!ok) return;
  if (state.hintIndex !== index) { drawHintCanvas(); return; }
  state.hintBox = null;
  els.hintname.value = '';
  hintSay(replacing
    ? 'box replaced for this name and photo; draw another box with a new name'
    : 'box saved; draw the next box on this photo with a new name, or press next');
  drawHintCanvas();
  updateHintAdd();
  els.hintname.focus();
}

/* --------------------------------------------------------------------------
 * Live camera
 * ------------------------------------------------------------------------ */

const cam = {
  active: false, stream: null, timer: 0, poll: 0, run: null, build: 0,
  tracked: 0, cloud: 0, queue: [], sending: false, stopping: false, canvas: null,
};

function camSay(text, warn) {
  els.livestatus.textContent = text;
  els.livestatus.classList.toggle('warn', !!warn);
}

async function startCamera() {
  if (cam.active) return;
  camSay('starting the camera …');
  let info;
  try {
    info = await (await api('/api/live/start', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}',
    })).json();
  } catch (e) {
    camSay(`cannot start camera mode: ${e.message}`, true);
    return;
  }
  cam.run = info.run;
  cam.build = 0;
  let stream = null;
  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('this browser has no camera access');
    }
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false,
    });
  } catch (e) {
    await api('/api/live/stop', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}',
    }).catch(() => {});
    camSay(`camera not available: ${e.message}`, true);
    return;
  }
  cam.stream = stream;
  cam.active = true;
  els.livevideo.srcObject = stream;
  els.livevideo.classList.add('on');
  els.livestart.hidden = true;
  els.livecapture.disabled = false;
  els.livestop.hidden = false;
  cam.build = 0;
  cam.tracked = 0;
  cam.cloud = 0;
  cam.queue.length = 0;
  camSay('move slowly; every frame is saved and the camera is tracked');
  armCameraTimer();
  cam.poll = setInterval(pollCamera, 1000);
  pollCamera();
}

function closeCameraUI(message, warn) {
  cam.active = false;
  if (cam.timer) clearInterval(cam.timer);
  cam.timer = 0;
  if (cam.poll) clearInterval(cam.poll);
  cam.poll = 0;
  if (cam.stream) cam.stream.getTracks().forEach((t) => t.stop());
  cam.stream = null;
  cam.queue.length = 0;
  els.livevideo.srcObject = null;
  els.livevideo.classList.remove('on');
  els.livestart.hidden = false;
  els.livestart.disabled = false;
  els.livecapture.disabled = true;
  els.livestop.hidden = true;
  camSay(message, warn);
}

function armCameraTimer() {
  if (cam.timer) clearInterval(cam.timer);
  cam.timer = 0;
  if (cam.active && els.liveauto.checked) {
    cam.timer = setInterval(() => grabFrame(), 250);
  }
}

async function stopCamera() {
  if (cam.stopping) return;
  if (!cam.active && !cam.run) return;
  cam.stopping = true;
  const run = cam.run;
  if (cam.timer) clearInterval(cam.timer);
  cam.timer = 0;
  // let the frames already captured reach the server before stopping
  const until = Date.now() + 6000;
  while (cam.active && (cam.sending || cam.queue.length) && Date.now() < until) {
    await new Promise((r) => setTimeout(r, 100));
  }
  closeCameraUI('stopping the camera …');
  let s = null;
  try {
    s = await (await api('/api/live/stop', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}',
    })).json();
  } catch (e) { /* the server may already be gone */ }
  cam.run = null;
  if (s && s.finalizing) {
    els.livestart.disabled = true;
    camSay(`final model from ${s.final_from || s.frames} frames is building …`);
    watchFinal(run);
  } else {
    camSay('camera stopped; the last model stays in Results');
    if (run && s && s.build) refreshLiveRun(run);
  }
  cam.stopping = false;
}

async function refreshLiveRun(run) {
  setCloudKind('sparse');
  await loadLists();
  if (state.run !== run) {
    await selectRun(run);
  } else {
    gl.autoFit = false;
    await Promise.all([loadCloud(), loadCameras(), loadReport(), loadInfo()]);
  }
}

async function watchFinal(run) {
  // a final pass over 120 frames can take many minutes on a busy computer
  for (let i = 0; i < 1200; i++) {
    let s;
    try { s = await getJSON('/api/live/status'); } catch (e) {
      els.livestart.disabled = false;
      return;
    }
    if (s.finalizing) {
      if (i && i % 40 === 0) {
        camSay(`final model is still building … (${Math.round(i * 1.5 / 60)} min)`);
      }
      await new Promise((r) => setTimeout(r, 1500));
      continue;
    }
    els.livestart.disabled = false;
    if (s.error) camSay(`the final pass failed; the live model stays (${s.error})`, true);
    else camSay(`final model: ${s.registered} cameras from ${s.final_from || s.frames} frames`);
    await refreshLiveRun(run || s.run);
    return;
  }
  els.livestart.disabled = false;
  camSay('the final model is still building; open the run again from Results', true);
}

function grabFrame() {
  if (!cam.active) return;
  const v = els.livevideo;
  if (!v.videoWidth || !v.videoHeight) return;
  // one fixed size for every frame, cropped like the preview; a phone
  // rotation then does not change the image size under the reconstruction
  const W = 960, H = 720;
  const s = Math.max(W / v.videoWidth, H / v.videoHeight);
  const sw = W / s, sh = H / s;
  const c = cam.canvas || (cam.canvas = document.createElement('canvas'));
  c.width = W; c.height = H;
  c.getContext('2d').drawImage(v, (v.videoWidth - sw) / 2, (v.videoHeight - sh) / 2,
                             sw, sh, 0, 0, W, H);
  c.toBlob((blob) => {
    if (!blob || !cam.active) return;
    cam.queue.push(blob);
    if (cam.queue.length > 40) cam.queue.shift();
    pumpFrames();
  }, 'image/jpeg', 0.86);
}

async function pumpFrames() {
  if (cam.sending) return;
  cam.sending = true;
  try {
    while (cam.active && cam.queue.length) {
      const blob = cam.queue.shift();
      try {
        const r = await fetch('/api/live/frame', {
          method: 'POST', headers: { 'Content-Type': 'image/jpeg' }, body: blob,
        });
        const d = await r.json();
        if (!r.ok) throw new Error(d.error || 'frame rejected');
        els.livecount.textContent = d.frames;
      } catch (e) {
        if (cam.active) camSay(`frame not saved: ${e.message}`, true);
        if (/scan is full/i.test(e.message)) {
          closeCameraUI(e.message, true);
          api('/api/live/stop', {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}',
          }).catch(() => {});
          break;
        }
      }
    }
  } finally {
    cam.sending = false;
  }
}

async function pollCamera() {
  let s;
  try { s = await getJSON('/api/live/status'); } catch (e) { return; }
  if (!s.active) {
    if (cam.active) {
      cam.run = null;
      closeCameraUI('the camera session ended; press Start camera to begin again', true);
    }
    return;
  }
  if (!cam.active) return;
  els.livecount.textContent = s.frames || 0;
  const bits = [`${s.frames || 0} frames`];
  if (s.tracked) bits.push(`${s.tracked} camera poses`);
  if (s.points) bits.push(`${fmt(s.points, 0)} points`);
  camSay(bits.join(' · '));
  if (s.tracking && /lost/.test(s.tracking)) camSay(s.tracking, true);
  if (s.building && !s.build) camSay(`building the first model from ${s.keyframes || s.frames} keyframes …`);
  if (s.error && !s.build) camSay(`no model yet: ${s.error}`, true);
  if (s.build > cam.build && s.run) {
    cam.build = s.build;
    cam.tracked = s.tracked || 0;
    cam.cloud = s.cloud || 0;
    const entry = state.runs.find((r) => r.id === s.run);
    if (entry) {
      entry.registered = s.registered;
      entry.images = s.frames;
      entry.points = s.points;
      entry.seconds = s.seconds;
      renderRuns();
    }
    if (state.run !== s.run) {
      await loadLists();
      setCloudKind('sparse');
      await selectRun(s.run);
    } else {
      gl.autoFit = false;
      await Promise.all([loadCloud(), loadCameras(), loadReport(), loadInfo()]);
    }
  } else if (s.cloud > cam.cloud) {
    cam.cloud = s.cloud;
    cam.tracked = s.tracked || 0;
    gl.autoFit = false;
    await Promise.all([loadCloud(), loadCameras(), loadReport(), loadInfo()]);
  } else if (s.tracked !== cam.tracked) {
    cam.tracked = s.tracked || 0;
    await loadCameras();
  }
}

/* --------------------------------------------------------------------------
 * Start a reconstruction
 * ------------------------------------------------------------------------ */

async function startRun() {
  if (state.uploading) return;
  els.log.innerHTML = '';
  let ds = els.dataset.value;
  if (state.uploadFiles.length) {
    ds = await uploadImages();
    if (!ds) return;
    setStatus('ready', 'ok');
    els.msg.textContent = 'images uploaded; mark object hints or press Run reconstruction';
    els.runhint.textContent = 'optional: mark the same object in two or more photos';
    logLine('images uploaded; object hints can be marked before the run', 'd');
    refreshHints(true);
    return;
  }
  if (!ds) return;
  const maxImages = parseInt(els.maximages.value, 10);
  const markerSize = parseFloat(els.markersize.value);
  const body = {
    dataset: ds,
    quality: state.quality,
    threads: parseInt(els.threads.value, 10) || 0,
    run_dense: els['opt-dense'].checked,
    run_ortho: els['opt-ortho'].checked,
    run_dfm: els['opt-dfm'].checked,
    evaluate: els['opt-eval'].checked,
  };
  if (Number.isFinite(maxImages) && maxImages > 0) body.max_images = maxImages;
  if (Number.isFinite(markerSize) && markerSize > 0) {
    body.marker_size = markerSize;
    body.marker_dict = els.markerdict.value;
  }
  if (els['opt-stereo'].checked) {
    const stereoDist = parseFloat(els.stereodist.value);
    if (!(Number.isFinite(stereoDist) && stereoDist > 0)) {
      setStatus('error', 'err');
      els.msg.textContent = 'stereo photos need the camera distance in metres';
      logLine('stereo photos need the camera distance in metres', 'e');
      return;
    }
    body.stereo_distance = stereoDist;
  }

  state.stopRequested = false;
  state.stages = {};
  state.lastMsg = '';
  state.live = { sparse: false, dense: false, ortho: false };
  state.info = null;
  gl.autoFit = true;
  clearLiveView();
  els.gallery.innerHTML = '<div class="empty">loading images …</div>';
  setRunningUI(true);
  setProgress(0, true);
  startClock();
  setStatus('start', 'run');
  renderStages('load');
  try {
    const r = await (await api('/api/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    })).json();
    state.run = r.run;
    logLine(`started ${ds.split('/').slice(-2, -1)[0]} · ${state.quality} quality`);
  } catch (e) {
    setRunningUI(false);
    stopClock();
    setStatus('error', 'err');
    renderStages('load', true);
    logLine(e.message, 'e');
    els.msg.textContent = e.message;
  }
}

async function stopRun() {
  if (state.uploading) {
    state.stopUpload = true;
    if (state.currentXhr) state.currentXhr.abort();
    return;
  }
  if (!state.running || state.stopRequested) return;
  state.stopRequested = true;
  els.stop.disabled = true;
  setStatus('stopping', 'stop');
  els.msg.textContent = 'stopping the run …';
  logLine('stop requested', 'e');
  try {
    await api('/api/stop', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: '{}',
    });
  } catch (e) {
    state.stopRequested = false;
    els.stop.disabled = false;
    setStatus('run', 'run');
    logLine('could not stop: ' + e.message, 'e');
  }
}

/* --------------------------------------------------------------------------
 * Live preview while a reconstruction runs
 * ------------------------------------------------------------------------ */

let liveTimer = 0;

function startLivePoll() {
  if (liveTimer) return;
  liveTimer = setInterval(pollLive, 2500);
  pollLive();
}

function stopLivePoll() {
  if (liveTimer) clearInterval(liveTimer);
  liveTimer = 0;
}

function clearLiveView() {
  state.report = null;
  state.info = null;
  state.points = 0;
  state.cameras = [];
  glCloud(new Float32Array(0), new Uint8Array(0));
  glCameras([]);
  renderCameraTable();
  renderMetrics();
  renderReport();
  renderTopStats();
  updateHud();
  els.overlay.textContent = 'building the model …';
  for (const id of ['img-ortho', 'img-hill', 'img-dsm', 'img-conf']) {
    els[id].removeAttribute('src');
  }
}

function setCloudKind(kind) {
  state.cloudKind = kind;
  els.cloudsel.querySelectorAll('button').forEach((b) =>
    b.classList.toggle('on', b.dataset.kind === kind));
}

async function pollLive() {
  if (!state.running || !state.run) {
    stopLivePoll();
    return;
  }
  let info;
  try {
    info = await getJSON(`/api/runinfo?run=${encodeURIComponent(state.run)}`);
  } catch (e) {
    return;
  }
  if (!state.running) return;
  liveUpdate(info);
}

function liveUpdate(info) {
  const labels = new Set((info.products || []).map((p) => p.label));
  const images = info.images || [];
  if (images.length && !(state.info && (state.info.images || []).length)) {
    state.info = { images, products: info.products || [] };
    renderGallery();
  }
  const base = `/files/${state.run}`;
  const t = Date.now();

  if (!state.live.sparse && labels.has('Sparse cloud (PLY)')) {
    state.live.sparse = true;
    gl.autoFit = true;
    setCloudKind('sparse');
    loadCloud();
    loadCameras();
    logLine('live preview: sparse cloud and camera poses', 'd');
  }
  if (!state.live.dense && labels.has('Dense cloud (PLY)')) {
    state.live.dense = true;
    gl.autoFit = true;
    setCloudKind('dense');
    loadCloud();
    loadCameras();
    logLine('live preview: dense cloud', 'd');
  }
  if (!state.live.ortho && labels.has('Orthophoto (PNG)')) {
    state.live.ortho = true;
    els['img-ortho'].src = `${base}/ortho/orthophoto.png?t=${t}`;
    els['img-hill'].src = `${base}/ortho/hillshade.png?t=${t}`;
    els['img-dsm'].src = `${base}/ortho/dsm.png?t=${t}`;
    els['img-conf'].src = `${base}/ortho/orthophoto_confidence.png?t=${t}`;
    logLine('live preview: orthophoto and elevation model', 'd');
  }
  if (state.live.dense || state.live.sparse) updateHud();
}

/* --------------------------------------------------------------------------
 * Export tab: build a mesh, clean it up, export it
 * ------------------------------------------------------------------------ */

function renderMeshOptions() {
  els.meshtype.querySelectorAll('button').forEach((b) =>
    b.classList.toggle('on', b.dataset.mode === state.mesh.mode));
  els.meshlod.querySelectorAll('button').forEach((b) =>
    b.classList.toggle('on', b.dataset.lod === state.mesh.detail));
  els.meshsmoothv.textContent = state.mesh.smooth;
  if (!state.mesh.info && !state.mesh.busy) {
    els.meshhint.textContent = 'choose a result, then build the mesh';
    els.meshhint.classList.remove('warn');
  }
}

function renderMeshInfo() {
  const info = state.mesh.info;
  const files = (info && info.files) || [];
  if (!files.length) {
    els.exportfiles.innerHTML = '<div class="empty">no mesh yet</div>';
  } else {
    els.exportfiles.innerHTML = files.map((f) => {
      const parts = String(f.label || 'file').split(' ');
      const fmtTag = parts.shift();
      return `<a class="exportfile" href="${f.url}" download="${f.path.split('/').pop()}">` +
        `<span class="fmt">${escapeHtml(fmtTag)}</span>` +
        `<span class="lbl">${escapeHtml(parts.join(' ') || 'mesh')}</span>` +
        `<span class="sz">${fmtBytes(f.bytes)}</span><span class="dl">↓</span></a>`;
    }).join('');
  }
  if (!info) {
    els.meshhud.textContent = '';
    if (!state.mesh.busy) renderMeshOptions();
    return;
  }
  const bits = [
    `${info.mode} ${info.detail}`,
    `${fmt(info.vertices, 0)} vertices`,
    `${fmt(info.triangles, 0)} triangles`,
    info.watertight ? 'closed, watertight' : `${fmt(info.open_edges, 0)} open edges`,
  ];
  if (info.nonmanifold_edges) bits.push(`${fmt(info.nonmanifold_edges, 0)} non-manifold edges`);
  if (info.pieces_removed) bits.push(`${fmt(info.pieces_removed, 0)} small pieces removed`);
  bits.push(`built in ${fmt(info.seconds, 0)} s`);
  els.meshhint.textContent = bits.join(' · ');
  els.meshhint.classList.toggle('warn', info.mode === 'solid' && !info.watertight);
  els.meshhud.textContent = `${info.mode} mesh · ${fmt(info.triangles, 0)} triangles\n` +
    `size ${(info.size || []).map((v) => fmt(v, 2)).join(' × ')}`;
}

async function loadMeshInfo() {
  if (!state.run) {
    state.mesh.info = null;
    state.mesh.preview = false;
    clearMeshPreview();
    renderMeshInfo();
    return;
  }
  try {
    const data = await getJSON(`/api/meshinfo?run=${encodeURIComponent(state.run)}`);
    state.mesh.info = data.mesh || null;
    state.mesh.preview = !!data.preview;
  } catch (e) {
    state.mesh.info = null;
    state.mesh.preview = false;
  }
  renderMeshInfo();
  loadMeshPreview(false);
}

async function buildMesh() {
  if (!state.run) {
    els.meshhint.textContent = 'choose a result first';
    els.meshhint.classList.add('warn');
    return;
  }
  if (state.mesh.busy) return;
  els.meshhint.textContent = 'starting the mesh build …';
  els.meshhint.classList.remove('warn');
  try {
    await api('/api/mesh', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        run: state.run,
        mode: state.mesh.mode,
        detail: state.mesh.detail,
        smooth: state.mesh.smooth,
        keep_largest: els.meshlargest.checked,
      }),
    });
    logLine(`building a ${state.mesh.mode} mesh at ${state.mesh.detail} detail`);
  } catch (e) {
    els.meshhint.textContent = e.message;
    els.meshhint.classList.add('warn');
    logLine('mesh failed: ' + e.message, 'e');
  }
}

function meshEvent(data) {
  state.mesh.busy = !!data.busy;
  els.meshbuild.disabled = state.mesh.busy || state.running;
  els.run.disabled = state.mesh.busy || state.running;
  els.meshbar.hidden = !state.mesh.busy;
  if (state.mesh.busy) {
    els.meshfill.style.width = `${Math.round((data.fraction || 0) * 100)}%`;
    els.meshhint.textContent = data.message || 'building the mesh …';
    els.meshhint.classList.remove('warn');
    if (data.fraction < 1) logLine(`[mesh] ${data.message || ''}`);
    return;
  }
  if (data.stage === 'error') {
    els.meshhint.textContent = data.message || 'the mesh failed';
    els.meshhint.classList.add('warn');
    logLine('mesh failed: ' + (data.message || ''), 'e');
    return;
  }
  if (data.stage === 'done' && data.run === state.run) {
    logLine(`mesh ready: ${data.message || ''}`, 'd');
    loadMeshInfo();
  }
}

/* ---- mesh preview viewer ---- */

const glMesh = {
  ctx: null, prog: null, pos: null, nor: null, col: null, ind: null,
  count: 0, indexed: true, uint: false, bounds: null, radius: 1,
  view: { yaw: -0.95, pitch: 0.42, dist: 10, target: [0, 0, 0] },
  dirty: true,
};

const V_MESH = `
attribute vec3 aPos; attribute vec3 aNor; attribute vec3 aCol;
uniform mat4 uVP;
varying vec3 vNor; varying vec3 vCol;
void main() { gl_Position = uVP * vec4(aPos, 1.0); vNor = aNor; vCol = aCol; }`;
const F_MESH = `
precision mediump float;
varying vec3 vNor; varying vec3 vCol;
uniform vec3 uLight;
void main() {
  float d = abs(dot(normalize(vNor), uLight));
  gl_FragColor = vec4(vCol * (0.42 + 0.6 * d), 1.0);
}`;

function initMeshGL() {
  const c = els.meshgl;
  if (!c) return;
  glMesh.ctx = c.getContext('webgl', { antialias: true, alpha: true, depth: true });
  if (!glMesh.ctx) {
    els.meshoverlay.textContent = 'WebGL is not available in this browser.';
    return;
  }
  const ctx = glMesh.ctx;
  const shader = (type, src) => {
    const s = ctx.createShader(type);
    ctx.shaderSource(s, src);
    ctx.compileShader(s);
    if (!ctx.getShaderParameter(s, ctx.COMPILE_STATUS)) {
      throw new Error(ctx.getShaderInfoLog(s));
    }
    return s;
  };
  const p = ctx.createProgram();
  ctx.attachShader(p, shader(ctx.VERTEX_SHADER, V_MESH));
  ctx.attachShader(p, shader(ctx.FRAGMENT_SHADER, F_MESH));
  ctx.linkProgram(p);
  glMesh.prog = p;
  glMesh.uint = !!ctx.getExtension('OES_element_index_uint');
}

function resizeMesh() {
  const c = els.meshgl;
  if (!c || !glMesh.ctx) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.floor(c.clientWidth * dpr));
  const h = Math.max(1, Math.floor(c.clientHeight * dpr));
  if (c.width !== w || c.height !== h) {
    c.width = w;
    c.height = h;
    glMesh.dirty = true;
  }
}

function meshUpload(buf) {
  const ctx = glMesh.ctx;
  if (!ctx || buf.byteLength < 16) return;
  const dv = new DataView(buf);
  const nv = dv.getInt32(0, true);
  const nt = dv.getInt32(4, true);
  if (nv <= 0 || nt <= 0) return;
  let off = 8;
  const verts = new Float32Array(buf, off, nv * 3); off += nv * 12;
  const norms = new Float32Array(buf, off, nv * 3); off += nv * 12;
  const index = new Uint32Array(buf, off, nt * 3); off += nt * 12;
  const colors = new Uint8Array(buf, off, nv * 3);

  const colF = new Float32Array(nv * 3);
  for (let i = 0; i < nv * 3; i++) colF[i] = colors[i] / 255;

  const buffer = (arr) => {
    const b = ctx.createBuffer();
    ctx.bindBuffer(ctx.ARRAY_BUFFER, b);
    ctx.bufferData(ctx.ARRAY_BUFFER, arr, ctx.STATIC_DRAW);
    return b;
  };
  for (const key of ['pos', 'nor', 'col', 'ind']) {
    if (glMesh[key]) ctx.deleteBuffer(glMesh[key]);
    glMesh[key] = null;
  }

  glMesh.indexed = glMesh.uint;
  if (glMesh.indexed) {
    glMesh.pos = buffer(verts);
    glMesh.nor = buffer(norms);
    glMesh.col = buffer(colF);
    glMesh.ind = ctx.createBuffer();
    ctx.bindBuffer(ctx.ELEMENT_ARRAY_BUFFER, glMesh.ind);
    ctx.bufferData(ctx.ELEMENT_ARRAY_BUFFER, index, ctx.STATIC_DRAW);
    glMesh.count = nt * 3;
  } else {
    // no 32-bit indices in this browser: copy the triangles out by hand
    const p = new Float32Array(nt * 9);
    const n = new Float32Array(nt * 9);
    const c = new Float32Array(nt * 9);
    for (let k = 0; k < nt * 3; k++) {
      const v = index[k] * 3;
      p[k * 3] = verts[v]; p[k * 3 + 1] = verts[v + 1]; p[k * 3 + 2] = verts[v + 2];
      n[k * 3] = norms[v]; n[k * 3 + 1] = norms[v + 1]; n[k * 3 + 2] = norms[v + 2];
      c[k * 3] = colF[v]; c[k * 3 + 1] = colF[v + 1]; c[k * 3 + 2] = colF[v + 2];
    }
    glMesh.pos = buffer(p);
    glMesh.nor = buffer(n);
    glMesh.col = buffer(c);
    glMesh.count = nt * 3;
  }

  const mn = [1e30, 1e30, 1e30], mx = [-1e30, -1e30, -1e30];
  const step = Math.max(1, Math.floor(nv / 60000));
  for (let i = 0; i < nv; i += step) {
    for (let k = 0; k < 3; k++) {
      const v = verts[i * 3 + k];
      if (v < mn[k]) mn[k] = v;
      if (v > mx[k]) mx[k] = v;
    }
  }
  glMesh.bounds = { mn, mx };
  fitMeshView();
  els.meshoverlay.textContent = '';
  glMesh.dirty = true;
}

function fitMeshView() {
  if (!glMesh.bounds) return;
  const { mn, mx } = glMesh.bounds;
  glMesh.view.target = [(mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, (mn[2] + mx[2]) / 2];
  glMesh.radius = 0.5 * Math.hypot(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]) || 1;
  glMesh.view.dist = glMesh.radius * 2.3;
  glMesh.dirty = true;
}

function drawMesh() {
  const ctx = glMesh.ctx;
  const c = els.meshgl;
  if (!ctx || !c || !c.clientWidth) return;
  ctx.viewport(0, 0, c.width, c.height);
  ctx.clearColor(0, 0, 0, 0);
  ctx.enable(ctx.DEPTH_TEST);
  ctx.depthFunc(ctx.LEQUAL);
  ctx.clear(ctx.COLOR_BUFFER_BIT | ctx.DEPTH_BUFFER_BIT);
  if (!glMesh.count || !glMesh.prog) return;

  const aspect = c.width / Math.max(c.height, 1);
  const proj = perspective(mat4(), 45 * Math.PI / 180, aspect,
                           glMesh.radius * 0.004, glMesh.radius * 60);
  const { yaw, pitch, dist, target } = glMesh.view;
  const eye = [
    target[0] + dist * Math.cos(pitch) * Math.cos(yaw),
    target[1] + dist * Math.cos(pitch) * Math.sin(yaw),
    target[2] + dist * Math.sin(pitch),
  ];
  const vp = multiply(mat4(), proj, lookAt(mat4(), eye, target, [0, 0, 1]));

  const p = glMesh.prog;
  ctx.useProgram(p);
  ctx.uniformMatrix4fv(ctx.getUniformLocation(p, 'uVP'), false, vp);
  ctx.uniform3f(ctx.getUniformLocation(p, 'uLight'), 0.38, -0.5, 0.78);
  const aPos = ctx.getAttribLocation(p, 'aPos');
  const aNor = ctx.getAttribLocation(p, 'aNor');
  const aCol = ctx.getAttribLocation(p, 'aCol');
  ctx.bindBuffer(ctx.ARRAY_BUFFER, glMesh.pos);
  ctx.enableVertexAttribArray(aPos);
  ctx.vertexAttribPointer(aPos, 3, ctx.FLOAT, false, 0, 0);
  ctx.bindBuffer(ctx.ARRAY_BUFFER, glMesh.nor);
  ctx.enableVertexAttribArray(aNor);
  ctx.vertexAttribPointer(aNor, 3, ctx.FLOAT, false, 0, 0);
  ctx.bindBuffer(ctx.ARRAY_BUFFER, glMesh.col);
  ctx.enableVertexAttribArray(aCol);
  ctx.vertexAttribPointer(aCol, 3, ctx.FLOAT, false, 0, 0);
  if (glMesh.indexed) {
    ctx.bindBuffer(ctx.ELEMENT_ARRAY_BUFFER, glMesh.ind);
    ctx.drawElements(ctx.TRIANGLES, glMesh.count, ctx.UNSIGNED_INT, 0);
  } else {
    ctx.drawArrays(ctx.TRIANGLES, 0, glMesh.count);
  }
}

function bindMeshControls() {
  const c = els.meshgl;
  if (!c || !glMesh.ctx) return;
  let drag = null;
  c.addEventListener('pointerdown', (e) => {
    drag = { x: e.clientX, y: e.clientY };
    c.setPointerCapture(e.pointerId);
  });
  c.addEventListener('pointermove', (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x;
    const dy = e.clientY - drag.y;
    drag.x = e.clientX;
    drag.y = e.clientY;
    glMesh.view.yaw += dx * 0.006;
    glMesh.view.pitch = Math.max(-1.52, Math.min(1.52, glMesh.view.pitch - dy * 0.006));
    glMesh.dirty = true;
  });
  c.addEventListener('pointerup', () => { drag = null; });
  c.addEventListener('pointercancel', () => { drag = null; });
  c.addEventListener('wheel', (e) => {
    e.preventDefault();
    glMesh.view.dist = Math.max(glMesh.radius * 0.04,
      Math.min(glMesh.radius * 40, glMesh.view.dist * Math.exp(e.deltaY * 0.0012)));
    glMesh.dirty = true;
  }, { passive: false });
  c.addEventListener('dblclick', fitMeshView);
  c.addEventListener('contextmenu', (e) => e.preventDefault());
  window.addEventListener('resize', () => { glMesh.dirty = true; });
}

let meshPreviewToken = 0;

function clearMeshPreview() {
  glMesh.count = 0;
  glMesh.dirty = true;
  els.meshoverlay.textContent = 'no mesh yet';
}

async function loadMeshPreview(force) {
  if (!state.run || !state.mesh.preview) {
    state.mesh.key = '';
    clearMeshPreview();
    return;
  }
  const info = state.mesh.info;
  const key = `${state.run}|${info ? info.built : ''}|${info ? info.mode : ''}`;
  if (!force && key === state.mesh.key) return;
  state.mesh.key = key;
  const token = ++meshPreviewToken;
  els.meshoverlay.textContent = 'loading mesh …';
  try {
    const r = await api(`/api/meshview?run=${encodeURIComponent(state.run)}`);
    const buf = await r.arrayBuffer();
    if (token !== meshPreviewToken) return;
    meshUpload(buf);
  } catch (e) {
    if (token !== meshPreviewToken) return;
    els.meshoverlay.textContent = 'could not load the mesh:\n' + e.message;
  }
}

/* --------------------------------------------------------------------------
 * Boot
 * ------------------------------------------------------------------------ */

function bindUI() {
  els.run.addEventListener('click', startRun);
  els.stop.addEventListener('click', stopRun);
  els.dataset.addEventListener('change', () => { closeHints(); updateDatasetMeta(); });

  els.hintopen.addEventListener('click', openHints);
  els.hintclear.addEventListener('click', clearHints);
  els.hintclose.addEventListener('click', closeHints);
  els.hintdone.addEventListener('click', closeHints);
  els.hintadd.addEventListener('click', saveCurrentHint);
  els.hintprev.addEventListener('click', () => stepHint(-1));
  els.hintnext.addEventListener('click', () => stepHint(1));
  els.hintname.addEventListener('input', () => { drawHintCanvas(); updateHintAdd(); });
  els.hintname.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); saveCurrentHint(); }
  });
  els.hintmodal.addEventListener('click', (e) => {
    // ignore the click that opened the dialog: the overlay appears under
    // the pointer and would close it in the same gesture
    if (e.target === els.hintmodal && Date.now() - hintOpenedAt > 350) closeHints();
  });
  els.hintcanvas.addEventListener('pointerdown', hintDown);
  els.hintcanvas.addEventListener('pointermove', hintMove);
  els.hintcanvas.addEventListener('pointerup', hintUp);
  els.hintcanvas.addEventListener('pointercancel', hintUp);

  els.drop.addEventListener('click', () => els.files.click());
  els.drop.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      els.files.click();
    }
  });
  els.files.addEventListener('change', () => {
    addFiles(els.files.files);
    els.files.value = '';
  });
  for (const type of ['dragenter', 'dragover']) {
    els.drop.addEventListener(type, (e) => {
      e.preventDefault();
      els.drop.classList.add('over');
    });
  }
  for (const type of ['dragleave', 'drop']) {
    els.drop.addEventListener(type, (e) => {
      e.preventDefault();
      els.drop.classList.remove('over');
    });
  }
  els.drop.addEventListener('drop', (e) => {
    if (e.dataTransfer) addFiles(e.dataTransfer.files);
  });
  els.upclear.addEventListener('click', clearUpload);
  els.livestart.addEventListener('click', startCamera);
  els.livecapture.addEventListener('click', () => grabFrame(true));
  els.livestop.addEventListener('click', stopCamera);
  els.liveauto.addEventListener('change', armCameraTimer);
  window.addEventListener('pagehide', () => {
    if (cam.active) {
      navigator.sendBeacon('/api/live/stop',
        new Blob(['{}'], { type: 'application/json' }));
    }
  });
  els.cloudsel.querySelectorAll('button').forEach((b) => {
    b.addEventListener('click', () => {
      els.cloudsel.querySelectorAll('button').forEach((x) => x.classList.remove('on'));
      b.classList.add('on');
      state.cloudKind = b.dataset.kind;
      if (state.run) loadCloud();
    });
  });
  document.querySelectorAll('.tabs button').forEach((b) =>
    b.addEventListener('click', () => showTab(b.dataset.tab)));
  els.meshtype.querySelectorAll('button').forEach((b) => b.addEventListener('click', () => {
    state.mesh.mode = b.dataset.mode;
    renderMeshOptions();
  }));
  els.meshlod.querySelectorAll('button').forEach((b) => b.addEventListener('click', () => {
    state.mesh.detail = b.dataset.lod;
    renderMeshOptions();
  }));
  els.meshsmooth.addEventListener('input', () => {
    state.mesh.smooth = parseInt(els.meshsmooth.value, 10) || 0;
    els.meshsmoothv.textContent = state.mesh.smooth;
  });
  els.meshbuild.addEventListener('click', buildMesh);
  els.lightbox.addEventListener('click', (e) => {
    if (e.target === els.lightbox) closeLightbox();
  });
  els.lbPrev.addEventListener('click', (e) => { e.stopPropagation(); stepLightbox(-1); });
  els.lbNext.addEventListener('click', (e) => { e.stopPropagation(); stepLightbox(1); });
  els.inspectBtn.addEventListener('click', () => document.body.classList.toggle('inspect'));
  els.railBtn.addEventListener('click', () => document.body.classList.toggle('rail'));
  window.addEventListener('keydown', (e) => {
    if (els.hintmodal.classList.contains('on')) {
      if (e.key === 'Escape') closeHints();
      return;
    }
    if (els.lightbox.classList.contains('on')) {
      if (e.key === 'Escape') closeLightbox();
      if (e.key === 'ArrowRight') stepLightbox(1);
      if (e.key === 'ArrowLeft') stepLightbox(-1);
      return;
    }
    if (['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement.tagName)) return;
    if (e.key === '1') showTab('model');
    if (e.key === '2') showTab('ortho');
    if (e.key === '3') showTab('elev');
    if (e.key === '4') showTab('images');
    if (e.key === '5') showTab('export');
    if (e.key === '6') showTab('report');
    if (e.key === 'f' || e.key === 'F') setView('fit');
  });
}

async function boot() {
  renderPresets();
  renderUpload();
  renderHints();
  renderMeshOptions();
  initGL();
  initMeshGL();
  bindMeshControls();
  bindUI();
  bindPanes();
  connectEvents();
  renderStages('');
  els.metrics.innerHTML = '<div class="empty">no result selected</div>';
  try {
    await loadLists();
    if (state.runs.length) {
      await selectRun(state.runs[state.runs.length - 1].id);
    } else {
      els.overlay.textContent = 'no reconstruction yet\nchoose an image set and press Run reconstruction';
      els.report.innerHTML = '<div class="empty">no result selected</div>';
      els.products.innerHTML = '<div class="empty">no products</div>';
      els.gallery.innerHTML = '<div class="empty">no input images for this result</div>';
    }
  } catch (e) {
    els.overlay.textContent = 'could not reach the server:\n' + e.message;
    els.serverstate.className = 'link off';
    els.serverstate.innerHTML = '<i></i> server offline';
  }
}

boot();
