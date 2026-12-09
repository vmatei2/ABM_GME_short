// Shared by the explainer pages (inlined by helpers/story_page.py): formatting, a line chart, legends,
// probability rows and a heatmap. Pages define D (their data) before this runs.
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct = p => Math.round(p * 100) + '%';
const money = v => '$' + (v >= 100 ? Math.round(v).toLocaleString('en-US') : v.toFixed(2));
const observers = [];
function watch(el, draw) { const ro = new ResizeObserver(() => draw()); ro.observe(el); observers.push(ro); }

// ---------- generic line chart
function niceTicks(lo, hi, n) {
  const step0 = (hi - lo) / Math.max(n, 1), mag = 10 ** Math.floor(Math.log10(step0)), r = step0 / mag;
  const step = (r < 1.5 ? 1 : r < 3 ? 2 : r < 7 ? 5 : 10) * mag, out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}
function lineChart(box, o) {
  const svg = box.querySelector('svg'), tip = box.querySelector('.tip');
  const draw = () => {
    const W = svg.clientWidth, H = svg.clientHeight; if (!W || !H) return;
    const m = {l: 52, r: o.rightPad ?? 16, t: 12, b: 34};
    const xs = o.series.flatMap(s => s.x), all = o.series.flatMap(s => s.y.filter(v => v != null && (!o.log || v > 0)));
    const x0 = o.xmin ?? Math.min(...xs), x1 = o.xmax ?? Math.max(...xs);
    let y0 = o.ymin ?? Math.min(...all), y1 = o.ymax ?? Math.max(...all);
    const tf = o.log ? Math.log10 : v => v;
    if (!o.log && o.ymin == null) y0 = Math.min(0, y0);
    const X = v => m.l + (v - x0) / (x1 - x0) * (W - m.l - m.r);
    const Y = v => H - m.b - (tf(v) - tf(y0)) / (tf(y1) - tf(y0)) * (H - m.t - m.b);
    let yt = o.log ? [0.01,0.1,1,10,100,1000].concat(y1 / y0 < 300 ? [2,5,20,50,200,500] : []).sort((a, b) => a - b).filter(v => v >= y0 && v <= y1) : niceTicks(y0, y1, W < 520 ? 4 : 6);
    const xt = o.xticks || niceTicks(x0, x1, W < 520 ? 4 : 8);
    let h = '';
    yt.forEach(v => { h += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--rule)"/><text x="${m.l - 8}" y="${Y(v) + 4}" text-anchor="end">${esc(o.yfmt ? o.yfmt(v) : v)}</text>`; });
    xt.forEach(v => { h += `<text x="${X(v)}" y="${H - m.b + 20}" text-anchor="middle">${esc(o.xfmt ? o.xfmt(v) : v)}</text>`; });
    h += `<line x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}" stroke="var(--muted)"/>`;
    (o.vlines || []).forEach(v => { h += `<line x1="${X(v)}" x2="${X(v)}" y1="${m.t}" y2="${H - m.b}" stroke="var(--muted)" stroke-dasharray="2 4"/>`; });
    (o.dashed || []).forEach(v => { h += `<line x1="${X(v)}" x2="${X(v)}" y1="${m.t}" y2="${H - m.b}" stroke="var(--muted)" stroke-dasharray="6 4" opacity=".8"/>`; });
    if (o.zero) h += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(0)}" y2="${Y(0)}" stroke="var(--muted)"/>`;
    o.series.filter(s => s.band).forEach(s => {  // a shaded interval, e.g. 95% confidence: band[i] = [low, high]
      const up = s.x.map((xv, i) => X(xv).toFixed(1) + ' ' + Y(s.band[i][1]).toFixed(1));
      const down = s.x.map((xv, i) => X(xv).toFixed(1) + ' ' + Y(s.band[i][0]).toFixed(1)).reverse();
      h += `<path d="M${up.join('L')}L${down.join('L')}Z" fill="${s.color}" opacity=".15"/>`;
    });
    o.series.forEach(s => {
      let d = '', pen = false;
      s.x.forEach((xv, i) => { const yv = s.y[i]; if (yv == null || (o.log && yv <= 0)) { pen = false; return; } d += (pen ? 'L' : 'M') + X(xv).toFixed(1) + ' ' + Y(yv).toFixed(1); pen = true; });
      if (s.fill) h += `<path d="${d}L${X(s.x[s.x.length - 1])} ${H - m.b}L${X(s.x[0])} ${H - m.b}Z" fill="${s.color}" opacity=".12"/>`;
      h += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''}/>`;
    });
    (o.notes || []).forEach(n => {
      if (W < 520 && n.wide) return;
      const px = X(n.x), py = Y(n.y), ty = py + (n.dy ?? -26), anchor = n.anchor || (px > W * .7 ? 'end' : 'start');
      h += `<line x1="${px}" y1="${py}" x2="${px}" y2="${ty + 4}" stroke="currentColor" opacity=".6"/><circle cx="${px}" cy="${py}" r="3.5" fill="currentColor"/><text class="lab" x="${px + (anchor === 'end' ? -4 : 4)}" y="${ty}" text-anchor="${anchor}">${esc(n.text)}</text>`;
    });
    h += `<line class="cross" x1="0" x2="0" y1="${m.t}" y2="${H - m.b}" stroke="var(--muted)" opacity="0"/>`;
    svg.innerHTML = h;
    svg.style.color = o.noteColor || 'var(--ink)';
    svg.onpointermove = e => {
      const r = svg.getBoundingClientRect(), xv = x0 + (e.clientX - r.left - m.l) / (W - m.l - m.r) * (x1 - x0);
      const s0 = o.series[0]; let i = 0, best = Infinity;
      s0.x.forEach((v, k) => { const dd = Math.abs(v - xv); if (dd < best) { best = dd; i = k; } });
      const cross = svg.querySelector('.cross'); cross.setAttribute('x1', X(s0.x[i])); cross.setAttribute('x2', X(s0.x[i])); cross.setAttribute('opacity', 1);
      tip.style.display = 'block';
      tip.innerHTML = `<b>${esc(o.xfmt ? o.xfmt(s0.x[i], true) : s0.x[i])}</b>` + o.series.filter(s => !s.noTip).map(s => {
        const k = s.x.indexOf(s0.x[i]); const v = k < 0 ? null : s.y[k];
        return v == null ? '' : `<br><span style="color:${s.color}">■</span> ${esc(s.label)}: ${esc(o.tfmt ? o.tfmt(v) : v)}`; }).join('');
      const tx = Math.min(X(s0.x[i]) + 12, W - tip.offsetWidth - 4); tip.style.left = Math.max(0, tx) + 'px'; tip.style.top = (m.t + 4) + 'px';
    };
    svg.onpointerleave = () => { tip.style.display = 'none'; const c = svg.querySelector('.cross'); if (c) c.setAttribute('opacity', 0); };
  };
  watch(svg, draw);
}
function key(id, items) { $(id).innerHTML = items.map(([c, t, dash]) => `<span><i style="background:${c};${dash ? 'height:0;border-top:2px dashed ' + c : ''}"></i>${esc(t)}</span>`).join(''); }

// ---------- probability rows
function probRows(el, rows) {
  el.innerHTML = rows.map(r => `<div class="row"><span>${esc(r.label)}${r.sub ? `<small>${esc(r.sub)}</small>` : ''}</span><div class="track">${r.bars.map(b =>
    `<i style="width:${b.p * 100}%;background:${b.color};${b.thin ? 'top:60%;' : ''}${b.thick ? 'bottom:40%;' : ''}"></i><s style="left:${b.ci[0] * 100}%;width:${(b.ci[1] - b.ci[0]) * 100}%;top:${b.thin ? '80%' : b.thick ? '30%' : '50%'}"></s>`).join('')}</div><b>${esc(r.value)}</b></div>`).join('');
}
const byName = list => Object.fromEntries(list.map(r => [r.name, r]));

// heatmap: P = {x: column values, y: row values (bottom to top), value: rows of shares, seeds}; o = {xlabel, yfmt, tip}
function heat(box, P, o) {
  const svg = box.querySelector('svg'), tip = box.querySelector('.tip');
  const draw = () => {
    const W = svg.clientWidth, H = svg.clientHeight; if (!W || !H) return;
    const m = {l: 48, r: 6, t: 6, b: 40}, nx = P.x.length, ny = P.y.length;
    const cw = (W - m.l - m.r) / nx, ch = (H - m.t - m.b) / ny;
    let h = '';
    P.y.forEach((c, j) => { const row = ny - 1 - j; P.x.forEach((n, i) => { const v = P.value[j][i];
      h += `<rect data-i="${i}" data-j="${j}" x="${m.l + i * cw + .5}" y="${m.t + row * ch + .5}" width="${cw - 1}" height="${ch - 1}" fill="color-mix(in srgb, var(--retail) ${Math.round(v * 100)}%, var(--panel))"/>`;
      if (cw > 30 && ch > 18) h += `<text x="${m.l + i * cw + cw / 2}" y="${m.t + row * ch + ch / 2 + 4}" text-anchor="middle" style="fill:${v > .55 ? '#fff' : 'var(--ink)'};stroke:none;font-size:11px">${Math.round(v * 100)}</text>`; }); });
    P.x.forEach((n, i) => { if (W < 520 && i % 2) return; h += `<text x="${m.l + i * cw + cw / 2}" y="${H - m.b + 16}" text-anchor="middle">${n}</text>`; });
    h += `<text x="${m.l + (W - m.l - m.r) / 2}" y="${H - 4}" text-anchor="middle">${esc(o.xlabel)}</text>`;
    P.y.forEach((c, j) => { if (ny > 6 && j % 2) return; h += `<text x="${m.l - 6}" y="${m.t + (ny - 1 - j) * ch + ch / 2 + 4}" text-anchor="end">${esc(o.yfmt(c))}</text>`; });
    svg.innerHTML = h;
    svg.onpointermove = e => { const t = e.target; if (t.tagName !== 'rect') { tip.style.display = 'none'; return; }
      const i = +t.dataset.i, j = +t.dataset.j; tip.style.display = 'block';
      tip.innerHTML = o.tip(P.x[i], P.y[j], P.value[j][i], P.seeds);
      const r = svg.getBoundingClientRect(); tip.style.left = Math.min(e.clientX - r.left + 10, W - tip.offsetWidth - 4) + 'px'; tip.style.top = Math.max(0, e.clientY - r.top - 50) + 'px'; };
    svg.onpointerleave = () => { tip.style.display = 'none'; };
  };
  watch(svg, draw);
}
