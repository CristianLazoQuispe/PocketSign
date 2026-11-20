/* PocketSign: page behaviour. KaTeX rendering, the Figure 2 tooltips, the latency bars (Table 5 values)
   and the BibTeX copy button. Nothing is computed from a model on this page. */
(function () {
  'use strict';

  function $(s, r) { return (r || document).querySelector(s); }
  function $all(s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }

  /* ---------- KaTeX: [data-tex] elements keep a plain-text fallback until KaTeX renders ---------- */
  function renderTex() {
    if (!window.katex) return;
    $all('[data-tex]').forEach(function (el) {
      var display = el.classList.contains('eq-tex');
      try { window.katex.render(el.getAttribute('data-tex'), el, { displayMode: display, throwOnError: false, output: 'htmlAndMathml' }); }
      catch (e) { /* keep the fallback text */ }
    });
  }

  /* ---------- Figure 2: hover / focus tooltip ---------- */
  var tip = $('#paTip');
  function showTip(g, x, y) {
    var parts = (g.getAttribute('data-tip') || '').split('|');
    tip.innerHTML = '<b>' + esc(parts[0]) + '</b><br><span class="m">' + esc(parts[1] || '') + '</span><br>' + esc(parts[2] || '');
    var w = tip.offsetWidth, h = tip.offsetHeight;
    var left = Math.min(window.innerWidth - w - 8, Math.max(8, x + 14));
    var top = y - h - 12; if (top < 8) top = y + 16;
    tip.style.left = left + 'px'; tip.style.top = top + 'px';
    tip.classList.add('on');
  }
  function hideTip() { if (tip) tip.classList.remove('on'); }
  if (tip) {
    $all('.pa-g').forEach(function (g) {
      g.addEventListener('mousemove', function (e) { showTip(g, e.clientX, e.clientY); });
      g.addEventListener('mouseleave', hideTip);
      g.addEventListener('focus', function () { var r = g.getBoundingClientRect(); showTip(g, r.left + r.width / 2, r.top); });
      g.addEventListener('blur', hideTip);
    });
    window.addEventListener('scroll', hideTip, { passive: true });
  }

  /* ---------- latency bars (Table 5): ms per sign, log-scale bar length ---------- */
  var LAT = [
    { name: 'PocketSign', cls: 'ours', v: [3.62, 1.25, 3.40, 1.04, 1.12] },
    { name: 'SiLT*', cls: '', v: [5.41, 1.89, 4.30, 2.23, 2.75] },
    { name: 'SPOTER*', cls: '', v: [5.39, 1.87, 4.30, 2.23, 2.72] },
    { name: 'GCN-BERT*', cls: '', v: [11.89, 4.43, 14.70, 2.26, 2.95] },
    { name: 'Pose-TGCN*', cls: '', v: [27.95, 11.57, 26.90, 7.10, 9.25] },
    { name: 'Uni-Sign (CSL)', cls: 'pre', v: [2735, 1210, 3180, 115.45, 272] }
  ];
  var LO = Math.log10(0.5), HI = Math.log10(5000);
  function fmt(v) { return v >= 1000 ? v.toLocaleString('en-US') : String(v); }
  function renderLat(t) {
    var box = $('#latBars');
    if (!box) return;
    var base = LAT[0].v[t];
    box.innerHTML = LAT.map(function (m) {
      var v = m.v[t];
      var pct = Math.max(1, (Math.log10(v) - LO) / (HI - LO) * 100);
      var r = v / base; var ratio = m.cls === 'ours' ? '' : '<small>' + (r < 10 ? r.toFixed(1) : Math.round(r).toLocaleString('en-US')) + '&times;</small>';
      return '<div class="lat-row ' + m.cls + '"><span class="name">' + esc(m.name) + '</span>' +
        '<span class="track"><span class="fill" style="width:' + pct.toFixed(1) + '%"></span></span>' +
        '<span class="v">' + fmt(v) + ' ms' + ratio + '</span></div>';
    }).join('');
  }
  $all('#lat [data-t]').forEach(function (b) {
    b.addEventListener('click', function () {
      $all('#lat [data-t]').forEach(function (o) { o.setAttribute('aria-pressed', String(o === b)); });
      renderLat(+b.getAttribute('data-t'));
    });
  });
  renderLat(0);

  /* ---------- BibTeX copy ---------- */
  var copy = $('#copyBib');
  if (copy) copy.addEventListener('click', function () {
    var text = $('#bibText').textContent;
    var label = copy.querySelector('span');
    function done(ok) { label.textContent = ok ? 'Copied' : 'Select and copy'; setTimeout(function () { label.textContent = 'Copy'; }, 1800); }
    function fallback() {
      var ta = document.createElement('textarea');
      ta.value = text; ta.setAttribute('readonly', ''); ta.style.position = 'fixed'; ta.style.opacity = '0';
      document.body.appendChild(ta); ta.select();
      var ok = false; try { ok = document.execCommand('copy'); } catch (e) {}
      document.body.removeChild(ta); done(ok);
    }
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(text).then(function () { done(true); }, fallback);
    } else fallback();
  });

  if (window.katex) renderTex();
  else window.addEventListener('load', renderTex);
})();
