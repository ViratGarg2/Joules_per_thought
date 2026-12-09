(function () {
  "use strict";
  var NS = "http://www.w3.org/2000/svg";
  var tip = document.getElementById("tip");

  function el(name, attrs, parent, text) {
    var e = document.createElementNS(NS, name);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function showTip(html, ev) {
    tip.innerHTML = html;
    tip.classList.add("show");
    var x = ev.clientX + 14, y = ev.clientY + 14;
    var r = tip.getBoundingClientRect();
    if (x + r.width > window.innerWidth - 8) x = ev.clientX - r.width - 14;
    if (y + r.height > window.innerHeight - 8) y = ev.clientY - r.height - 14;
    tip.style.left = x + "px"; tip.style.top = y + "px";
  }
  function hideTip() { tip.classList.remove("show"); }
  function fmt(n, d) { return n.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }); }
  function css(v) { return getComputedStyle(document.documentElement).getPropertyValue(v).trim(); }

  var ACCENT = css("--accent"), COOL = css("--cool"), INK = css("--ink"), RULE = css("--rule"), CARD = css("--card");

  /* ---------------- cost widget: c(L) = a + bL ---------------- */
  (function costWidget() {
    var svg = document.getElementById("cwChart");
    if (!svg) return;
    var FITS = {
      dyn: { a: 4.685, b: 1.08e-4, name: "HF default cache", color: ACCENT },
      inp: { a: 4.853, b: 3.94e-5, name: "In-place cache", color: COOL }
    };
    var W = 560, H = 260, m = { l: 44, r: 112, t: 26, b: 38 };
    var XMAX = 32768, YMAX = 9;
    var cache = "dyn";
    var slider = document.getElementById("cwSlider");
    function X(v) { return m.l + (v / XMAX) * (W - m.l - m.r); }
    function Y(v) { return H - m.b - (v / YMAX) * (H - m.t - m.b); }
    function c(f, L) { return f.a + f.b * L; }

    // static axes
    var ax = el("g", { "class": "ax" }, svg);
    [0, 3, 6, 9].forEach(function (v) {
      el("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), "stroke-width": 1 }, ax);
      el("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }, ax, v);
    });
    [0, 8192, 16384, 24576, 32768].forEach(function (v) {
      el("text", { x: X(v), y: H - m.b + 16, "text-anchor": "middle" }, ax, v === 0 ? "0" : (v / 1024) + "k");
    });
    el("text", { "class": "axtitle", x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle" }, svg, "position in answer, L (tokens)");
    el("text", { "class": "axtitle", x: 12, y: m.t - 12, "text-anchor": "start" }, svg, "J / token");

    var area = el("path", { opacity: 0.16 }, svg);
    var lines = {}, labels = {};
    Object.keys(FITS).forEach(function (k) {
      var f = FITS[k];
      lines[k] = el("line", { x1: X(0), y1: Y(c(f, 0)), x2: X(XMAX), y2: Y(c(f, XMAX)), stroke: f.color, "stroke-width": 2, "stroke-linecap": "round" }, svg);
      labels[k] = el("text", { "class": "series-lbl", x: X(XMAX) + 8, y: Y(c(f, XMAX)) + 4 }, svg, f.name);
    });
    var marker = el("line", { stroke: INK, "stroke-width": 1, "stroke-dasharray": "3 3" }, svg);
    var markerLbl = el("text", { "class": "pt-lbl", "text-anchor": "middle" }, svg);
    var dot = el("circle", { r: 5, stroke: CARD, "stroke-width": 2 }, svg);
    var hover = el("line", { stroke: INK, "stroke-width": 1, opacity: 0 }, svg);
    var hit = el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" }, svg);

    function update() {
      var T = +slider.value, f = FITS[cache];
      var E = f.a * T + f.b * T * T / 2;
      var Ehalf = f.a * (T / 2) + f.b * (T / 2) * (T / 2) / 2;
      document.getElementById("cwT").textContent = fmt(T, 0);
      document.getElementById("cwE").textContent = fmt(E / 1000, 1) + " kJ";
      document.getElementById("cwAvg").textContent = fmt(E / T, 2) + " J";
      document.getElementById("cwRatio").textContent = "+" + fmt((c(f, T) / f.a - 1) * 100, 0) + "%";
      document.getElementById("cwHalf").textContent = fmt((E - Ehalf) / E * 100, 0) + "%";
      area.setAttribute("d", "M" + X(0) + "," + Y(0) + " L" + X(0) + "," + Y(c(f, 0)) + " L" + X(T) + "," + Y(c(f, T)) + " L" + X(T) + "," + Y(0) + " Z");
      area.setAttribute("fill", f.color);
      Object.keys(FITS).forEach(function (k) {
        lines[k].setAttribute("opacity", k === cache ? 1 : 0.35);
        labels[k].setAttribute("opacity", k === cache ? 1 : 0.5);
      });
      marker.setAttribute("x1", X(T)); marker.setAttribute("x2", X(T));
      marker.setAttribute("y1", Y(0)); marker.setAttribute("y2", Y(c(f, T)) - 8);
      markerLbl.setAttribute("x", X(T)); markerLbl.setAttribute("y", Y(c(f, T)) - 12);
      markerLbl.textContent = "T = " + fmt(T / 1024, 1) + "k";
      dot.setAttribute("cx", X(T)); dot.setAttribute("cy", Y(c(f, T))); dot.setAttribute("fill", f.color);
    }
    slider.addEventListener("input", update);
    document.querySelectorAll("#costWidget .seg button").forEach(function (b) {
      b.addEventListener("click", function () {
        cache = b.dataset.cache;
        document.querySelectorAll("#costWidget .seg button").forEach(function (o) {
          o.classList.toggle("on", o === b); o.setAttribute("aria-pressed", o === b);
        });
        update();
      });
    });
    hit.addEventListener("mousemove", function (ev) {
      var r = svg.getBoundingClientRect();
      var px = (ev.clientX - r.left) * (W / r.width);
      var L = Math.max(0, Math.min(XMAX, ((px - m.l) / (W - m.l - m.r)) * XMAX));
      hover.setAttribute("x1", X(L)); hover.setAttribute("x2", X(L));
      hover.setAttribute("y1", m.t); hover.setAttribute("y2", Y(0)); hover.setAttribute("opacity", 0.4);
      showTip("<b>L = " + fmt(L, 0) + " tokens</b><br>HF default cache: " + fmt(c(FITS.dyn, L), 2) +
        " J/token<br>In-place cache: " + fmt(c(FITS.inp, L), 2) + " J/token", ev);
    });
    hit.addEventListener("mouseleave", function () { hover.setAttribute("opacity", 0); hideTip(); });
    update();
  })();

  /* ---------------- cap widget ---------------- */
  (function capWidget() {
    var svg = document.getElementById("capChart");
    if (!svg) return;
    var CAPS = [
      { n: "Off", acc: 25, e: 19 }, { n: "2k", acc: 28, e: 29 }, { n: "4k", acc: 41, e: 40 },
      { n: "8k", acc: 56, e: 62 }, { n: "16k", acc: 68, e: 91 }, { n: "Full", acc: 68, e: 117 }
    ];
    var FULL = CAPS[5];
    var W = 560, H = 260, m = { l: 44, r: 24, t: 26, b: 38 };
    var XMAX = 130, YMAX = 80;
    function X(v) { return m.l + (v / XMAX) * (W - m.l - m.r); }
    function Y(v) { return H - m.b - (v / YMAX) * (H - m.t - m.b); }
    var slider = document.getElementById("capSlider");

    var ax = el("g", { "class": "ax" }, svg);
    [0, 20, 40, 60, 80].forEach(function (v) {
      el("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), "stroke-width": 1 }, ax);
      el("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }, ax, v + "%");
    });
    [0, 25, 50, 75, 100, 125].forEach(function (v) {
      el("text", { x: X(v), y: H - m.b + 16, "text-anchor": "middle" }, ax, v);
    });
    el("text", { "class": "axtitle", x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle" }, svg, "energy per answer (kJ)");
    el("text", { "class": "axtitle", x: 12, y: m.t - 12 }, svg, "accuracy");

    var savedBand = el("rect", { fill: COOL, opacity: 0.1 }, svg);
    var savedLbl = el("text", { "class": "pt-lbl", "text-anchor": "middle" }, svg);
    el("polyline", {
      points: CAPS.map(function (d) { return X(d.e) + "," + Y(d.acc); }).join(" "),
      fill: "none", stroke: ACCENT, "stroke-width": 2, "stroke-linejoin": "round", opacity: 0.55
    }, svg);
    var dots = CAPS.map(function (d, i) {
      var g = el("g", { style: "cursor:pointer" }, svg);
      el("circle", { cx: X(d.e), cy: Y(d.acc), r: 14, fill: "transparent" }, g);
      var c = el("circle", { cx: X(d.e), cy: Y(d.acc), r: 5, fill: ACCENT, stroke: CARD, "stroke-width": 2 }, g);
      var below = d.n === "Full";
      el("text", { "class": "pt-lbl", x: X(d.e), y: Y(d.acc) + (below ? 20 : -12), "text-anchor": "middle" }, g, d.n);
      g.addEventListener("mousemove", function (ev) {
        showTip("<b>Cap " + d.n + "</b><br>Accuracy " + d.acc + "%<br>" + d.e + " kJ / answer", ev);
      });
      g.addEventListener("mouseleave", hideTip);
      g.addEventListener("click", function () { slider.value = i; update(); });
      return c;
    });

    function update() {
      var i = +slider.value, d = CAPS[i];
      document.getElementById("capName").textContent = d.n;
      document.getElementById("capAcc").textContent = d.acc + "%";
      document.getElementById("capE").textContent = d.e + " kJ";
      var saved = (1 - d.e / FULL.e) * 100;
      document.getElementById("capSaved").textContent = i === 5 ? "–" : fmt(saved, 0) + "%";
      var dAcc = d.acc - FULL.acc;
      document.getElementById("capDelta").textContent = (dAcc === 0 ? "±0" : dAcc) + " pts";
      dots.forEach(function (c, j) {
        c.setAttribute("r", j === i ? 8 : 5);
        c.setAttribute("fill", j === i ? ACCENT : CARD);
        c.setAttribute("stroke", j === i ? CARD : ACCENT);
      });
      if (i < 5) {
        savedBand.setAttribute("x", X(d.e)); savedBand.setAttribute("width", X(FULL.e) - X(d.e));
        savedBand.setAttribute("y", m.t); savedBand.setAttribute("height", Y(0) - m.t);
        savedLbl.setAttribute("x", (X(d.e) + X(FULL.e)) / 2); savedLbl.setAttribute("y", Y(6));
        savedLbl.textContent = (X(FULL.e) - X(d.e) > 60) ? "saved " + fmt(FULL.e - d.e, 0) + " kJ" : "";
        savedBand.setAttribute("opacity", 0.1);
      } else {
        savedBand.setAttribute("opacity", 0); savedLbl.textContent = "";
      }
    }
    slider.addEventListener("input", update);
    update();
  })();

  /* ---------------- TOC highlight ---------------- */
  var links = {};
  document.querySelectorAll(".toc a").forEach(function (a) { links[a.getAttribute("href").slice(1)] = a; });
  if ("IntersectionObserver" in window) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting && links[e.target.id]) {
          Object.keys(links).forEach(function (k) { links[k].classList.remove("active"); });
          links[e.target.id].classList.add("active");
        }
      });
    }, { rootMargin: "-20% 0px -70% 0px" });
    document.querySelectorAll("main section[id]").forEach(function (s) { io.observe(s); });
  }

  /* ---------------- figure lightbox ---------------- */
  document.querySelectorAll("figure img").forEach(function (img) {
    img.addEventListener("click", function () {
      var box = document.createElement("div");
      box.className = "lightbox";
      box.innerHTML = '<img src="' + img.src + '" alt="' + img.alt + '">';
      box.addEventListener("click", function () { box.remove(); });
      document.body.appendChild(box);
    });
  });
  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape") { var b = document.querySelector(".lightbox"); if (b) b.remove(); }
  });
})();
