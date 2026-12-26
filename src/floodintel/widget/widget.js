/* floodintel status widget: draws status.json (written by `floodintel status publish`) into
 * <div id="floodintel-status"></div>. Load it from the same place as status.json:
 *
 *   <link rel="stylesheet" href="https://<bucket>.s3.amazonaws.com/widget.css">
 *   <div id="floodintel-status"></div>
 *   <script src="https://<bucket>.s3.amazonaws.com/widget.js" defer></script>
 *
 * Optional attributes on the div: data-src (another status.json), data-history="0" (no table).
 * Everything from status.json is inserted as text, never as HTML.
 */
(function () {
  "use strict";
  var script = document.currentScript;
  var base = script ? script.src.replace(/[^/]*$/, "") : "";

  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = String(text);
    return e;
  }
  function pct(x) {
    if (typeof x !== "number") return "–";
    return (100 * x).toFixed(x < 0.001 ? 3 : 2) + "%";
  }
  function when(iso) {
    if (!iso) return "–";
    var t = new Date(iso), s = (Date.now() - t.getTime()) / 1000;
    var ago = s < 3600 ? Math.round(s / 60) + " min ago"
      : s < 86400 ? Math.round(s / 3600) + " h ago"
      : Math.round(s / 86400) + " days ago";
    return t.toISOString().slice(0, 10) + " (" + ago + ")";
  }
  function duration(sec) {
    if (typeof sec !== "number") return "–";
    return sec < 120 ? Math.round(sec) + " s" : Math.round(sec / 60) + " min";
  }
  function badge(status) {
    var label = { ok: "OK", warnings: "Warnings", alerts: "Alerts", "not checked": "Not checked" };
    return el("span", "fi-badge fi-" + String(status).replace(" ", "-"), label[status] || status);
  }
  function row(dl, k, v) {
    dl.appendChild(el("dt", null, k));
    var dd = el("dd");
    if (v instanceof Node) dd.appendChild(v); else dd.textContent = v;
    dl.appendChild(dd);
  }

  function render(root, s, srcBase) {
    root.textContent = "";
    root.classList.add("fi-root");
    var head = el("div", "fi-head");
    head.appendChild(el("h3", null, "Flood mapping status"));
    head.appendChild(el("span", "fi-small", "updated " + when(s.generated)));
    root.appendChild(head);

    var cards = el("div", "fi-cards");
    var m = s.model || {}, tags = m.tags || {};
    var mc = el("div", "fi-card");
    mc.appendChild(el("h4", null, "Model"));
    var dl = el("dl");
    row(dl, "Version", m.name ? m.name + " v" + m.version : m.resolved || "–");
    if (tags.best_valid_iou) row(dl, "Validation IoU", Number(tags.best_valid_iou).toFixed(3));
    if (m.aliases && m.aliases.length) row(dl, "Role", m.aliases.join(", "));
    if (m.published) row(dl, "Published", when(m.published));
    mc.appendChild(dl);
    cards.appendChild(mc);

    var r = s.last_run || {}, c = r.counts || {}, mon = r.monitoring || {};
    var rc = el("div", "fi-card");
    rc.appendChild(el("h4", null, "Last run"));
    dl = el("dl");
    row(dl, "Finished", when(r.finished));
    row(dl, "Scenes", (r.scenes || 0) + " (" + ((c.mapped || 0) + (c.reused || 0)) + " mapped, " +
      (c.gate_failed || 0) + " refused by the calibration check, " + (c.failed || 0) + " failed)");
    row(dl, "Duration", duration(r.seconds));
    row(dl, "Monitoring", badge(mon.status || "not checked"));
    rc.appendChild(dl);
    if (mon.findings && mon.findings.length) {
      var ul = el("ul", "fi-findings");
      mon.findings.slice(0, 5).forEach(function (f) {
        ul.appendChild(el("li", "fi-" + f.severity, f.check + ": " + f.message));
      });
      rc.appendChild(ul);
    }
    cards.appendChild(rc);
    root.appendChild(cards);

    if (s.scenes && s.scenes.length) {
      root.appendChild(el("h4", null, "Recent water maps"));
      var grid = el("div", "fi-grid");
      s.scenes.forEach(function (sc) {
        var fig = el("figure", "fi-scene");
        var img = el("img");
        img.src = srcBase + sc.thumbnail;
        img.alt = "Water map of ICEYE scene " + sc.scene;
        img.loading = "lazy";
        fig.appendChild(img);
        var cap = el("figcaption");
        cap.appendChild(el("strong", null, (sc.acquired || "").slice(0, 10)));
        cap.appendChild(el("span", null, " water " + pct(sc.water_frac_unet)));
        if (sc.accuracy && sc.accuracy.desert) {
          cap.appendChild(el("span", "fi-desert", "Desert: water marked here is not reliable"));
        }
        fig.appendChild(cap);
        fig.title = sc.scene;
        grid.appendChild(fig);
      });
      root.appendChild(grid);
      root.appendChild(el("p", "fi-small fi-legend",
        "Blue: water found by the model. Beige: other ground. ICEYE radar scenes (open data)."));
    }

    if (root.dataset.history !== "0" && s.history && s.history.length > 1) {
      root.appendChild(el("h4", null, "Recent runs"));
      var t = el("table", "fi-history");
      var tr = el("tr");
      ["Finished", "Mapped", "Refused", "Failed", "Monitoring"].forEach(function (h) {
        tr.appendChild(el("th", null, h));
      });
      t.appendChild(tr);
      s.history.slice(0, 10).forEach(function (h) {
        var hc = h.counts || {}, tr2 = el("tr");
        tr2.appendChild(el("td", null, (h.finished || "").slice(0, 10)));
        tr2.appendChild(el("td", null, (hc.mapped || 0) + (hc.reused || 0)));
        tr2.appendChild(el("td", null, hc.gate_failed || 0));
        tr2.appendChild(el("td", null, hc.failed || 0));
        var td = el("td");
        td.appendChild(badge(h.monitoring || "not checked"));
        tr2.appendChild(td);
        t.appendChild(tr2);
      });
      root.appendChild(t);
    }
  }

  function start() {
    var root = document.getElementById("floodintel-status");
    if (!root) return;
    var src = root.dataset.src || base + "status.json";
    var srcBase = src.replace(/[^/]*$/, "");
    root.textContent = "Loading flood mapping status…";
    fetch(src, { cache: "no-cache" })
      .then(function (r) { if (!r.ok) throw new Error("HTTP " + r.status); return r.json(); })
      .then(function (s) { render(root, s, srcBase); })
      .catch(function (e) { root.textContent = "Flood mapping status is unavailable (" + e.message + ")."; });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
