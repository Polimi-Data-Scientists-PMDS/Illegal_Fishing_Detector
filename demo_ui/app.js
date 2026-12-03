/* ==========================================================================
   PMDS · Illegal Fishing Detector — Unified SAR + AIS Matching UI
   Pure static app (Cloudflare Pages / local HTTP / file:// fallback)
   ========================================================================== */

(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const EARTH_R = 6371000;
  const NODO_MS = 0.514444;
  const ANOM_CHARS = new Set(["a", "e", "f", "x"]);

  const STATE_COLORS = {
    o: "#22c55e",
    s: "#f59e0b",
    a: "#f43f5e",
    e: "#d946ef",
    f: "#06b6d4",
    x: "#a855f7",
    b: "#64748b",
    m: "#94a3b8",
    "-": "#475569",
  };

  const STATE_NAMES = {
    o: "Normale",
    s: "Sospetto (sotto soglia cella)",
    a: "Anomalia (a contrario)",
    e: "Anomalia (punto estremo)",
    f: "Anomalia (fuori rotta 30 min)",
    x: "Salto impossibile (>50 nodi)",
    b: "Buco nel segnale (>15 min)",
    m: "Ormeggiata (non giudicata)",
    "-": "Non giudicato (inizio/buco)",
  };

  const TEST_NAMES = {
    nessuna: "Traccia reale",
    salto: "Test: Salto 3 km a nord",
    velocita_incoerente: "Test: Velocità falsa (+10 kn)",
    giri_lenti: "Test: Giri lenti (raggio 500 m)",
    deviazione_90: "Test: Virata improvvisa 90°",
  };

  // Maritime Identification Digits (prime 3 cifre dell'MMSI -> bandiera)
  const MID_FLAGS = {
    "209": "🇨🇾 Cipro", "210": "🇨🇾 Cipro", "211": "🇩🇪 Germania", "212": "🇨🇾 Cipro",
    "218": "🇩🇪 Germania", "219": "🇩🇰 Danimarca", "220": "🇩🇰 Danimarca", "224": "🇪🇸 Spagna",
    "226": "🇫🇷 Francia", "227": "🇫🇷 Francia", "228": "🇫🇷 Francia", "229": "🇲🇹 Malta",
    "230": "🇫🇮 Finlandia", "232": "🇬🇧 Regno Unito", "233": "🇬🇧 Regno Unito", "234": "🇬🇧 Regno Unito",
    "235": "🇬🇧 Regno Unito", "236": "🇬🇮 Gibilterra", "237": "🇬🇷 Grecia", "244": "🇳🇱 Paesi Bassi",
    "245": "🇳🇱 Paesi Bassi", "246": "🇳🇱 Paesi Bassi", "247": "🇮🇹 Italia", "248": "🇲🇹 Malta",
    "249": "🇲🇹 Malta", "255": "🇵🇹 Portogallo", "256": "🇲🇹 Malta", "257": "🇳🇴 Norvegia",
    "258": "🇳🇴 Norvegia", "259": "🇳🇴 Norvegia", "261": "🇵🇱 Polonia", "265": "🇸🇪 Svezia",
    "266": "🇸🇪 Svezia", "273": "🇷🇺 Russia", "275": "🇱🇻 Lettonia", "276": "🇪🇪 Estonia",
    "277": "🇱🇹 Lituania", "304": "🇦🇬 Antigua", "305": "🇦🇬 Antigua", "311": "🇧🇸 Bahamas",
    "314": "🇧🇧 Barbados", "351": "🇵🇦 Panama", "352": "🇵🇦 Panama", "353": "🇵🇦 Panama",
    "370": "🇵🇦 Panama", "511": "🇵🇼 Palau", "538": "🇲🇭 Isole Marshall", "563": "🇸🇬 Singapore",
    "564": "🇸🇬 Singapore", "565": "🇸🇬 Singapore", "636": "🇱🇷 Liberia", "637": "🇱🇷 Liberia",
  };

  function flagFromMmsi(mmsi) {
    const s = String(mmsi || "").trim();
    if (s.length < 9) return "🏳️ MMSI non standard";
    return MID_FLAGS[s.slice(0, 3)] || `🌐 MID ${s.slice(0, 3)}`;
  }

  // Real Sentinel-1 ids are "<product>;<lon>;<lat>" (~90 chars): show scene time + position instead.
  function shortLabel(det) {
    const id = String(det.detect_id || "");
    if (id.length <= 24) return id;
    const t = String(det.tempo_scena || "").match(/T(\d{2}:\d{2})/);
    return `${t ? `${t[1]} · ` : ""}${det.detect_lat.toFixed(3)}°N ${det.detect_lon.toFixed(3)}°E`;
  }

  function kmFmt(m) {
    if (m == null || !Number.isFinite(m)) return "–";
    return m < 1000 ? `${Math.round(m)} m` : `${(m / 1000).toFixed(m < 10000 ? 2 : 1)} km`;
  }

  function median(arr) {
    const a = arr.filter((v) => v != null && Number.isFinite(v)).sort((x, y) => x - y);
    return a.length ? a[a.length >> 1] : null;
  }

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function haversineM(la1, lo1, la2, lo2) {
    const toR = Math.PI / 180;
    const f1 = la1 * toR, f2 = la2 * toR;
    const df = (la2 - la1) * toR, dl = (lo2 - lo1) * toR;
    const a = Math.sin(df / 2) ** 2 + Math.cos(f1) * Math.cos(f2) * Math.sin(dl / 2) ** 2;
    return 2 * EARTH_R * Math.asin(Math.min(1, Math.sqrt(a)));
  }

  function vaDritta(sc, i, tau) {
    const d = Math.max(sc.sog[i] || 0, 0) * NODO_MS * tau;
    const h = ((sc.cog[i] || 0) * Math.PI) / 180;
    return [
      sc.lat[i] + ((d * Math.cos(h)) / EARTH_R) * (180 / Math.PI),
      sc.lon[i] + ((d * Math.sin(h)) / (EARTH_R * Math.cos((sc.lat[i] * Math.PI) / 180))) * (180 / Math.PI),
    ];
  }

  function interp(x, xs, ys) {
    if (!xs.length) return null;
    if (x <= xs[0]) return ys[0];
    for (let k = 1; k < xs.length; k++) {
      if (x <= xs[k]) {
        const span = xs[k] - xs[k - 1] || 1;
        return ys[k - 1] + ((ys[k] - ys[k - 1]) * (x - xs[k - 1])) / span;
      }
    }
    return null;
  }

  function decodeB64Int16(str) {
    if (!str) return new Int16Array(0);
    const bin = atob(str);
    const u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return new Int16Array(u8.buffer);
  }

  function getDecodedPrev(modelObj) {
    if (!modelObj._d) {
      modelObj._d = {
        pla: decodeB64Int16(modelObj.pla),
        plo: decodeB64Int16(modelObj.plo),
        pt: decodeB64Int16(modelObj.pt),
        vla: decodeB64Int16(modelObj.vla),
        vlo: decodeB64Int16(modelObj.vlo),
      };
    }
    return modelObj._d;
  }

  function fmtTime(track, sc, i) {
    const base = new Date((track.inizio || "2025-07-01 00:00:00").replace(" ", "T"));
    if (Number.isNaN(base.getTime())) return `t+${Math.round((sc.t[i] || 0) / 60)}m`;
    const d = new Date(base.getTime() + (sc.t[i] || 0) * 1000);
    const p = (n) => String(n).padStart(2, "0");
    return `${p(d.getDate())}/${p(d.getMonth() + 1)} ${p(d.getHours())}:${p(d.getMinutes())}`;
  }

  // ---------- APPLICATION STATE ----------
  const PLAY_SPEEDS = [
    { label: "1×", ms: 240 },
    { label: "2×", ms: 125 },
    { label: "0.5×", ms: 460 },
  ];

  const app = {
    originalBundle: null,
    bundle: null,
    selectedId: null,
    filter: "all",
    search: "",
    test: "nessuna",
    oi: 0,
    playTimer: null,
    playLoop: false,
    speedIdx: 0,
    tourStep: -1,
    activeTab: "detail",
    layers: {
      infra: true,
      doppler: true,
      bgTracks: true,
      seamarks: false,
    },
  };

  // ---------- LEAFLET MAP SETUP ----------
  if (typeof L === "undefined") {
    document.body.innerHTML = `<div style="max-width:560px;margin:80px auto;padding:24px;background:#121e33;color:#e8eef7;border-radius:12px;font-family:sans-serif">
      <h2>Leaflet non caricato</h2>
      <p>La pagina richiede connessione internet per scaricare Leaflet e le tessere della mappa da <code>unpkg.com</code>.</p>
    </div>`;
    return;
  }

  const map = L.map("map", { preferCanvas: true, zoomSnap: 0.5, zoomControl: true });
  map.zoomControl.setPosition("topright");

  const BASEMAPS = {
    dark: L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}", {
      maxZoom: 16,
      attribution: "Esri, HERE, Garmin, &copy; OpenStreetMap",
    }),
    light: L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}", {
      maxZoom: 16,
      attribution: "Esri, HERE, Garmin, &copy; OpenStreetMap",
    }),
    sat: L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", {
      maxZoom: 17,
      attribution: "Esri World Imagery",
    }),
  };
  const seamarksLayer = L.tileLayer("https://tiles.openseamap.org/seamark/{z}/{x}/{y}.png", {
    maxZoom: 18,
    opacity: 0.85,
    attribution: "&copy; OpenSeaMap",
  });

  let activeBasemap = BASEMAPS.dark.addTo(map);

  const gBgTracks = L.layerGroup().addTo(map);
  const gInfra = L.layerGroup().addTo(map);
  const gDoppler = L.layerGroup().addTo(map);
  const gSar = L.layerGroup().addTo(map);
  const gActiveTrack = L.layerGroup().addTo(map);
  const gPrev = L.layerGroup().addTo(map);

  // ---------- DATA HELPERS ----------
  function priorityScore(det) {
    if (det.stato === "senza_ais") return 1000 + (det.navi_ais_vicine || 0) * 5;
    if ((det.anomalie_traccia || 0) > 0) return 800 + Math.min(det.anomalie_traccia, 150);
    if (det.stato === "ambigua") return 500;
    if (det.stato === "contesa") return 400;
    return 100 + (det.sog_nodi != null && det.sog_nodi < 6 ? 40 : 0);
  }

  function currentDet() {
    if (!app.bundle || !app.selectedId) return null;
    return app.bundle.rilevamenti.find((r) => r.detect_id === app.selectedId) || null;
  }

  function currentTrack() {
    const d = currentDet();
    if (!d || d.track_index == null) return null;
    return app.bundle.marcs.tracce[d.track_index] || null;
  }

  function currentModelName() {
    return (app.bundle && app.bundle.marcs && app.bundle.marcs.modelli && app.bundle.marcs.modelli[0]) || "300s";
  }

  function currentScenario() {
    const tr = currentTrack();
    if (!tr) return null;
    return tr.scenari[app.test] || tr.scenari.nessuna || null;
  }

  function currentModelData() {
    const sc = currentScenario();
    if (!sc) return null;
    return sc.modelli[currentModelName()] || Object.values(sc.modelli)[0] || null;
  }

  function currentOrizzonteCfg() {
    const o = app.bundle && app.bundle.marcs && app.bundle.marcs.orizzonte;
    return o ? o[currentModelName()] || null : null;
  }

  function detMatchesFilter(det) {
    if (app.filter === "dark" && det.stato !== "senza_ais") return false;
    if (app.filter === "matched" && det.stato !== "abbinata" && det.stato !== "ambigua") return false;
    if (app.filter === "anomaly" && !(det.anomalie_traccia > 0)) return false;
    if (app.filter === "ambiguous" && det.stato !== "ambigua" && det.stato !== "contesa") return false;
    if (app.filter === "slow") {
      const tr = det.track_index != null ? app.bundle.marcs.tracce[det.track_index] : null;
      const isSlow = (tr && tr.tipo === "lenta") || (det.sog_nodi != null && det.sog_nodi < 6);
      if (!isSlow) return false;
    }
    if (app.search) {
      const q = app.search.toLowerCase();
      const hay = [
        det.detect_id,
        det.mmsi,
        det.stato,
        det.tipo_nave,
        det.nota_zona,
        flagFromMmsi(det.mmsi),
      ].join(" ").toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  }

  // ---------- RENDER KPIs & LEGEND ----------
  function renderHeaderKpis() {
    const b = app.bundle;
    const rels = b.rilevamenti;
    const nInfra = b.infrastrutture.length;
    const nMatched = rels.filter((r) => r.stato === "abbinata" || r.stato === "ambigua").length;
    const nDark = rels.filter((r) => r.stato === "senza_ais").length;
    const nAnom = rels.filter((r) => (r.anomalie_traccia || 0) > 0).length;

    const day = (rels.find((r) => r.tempo_scena) || {}).tempo_scena;
    $("modePill").textContent = b.meta.modalita === "reale"
      ? `Dati reali · Danimarca${day ? ` · ${String(day).slice(0, 10)}` : ""}`
      : "Scena Demo SAR + 20 Tracce AIS Reali";
    $("valInfra").textContent = nInfra;
    $("valVessels").textContent = rels.length;
    $("valMatched").textContent = nMatched;
    $("valDark").textContent = nDark;
    $("valAnom").textContent = nAnom;

    $("kpiInfra").classList.toggle("active", app.layers.infra);
    ["kpiAll", "kpiMatched", "kpiDark", "kpiAnom"].forEach((id) => {
      const el = $(id);
      el.classList.toggle("active", el.dataset.filter === app.filter);
    });
  }

  function renderLegendStates() {
    $("legendStates").innerHTML = ["o", "s", "a", "e", "f", "x", "b", "m"]
      .map((c) => `<div><span class="swatch" style="background:${STATE_COLORS[c]}"></span>${STATE_NAMES[c]}</div>`)
      .join("");
  }

  // ---------- RENDER STATIC MAP LAYERS ----------
  function renderBaseLayers() {
    gInfra.clearLayers();
    gBgTracks.clearLayers();
    gDoppler.clearLayers();
    gSar.clearLayers();

    const b = app.bundle;

    // 1. Fixed Offshore Infrastructure (wind farms / platforms filtered out by SAR composites)
    if (app.layers.infra) {
      b.infrastrutture.forEach((inf) => {
        L.circleMarker([inf.lat, inf.lon], {
          radius: 3,
          color: "#64748b",
          weight: 1,
          fillColor: "#94a3b8",
          fillOpacity: 0.55,
        })
          .bindTooltip(`<b>Infrastruttura fissa</b> (${inf.id})<br>${inf.label}<br>Persistenza compositi: ${inf.n_windows}/4 finestre`)
          .addTo(gInfra);
      });
    }

    // 2. Background AIS tracks
    if (app.layers.bgTracks) {
      b.rilevamenti.forEach((det) => {
        if (det.track_index == null) return;
        const tr = b.marcs.tracce[det.track_index];
        if (!tr || !tr.scenari.nessuna) return;
        const sc = tr.scenari.nessuna;
        const hasAnom = (det.anomalie_traccia || 0) > 0;
        L.polyline(
          sc.lat.map((la, k) => [la, sc.lon[k]]),
          {
            color: hasAnom ? "#f59e0b" : "#38bdf8",
            weight: hasAnom ? 1.8 : 1.2,
            opacity: hasAnom ? 0.36 : 0.22,
          }
        )
          .on("click", () => selectDetection(det.detect_id, true))
          .addTo(gBgTracks);
      });
    }

    // 3. SAR Detections + Doppler Vectors
    const visible = b.rilevamenti.filter(detMatchesFilter);
    visible.forEach((det) => {
      const isSel = det.detect_id === app.selectedId;

      // Doppler vector & tolerance ring for matched detections
      if (app.layers.doppler && det.ais_lat != null && det.ais_lon != null) {
        L.polyline(
          [[det.ais_lat, det.ais_lon], [det.detect_lat, det.detect_lon]],
          {
            color: isSel ? "#38bdf8" : "#7dd3fc",
            weight: isSel ? 2.5 : 1.4,
            dashArray: "4 4",
            opacity: isSel ? 0.95 : 0.6,
          }
        )
          .bindTooltip(`Spostamento Doppler SAR↔AIS: <b>${kmFmt(det.distanza_m)}</b> (tolleranza ${kmFmt(det.tolleranza_m)})`)
          .addTo(gDoppler);

        if (isSel && det.tolleranza_m) {
          L.circle([det.ais_lat, det.ais_lon], {
            radius: det.tolleranza_m,
            color: "#38bdf8",
            weight: 1.2,
            dashArray: "5 5",
            fillColor: "#38bdf8",
            fillOpacity: 0.08,
          })
            .bindTooltip(`Raggio tolleranza Doppler: ${kmFmt(det.tolleranza_m)}`)
            .addTo(gDoppler);
        }
      }

      // SAR Marker by status
      if (det.stato === "senza_ais") {
        const icon = L.divIcon({
          className: "",
          html: `<div class="dark-pulse-wrap"><div class="dark-pulse-ring"></div><div class="dark-pulse-core"></div></div>`,
          iconSize: [22, 22],
          iconAnchor: [11, 11],
        });
        L.marker([det.detect_lat, det.detect_lon], { icon })
          .bindTooltip(
            `<b>⚠ Dark Vessel (${shortLabel(det)})</b><br>Nessun AIS compatibile<br>Navi AIS entro 20 km: <b>${det.navi_ais_vicine}</b>`
          )
          .on("click", () => selectDetection(det.detect_id, true))
          .addTo(gSar);
      } else {
        const color =
          (det.anomalie_traccia || 0) > 0 ? "#f59e0b"
            : det.stato === "ambigua" ? "#fbbf24"
            : det.stato === "contesa" ? "#a78bfa"
            : "#22c55e";
        L.circleMarker([det.detect_lat, det.detect_lon], {
          radius: isSel ? 8.5 : 6,
          color: isSel ? "#ffffff" : "#070d17",
          weight: isSel ? 2.5 : 1.5,
          fillColor: color,
          fillOpacity: 0.95,
        })
          .bindTooltip(
            `<b>${shortLabel(det)}</b> · ${det.stato.toUpperCase()}` +
            (det.mmsi ? `<br>MMSI ${det.mmsi} (${flagFromMmsi(det.mmsi)})` : "") +
            (det.anomalie_traccia ? `<br><b style="color:#f59e0b">${det.anomalie_traccia} punti anomali</b>` : "")
          )
          .on("click", () => selectDetection(det.detect_id, true))
          .addTo(gSar);
      }
    });
  }

  // ---------- RENDER ACTIVE MODEL TRACK & PREDICTION ----------
  function renderActiveTrack(fitTrack) {
    gActiveTrack.clearLayers();
    gPrev.clearLayers();

    const det = currentDet();
    const tr = currentTrack();
    const sc = currentScenario();
    const m = currentModelData();

    if (!det || !tr || !sc || !m) {
      $("playbackDock").classList.add("hidden");
      return;
    }

    // If injected anomaly test is active, show true path without anomaly dashed
    if (sc.i0 != null && tr.scenari.nessuna) {
      const base = tr.scenari.nessuna;
      L.polyline(
        base.lat.slice(sc.i0 - 1, sc.lat.length).map((la, k) => [la, base.lon[sc.i0 - 1 + k]]),
        { color: "#94a3b8", weight: 2, dashArray: "5 5", opacity: 0.75 }
      )
        .bindTooltip("Rotta reale senza anomalia inserita")
        .addTo(gActiveTrack);
    }

    // Track polyline
    L.polyline(
      sc.lat.map((la, k) => [la, sc.lon[k]]),
      { color: cssVar("--text-muted"), weight: 2.2, opacity: 0.75 }
    ).addTo(gActiveTrack);

    // Track points colored by model state
    for (let i = 0; i < sc.lat.length; i++) {
      const c = m.stato[i] || "-";
      const highlight = ANOM_CHARS.has(c) || c === "s" || c === "b";
      L.circleMarker([sc.lat[i], sc.lon[i]], {
        radius: highlight ? 4.4 : 2.8,
        weight: highlight ? 1 : 0,
        color: "#ffffff",
        fillColor: STATE_COLORS[c] || "#64748b",
        fillOpacity: 0.95,
      })
        .bindTooltip(
          `Punto ${i} · ${fmtTime(tr, sc, i)}<br>` +
          `SOG ${sc.sog[i]} nodi · COG ${sc.cog[i]}°<br>` +
          `ELBO ${m.punt[i] ?? "–"} · soglia ${m.soglia[i] ?? "–"}` +
          `<br><b>${STATE_NAMES[c] || c}</b>`
        )
        .on("click", () => jumpToTrackPoint(i))
        .addTo(gActiveTrack);
    }

    // Anomaly insertion marker
    if (sc.i0 != null) {
      L.circleMarker([sc.lat[sc.i0], sc.lon[sc.i0]], {
        radius: 11,
        color: "#f43f5e",
        weight: 2.5,
        dashArray: "3 3",
        fill: false,
      })
        .bindTooltip(`Inizio anomalia: ${TEST_NAMES[app.test]}`)
        .addTo(gActiveTrack);
    }

    // Highlight SAR midpoint AIS position
    if (det.ais_lat != null && det.ais_lon != null && app.test === "nessuna") {
      L.circleMarker([det.ais_lat, det.ais_lon], {
        radius: 6,
        color: "#38bdf8",
        weight: 2.2,
        fillColor: "#070d17",
        fillOpacity: 1,
      })
        .bindTooltip(`Posizione AIS stimata al passaggio SAR (${det.metodo || "AIS"})`)
        .addTo(gActiveTrack);
    }

    if (fitTrack) {
      const pts = sc.lat.map((la, k) => [la, sc.lon[k]]);
      pts.push([det.detect_lat, det.detect_lon]);
      map.fitBounds(L.latLngBounds(pts).pad(0.22), { maxZoom: 12 });
    }

    // Setup Playback Dock
    const hasPred = m.orig && m.orig.length > 0;
    $("playbackDock").classList.toggle("hidden", !hasPred);

    const testSel = $("testSel");
    const availableTests = Object.keys(tr.scenari);
    $("testWrap").classList.toggle("hidden", availableTests.length <= 1);
    testSel.innerHTML = availableTests
      .map((t) => `<option value="${t}" ${t === app.test ? "selected" : ""}>${TEST_NAMES[t] || t}</option>`)
      .join("");

    if (hasPred) {
      $("timeSlider").max = m.orig.length - 1;
      $("timeSlider").value = app.oi;
      renderPredictionOverlay(false);
    }
  }

  function renderPredictionOverlay(allowFollow) {
    gPrev.clearLayers();
    const tr = currentTrack();
    const sc = currentScenario();
    const m = currentModelData();
    if (!tr || !sc || !m || !m.orig || !m.orig.length) return;

    const k = Math.max(0, Math.min(app.oi, m.orig.length - 1));
    app.oi = k;
    $("timeSlider").value = k;

    const r = m.orig[k];
    const la0 = sc.lat[r], lo0 = sc.lon[r];
    const cfg = app.bundle.marcs;
    const S = cfg.scala || 1e4;
    const N = cfg.n_futuro || 24;
    const V = cfg.n_ventaglio || 6;
    const P = getDecodedPrev(m);

    // Update playback pill metadata
    $("playbackMeta").textContent = `Pt ${r}/${sc.lat.length - 1} · ${fmtTime(tr, sc, r)} · ${sc.sog[r]} kn · ${sc.cog[r]}°`;

    // True future 2h path
    const truePath = [[la0, lo0]];
    for (let i = r + 1; i < sc.lat.length && sc.t[i] - sc.t[r] <= 7201; i++) {
      if (sc.t[i] - sc.t[i - 1] > 3600) break;
      truePath.push([sc.lat[i], sc.lon[i]]);
    }
    L.polyline(truePath, { color: cssVar("--line-true"), weight: 4.5, opacity: 0.65 })
      .bindTooltip("Strada vera (2 h successive)")
      .addTo(gPrev);

    // Uncertainty fan (6 sampled VRNN trajectories)
    if ($("fanChk").checked && P.vla.length) {
      for (let j = 0; j < V; j++) {
        const b = (k * V + j) * N;
        const pts = [[la0, lo0]];
        for (let q = 0; q < N; q++) pts.push([la0 + P.vla[b + q] / S, lo0 + P.vlo[b + q] / S]);
        L.polyline(pts, { color: cssVar("--line-fan"), weight: 1.2, opacity: 0.55 })
          .bindTooltip("Traiettoria campionata dal latente VRNN")
          .addTo(gPrev);
      }
    }

    // Central VRNN trajectory
    const cen = [[la0, lo0]];
    for (let q = 0; q < N; q++) cen.push([la0 + P.pla[k * N + q] / S, lo0 + P.plo[k * N + q] / S]);
    L.polyline(cen, { color: cssVar("--line-model"), weight: 3.5 })
      .bindTooltip("Previsione del modello (traiettoria centrale)")
      .addTo(gPrev);

    // Baseline straight-line rule
    const rule = [[la0, lo0], vaDritta(sc, r, 7200)];
    L.polyline(rule, { color: cssVar("--line-rule"), weight: 2.8, dashArray: "7 6" })
      .bindTooltip('Regola "va dritta" (stessa SOG e COG)')
      .addTo(gPrev);

    // Horizon dots (30m, 1h, 2h)
    const tm = [0];
    for (let q = 0; q < N; q++) tm.push(P.pt[k * N + q] * 10);
    (cfg.orizzonti_s || [1800, 3600, 7200]).forEach((tau, q) => {
      const rad = [3.5, 5, 6.5][q];
      const tv = sc.t[r] + tau;
      const idx = sc.t.findIndex((x) => x >= tv);
      if (idx > 0 && sc.t[idx] - sc.t[idx - 1] <= 3600 && idx <= r + 40) {
        const f = (tv - sc.t[idx - 1]) / (sc.t[idx] - sc.t[idx - 1]);
        const p = [
          sc.lat[idx - 1] + f * (sc.lat[idx] - sc.lat[idx - 1]),
          sc.lon[idx - 1] + f * (sc.lon[idx] - sc.lon[idx - 1]),
        ];
        L.circleMarker(p, { radius: rad, color: cssVar("--line-true"), weight: 2, fillColor: "#070d17", fillOpacity: 1 }).addTo(gPrev);
      }
      const la = interp(tau, tm, cen.map((c) => c[0]));
      const lo = interp(tau, tm, cen.map((c) => c[1]));
      if (la != null) {
        L.circleMarker([la, lo], { radius: rad, color: cssVar("--line-model"), weight: 2, fillColor: "#ffffff", fillOpacity: 1 }).addTo(gPrev);
      }
      L.circleMarker(vaDritta(sc, r, tau), {
        radius: rad, color: cssVar("--line-rule"), weight: 2, fillColor: "#ffffff", fillOpacity: 1,
      }).addTo(gPrev);
    });

    // Cursor origin marker
    L.circleMarker([la0, lo0], {
      radius: 7.5, color: "#ffffff", weight: 2.5, fillColor: cssVar("--line-model"), fillOpacity: 1,
    })
      .bindTooltip(`Punto di partenza previsione (#${r})`)
      .addTo(gPrev);

    if (allowFollow && $("followChk").checked) {
      map.fitBounds(L.latLngBounds([...truePath, ...cen, ...rule]).pad(0.28), {
        maxZoom: 13.5,
        animate: !app.playTimer,
      });
    }
  }

  // ---------- RENDER TRIAGE LIST ----------
  function renderTriageList() {
    const items = app.bundle.rilevamenti
      .filter(detMatchesFilter)
      .slice()
      .sort((a, b) => priorityScore(b) - priorityScore(a));

    $("listCount").textContent = items.length;
    const container = $("triageList");
    if (!items.length) {
      container.innerHTML = `<div class="charts-empty">Nessun rilevamento corrisponde ai filtri attuali.<br><button class="btn btn-sm" id="clearFiltersBtn" style="margin-top:10px">Azzera filtri</button></div>`;
      $("clearFiltersBtn").addEventListener("click", () => {
        app.search = "";
        $("searchInput").value = "";
        setFilter("all");
      });
      return;
    }

    container.innerHTML = items.map((det) => {
      const sel = det.detect_id === app.selectedId ? "selected" : "";
      const isDark = det.stato === "senza_ais";
      let badge = `<span class="badge badge-ok">Abbinata</span>`;
      if (isDark) badge = `<span class="badge badge-dark">Dark Vessel</span>`;
      else if ((det.anomalie_traccia || 0) > 0) badge = `<span class="badge badge-anom">${det.anomalie_traccia} Anomalie</span>`;
      else if (det.stato === "ambigua") badge = `<span class="badge badge-amb">Ambigua</span>`;
      else if (det.stato === "contesa") badge = `<span class="badge badge-cont">Contesa</span>`;

      const sub = isDark
        ? `<span>Nessun AIS</span><span>${det.navi_ais_vicine} navi AIS &lt;20 km</span>`
        : det.mmsi
          ? `<span>MMSI ${det.mmsi}</span><span>${flagFromMmsi(det.mmsi)}</span>`
          : `<span>Contesa con MMSI ${det.secondo_mmsi || "–"}</span>`;

      const meta = isDark
        ? `${det.nota_zona || "Candidata nave scura"} · AIS più vicina ${kmFmt(det.nave_ais_piu_vicina_m)}`
        : det.distanza_m != null
          ? `Δ Doppler ${kmFmt(det.distanza_m)} / ${kmFmt(det.tolleranza_m)} · ${det.sog_nodi ?? "–"} kn`
          : det.nota_zona || `Scena ${det.scene_id}`;

      return `<button class="triage-card ${sel} ${isDark ? "is-dark" : ""}" data-id="${det.detect_id}" role="option" aria-selected="${!!sel}">
        <div class="tc-top"><span class="tc-id" title="${det.detect_id}">${shortLabel(det)}</span>${badge}</div>
        <div class="tc-sub">${sub}</div>
        <div class="tc-meta">${meta}</div>
      </button>`;
    }).join("");

    container.querySelectorAll(".triage-card").forEach((btn) => {
      btn.addEventListener("click", () => selectDetection(btn.dataset.id, true));
    });
  }

  // ---------- RENDER RIGHT INSPECTOR ----------
  function renderDetailPane() {
    const det = currentDet();
    const el = $("tabDetail");
    if (!det) {
      el.innerHTML = `<div class="charts-empty">Seleziona un rilevamento SAR dalla lista o dalla mappa per ispezionare il matching e le tracce AIS.</div>`;
      return;
    }

    const tr = currentTrack();
    const sc = currentScenario();
    const m = currentModelData();

    let badge = `<span class="badge badge-ok">Abbinata AIS</span>`;
    let verdictClass = "v-ok";
    let verdictTitle = "Comportamento regolare";
    let verdictBody = `Rilevamento SAR abbinato a MMSI ${det.mmsi} entro la tolleranza Doppler (${kmFmt(det.distanza_m)} su ${kmFmt(det.tolleranza_m)}). Nessuna anomalia rilevata dal modello sulla traccia reale.`;

    if (det.stato === "senza_ais") {
      badge = `<span class="badge badge-dark">Dark Vessel</span>`;
      verdictClass = "v-dark";
      verdictTitle = "Candidata nave scura (senza AIS)";
      verdictBody = `Il radar Sentinel-1 rileva un bersaglio in mare aperto ma nessuna nave AIS risulta compatibile (nave AIS più vicina a ${kmFmt(det.nave_ais_piu_vicina_m)}). Zona ben coperta: ${det.navi_ais_vicine} navi AIS entro 20 km. Merita verifica manuale.`;
    } else if (det.stato === "contesa") {
      badge = `<span class="badge badge-cont">Contesa</span>`;
      verdictClass = "";
      verdictTitle = "Possibile doppione / ambiguità SAR";
      verdictBody = `La nave AIS compatibile (MMSI ${det.secondo_mmsi || "–"}) è già stata abbinata a un altro rilevamento SAR più vicino. Tipico di eco radar o ambiguità in azimut.`;
    } else if ((det.anomalie_traccia || 0) > 0) {
      badge = `<span class="badge badge-anom">Anomalia AIS</span>`;
      verdictClass = "v-anom";
      verdictTitle = `Segnalazione del modello: ${det.anomalie_traccia} punti anomali`;
      verdictBody = `Abbinata a MMSI ${det.mmsi} (${flagFromMmsi(det.mmsi)}). Il modello VRNN segnala deviazioni significative dal traffico locale${det.anomalie_vicino_passaggio ? ` (${det.anomalie_vicino_passaggio} entro ±1 h dal passaggio SAR)` : ""}.`;
    } else if (det.stato === "ambigua") {
      badge = `<span class="badge badge-amb">Ambigua</span>`;
      verdictClass = "v-anom";
      verdictTitle = "Abbinamento ambiguo tra 2 navi";
      verdictBody = `Abbinata a MMSI ${det.mmsi} (${kmFmt(det.distanza_m)}), ma una seconda nave (MMSI ${det.secondo_mmsi}) è compatibile quasi allo stesso modo (${kmFmt(det.secondo_distanza_m)}).`;
    }

    let html = `
      <div class="detail-header">
        <div>
          <h3 class="detail-title mono" title="${det.detect_id}">${shortLabel(det)}</h3>
          <div class="detail-sub">${det.mmsi ? `MMSI ${det.mmsi} · ${flagFromMmsi(det.mmsi)}` : det.nota_zona || "Nessun MMSI associato"}</div>
        </div>
        ${badge}
      </div>

      <div class="verdict-box ${verdictClass}">
        <strong>${verdictTitle}</strong>
        ${verdictBody}
      </div>

      <div class="block-title">
        <span>Matching SAR ↔ AIS (Sentinel-1)</span>
        <button class="link-btn" id="focusDetBtn">Centra su mappa</button>
      </div>
      <div class="metrics-grid">
        <div class="metric-cell"><div class="metric-k">Coordinate SAR</div><div class="metric-v">${det.detect_lat.toFixed(3)}°N, ${det.detect_lon.toFixed(3)}°E</div></div>
        <div class="metric-cell"><div class="metric-k">Scarto / Tolleranza Doppler</div><div class="metric-v">${kmFmt(det.distanza_m)} / ${kmFmt(det.tolleranza_m)}</div></div>
        <div class="metric-cell"><div class="metric-k">Velocità / Tipo</div><div class="metric-v">${det.sog_nodi != null ? `${det.sog_nodi} kn` : "–"} · ${det.tipo_nave || "–"}</div></div>
        <div class="metric-cell"><div class="metric-k">Copertura AIS (&lt;20 km)</div><div class="metric-v">${det.navi_ais_vicine ?? "–"} navi</div></div>
        <div class="metric-cell"><div class="metric-k">Metodo / Età AIS</div><div class="metric-v">${det.metodo || "–"}${det.eta_ais_s != null ? ` (${det.eta_ais_s} s)` : ""}</div></div>
        <div class="metric-cell"><div class="metric-k">Buco AIS al passaggio</div><div class="metric-v">${det.buco_ais_al_passaggio_min != null ? `${det.buco_ais_al_passaggio_min} min` : "–"}</div></div>
      </div>
    `;

    // Model section if track exists
    if (tr && sc && m) {
      const n = sc.lat.length;
      const countSt = (chars) => [...m.stato].filter((c) => chars.includes(c)).length;
      const nAnom = countSt("aefx");
      const nSosp = countSt("s");
      const nBuchi = countSt("b");

      const hasPred = Boolean(m.orig && m.orig.length);
      html += `
        <div class="block-title"><span>Analisi del modello (${TEST_NAMES[app.test] || app.test})</span><span class="mono">${tr.ore} h · ${n} pt</span></div>
        ${hasPred ? `
        <div class="marcs-run-bar">
          <span id="detailPlayLabel">${app.playTimer ? "Modello in esecuzione sulla traccia…" : "Simulazione previsione VRNN & anomalie"}</span>
          <button class="btn btn-sm btn-accent" id="detailPlayBtn">${app.playTimer ? "❚❚ Ferma il modello" : "▶ Avvia il modello"}</button>
        </div>` : ""}
        <div class="metrics-grid">
          <div class="metric-cell"><div class="metric-k">Punti anomali</div><div class="metric-v" style="color:${nAnom ? "var(--warn)" : "var(--ok)"}">${nAnom} / ${n}</div></div>
          <div class="metric-cell"><div class="metric-k">Estremi / Fuori rotta / Salti</div><div class="metric-v">${countSt("e")} / ${countSt("f")} / ${countSt("x")}</div></div>
          <div class="metric-cell"><div class="metric-k">Punti sospetti</div><div class="metric-v">${nSosp}</div></div>
          <div class="metric-cell"><div class="metric-k">Buchi segnale (&gt;15m)</div><div class="metric-v">${nBuchi}</div></div>
        </div>
      `;

      // Injected test outcome banner
      if (sc.i0 != null) {
        const hitIdx = [...m.stato].findIndex((c, i) => i >= sc.i0 && ANOM_CHARS.has(c));
        if (hitIdx >= 0) {
          const delayMin = Math.round((sc.t[hitIdx] - sc.t[sc.i0]) / 60);
          html += `<div class="test-banner hit"><b>✓ Anomalia rilevata!</b> Inserita al punto ${sc.i0}, agganciata al punto ${hitIdx} (${delayMin} min dopo).</div>`;
        } else {
          html += `<div class="test-banner miss"><b>✕ Anomalia non rilevata</b> nelle 3 ore successive al punto ${sc.i0}.</div>`;
        }
      }

      // Prediction error comparison
      if (m.orig && m.orig.length) {
        const k = Math.min(app.oi, m.orig.length - 1);
        const r = m.orig[k];
        const e = m.err[k] || [];
        const cell = (a, b) => (a == null ? "<td>–</td>" : `<td class="${b != null && a < b ? "best" : ""}">${kmFmt(a)}</td>`);
        const e1m = median(m.err.map((x) => x[1]));
        const e1r = median(m.err.map((x) => x[4]));
        const validPairs = m.err.filter((x) => x[1] != null && x[4] != null);
        const winPct = validPairs.length ? Math.round((100 * validPairs.filter((x) => x[1] < x[4]).length) / validPairs.length) : null;
        const maxMed = Math.max(e1m || 1, e1r || 1);

        html += `
          <div class="block-title"><span>Previsione dal punto ${r}</span><span style="color:${STATE_COLORS[m.stato[r]]}">${(STATE_NAMES[m.stato[r]] || "").split(" (")[0]}</span></div>
          <table class="err-table">
            <tr><th>Errore posizione</th><th>30 min</th><th>1 ora</th><th>2 ore</th></tr>
            <tr><td style="color:var(--line-model);font-weight:600">Modello VRNN</td>${cell(e[0], e[3])}${cell(e[1], e[4])}${cell(e[2], e[5])}</tr>
            <tr><td style="color:var(--line-rule);font-weight:600">Va dritta</td>${cell(e[3], e[0])}${cell(e[4], e[1])}${cell(e[5], e[2])}</tr>
          </table>

          <div class="block-title"><span>Mediana errore 1 h (traccia)</span><span class="block-pill">${winPct != null ? `Modello meglio ${winPct}%` : ""}</span></div>
          <div class="bar-row">
            <div class="bar-labels"><span>Modello VRNN</span><strong class="mono">${kmFmt(e1m)}</strong></div>
            <div class="bar-track"><div class="bar-fill" style="width:${Math.round(((e1m || 0) / maxMed) * 100)}%"></div></div>
          </div>
          <div class="bar-row">
            <div class="bar-labels"><span>Regola "va dritta"</span><strong class="mono">${kmFmt(e1r)}</strong></div>
            <div class="bar-track"><div class="bar-fill fill-rule" style="width:${Math.round(((e1r || 0) / maxMed) * 100)}%"></div></div>
          </div>
        `;
      }
    }

    el.innerHTML = html;
    const focusBtn = $("focusDetBtn");
    if (focusBtn) {
      focusBtn.addEventListener("click", () => {
        map.flyTo([det.detect_lat, det.detect_lon], 11.5, { duration: 0.7 });
      });
    }
    const detailPlayBtn = $("detailPlayBtn");
    if (detailPlayBtn) {
      detailPlayBtn.addEventListener("click", () => togglePlay());
    }
  }

  // ---------- RENDER MODEL SVG CHARTS ----------
  function svgEl(tag, attrs) {
    const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    return e;
  }

  function drawChart(svg, xs, series, opts) {
    svg.innerHTML = "";
    const sc = currentScenario();
    const m = currentModelData();
    if (!sc || !m) return;

    const W = Math.max(svg.clientWidth || 320, 260);
    const H = Number(svg.getAttribute("height")) || 140;
    const ml = 42, mr = 8, mt = 8, mb = 20;
    const x0 = sc.t[0], x1 = sc.t[sc.t.length - 1] || 1;
    const X = (t) => ml + ((t - x0) / (x1 - x0 || 1)) * (W - ml - mr);
    const Y = (v) => mt + ((opts.ymax - Math.max(v, opts.ymin)) / (opts.ymax - opts.ymin || 1)) * (H - mt - mb);

    if (sc.i0 != null) {
      svg.appendChild(svgEl("rect", {
        x: X(sc.t[sc.i0]), y: mt, width: Math.max(0, W - mr - X(sc.t[sc.i0])),
        height: H - mt - mb, fill: "#f43f5e", opacity: 0.12,
      }));
    }

    const gridCol = cssVar("--chart-grid");
    const axisCol = cssVar("--chart-axis");
    opts.ticks.forEach((v) => {
      svg.appendChild(svgEl("line", { x1: ml, x2: W - mr, y1: Y(v), y2: Y(v), stroke: gridCol }));
      const t = svgEl("text", { x: ml - 5, y: Y(v) + 3.5, "text-anchor": "end", "font-size": 10, fill: axisCol });
      t.textContent = opts.fmt(v);
      svg.appendChild(t);
    });

    const stepH = x1 - x0 > 14 * 3600 ? 6 : 3;
    for (let h = 0; h * 3600 <= x1 - x0; h += stepH) {
      const t = svgEl("text", { x: X(x0 + h * 3600), y: H - 5, "text-anchor": "middle", "font-size": 10, fill: axisCol });
      t.textContent = `${h}h`;
      svg.appendChild(t);
    }

    series.forEach((s) => {
      let d = "", pen = false;
      s.y.forEach((v, i) => {
        if (v == null) { pen = false; return; }
        d += `${pen ? "L" : "M"}${X(xs[i]).toFixed(1)},${Y(v).toFixed(1)}`;
        pen = true;
      });
      if (d) {
        svg.appendChild(svgEl("path", {
          d, fill: "none", stroke: s.color,
          "stroke-width": s.width || 1.5,
          "stroke-dasharray": s.dash || "",
        }));
      }
      if (s.dotColor) {
        s.y.forEach((v, i) => {
          if (v == null) return;
          const out = v < opts.ymin;
          svg.appendChild(
            out
              ? svgEl("path", { d: `M${X(xs[i]) - 3},${Y(v) - 4}h6l-3,5z`, fill: s.dotColor(i) })
              : svgEl("circle", { cx: X(xs[i]), cy: Y(v), r: 2.2, fill: s.dotColor(i) })
          );
        });
      }
    });

    if (m.orig && m.orig.length) {
      const xc = X(sc.t[m.orig[Math.min(app.oi, m.orig.length - 1)]]);
      svg.appendChild(svgEl("line", { x1: xc, x2: xc, y1: mt, y2: H - mb, stroke: cssVar("--accent"), "stroke-width": 1.5 }));
    }

    svg.onclick = (ev) => {
      const rect = svg.getBoundingClientRect();
      const t = x0 + ((ev.clientX - rect.left - ml) / (W - ml - mr)) * (x1 - x0);
      const i = sc.t.findIndex((v) => v >= t);
      jumpToTrackPoint(i < 0 ? sc.t.length - 1 : i);
    };
  }

  function renderChartsPane() {
    const sc = currentScenario();
    const m = currentModelData();
    const hasTrack = Boolean(sc && m && m.punt && m.punt.length);
    $("chartsEmpty").classList.toggle("hidden", hasTrack);
    $("chartsWrap").classList.toggle("hidden", !hasTrack);
    if (!hasTrack) return;

    // 1. ELBO score chart
    const vals = m.punt.filter((v) => v != null);
    const sgs = m.soglia.filter((v) => v != null);
    if (vals.length) {
      const ymax = Math.max(...vals, ...(sgs.length ? sgs : [0])) + 3;
      const minSg = sgs.length ? Math.min(...sgs) : 0;
      const ymin = Math.min(Math.max(Math.min(...vals), minSg - 45), minSg - 5);
      const step = ymax - ymin > 120 ? 50 : ymax - ymin > 50 ? 20 : 10;
      const ticks = [];
      for (let v = Math.ceil(ymin / step) * step; v <= ymax; v += step) ticks.push(v);
      drawChart($("svgPunt"), sc.t, [
        { y: m.soglia, color: "#f43f5e", dash: "4 3", width: 1.3 },
        { y: m.punt, color: cssVar("--chart-line"), width: 1, dotColor: (i) => STATE_COLORS[m.stato[i]] || "#64748b" },
      ], { ymin, ymax, ticks, fmt: (v) => v });
    }

    // 2. Horizon score chart
    const so = currentOrizzonteCfg();
    const vo = so && m.orizz ? m.orizz.filter((v) => v != null) : [];
    if (so && vo.length) {
      $("svgOrizz").style.display = "";
      $("orizzSub").textContent = `Soglia fuori rotta: ${so.soglia} (${so.minuti} min, SOG ≥ ${so.sog_cancello} nodi)`;
      const ym = Math.max(0, ...vo) + 5;
      const yn = Math.min(Math.max(Math.min(...vo), 4 * so.soglia), 1.5 * so.soglia);
      const p3 = ym - yn > 300 ? 100 : ym - yn > 120 ? 50 : 20;
      const t3 = [];
      for (let v = Math.ceil(yn / p3) * p3; v <= ym; v += p3) t3.push(v);
      drawChart($("svgOrizz"), sc.t, [
        { y: sc.t.map(() => so.soglia), color: "#f43f5e", dash: "4 3", width: 1.3 },
        { y: m.orizz, color: cssVar("--chart-line"), width: 1, dotColor: (i) => STATE_COLORS[m.stato[i]] || "#64748b" },
      ], { ymin: yn, ymax: ym, ticks: t3, fmt: (v) => v });
    } else {
      $("svgOrizz").style.display = "none";
      $("orizzSub").textContent = "Punteggio a orizzonte non valutato (velocità < 2 nodi o dati non presenti).";
    }

    // 3. 1h Prediction error chart
    if (m.orig && m.orig.length && m.err && m.err.length) {
      $("svgErr").style.display = "";
      const xs = m.orig.map((r) => sc.t[r]);
      const em = m.err.map((e) => (e[1] == null ? null : e[1] / 1000));
      const er = m.err.map((e) => (e[4] == null ? null : e[4] / 1000));
      const top = Math.max(1, ...em.filter((v) => v != null), ...er.filter((v) => v != null));
      const p2 = top > 20 ? 10 : top > 8 ? 4 : top > 3 ? 1 : 0.5;
      const t2 = [];
      for (let v = 0; v <= top; v += p2) t2.push(v);
      drawChart($("svgErr"), xs, [
        { y: er, color: cssVar("--line-rule"), width: 1.6 },
        { y: em, color: cssVar("--line-model"), width: 1.9 },
      ], { ymin: 0, ymax: top * 1.06, ticks: t2, fmt: (v) => `${v}km` });
    } else {
      $("svgErr").style.display = "none";
    }
    const errSub = $("svgErr").parentElement.querySelector(".chart-sub");
    errSub.textContent = $("svgErr").style.display === "none"
      ? "Non disponibile: per questa traccia non sono salvate previsioni VRNN."
      : 'Modello VRNN (blu) vs regola "va dritta" (arancio)';
  }

  // ---------- RENDER BENCHMARK & PIPELINE TAB ----------
  function renderBenchmarkPane() {
    const bm = app.bundle.benchmark;
    const sar = bm && bm.sar_benchmark_20250701;
    if (!bm || !sar || !bm.prese) {
      $("tabBenchmark").innerHTML = `<div class="charts-empty">Questo dataset non contiene le metriche di benchmark.</div>`;
      return;
    }
    const rows = [
      ["Velocità dichiarata (+10 nodi)", bm.prese.velocita_incoerente],
      ["Salto di posizione (3 km)", bm.prese.salto],
      ["Giri lenti (raggio 500 m, 3 kn)", bm.prese.giri_lenti],
      ["Virata improvvisa di 90°", bm.prese.deviazione_90],
    ];

    $("tabBenchmark").innerHTML = `
      <div class="bench-card">
        <h3>Pipeline SAR Sentinel-1 (${sar.data})</h3>
        <div class="detail-sub" style="margin-bottom:8px">${sar.area} · ${sar.scene} scene Sentinel-1 IW</div>
        <div class="metrics-grid">
          <div class="metric-cell"><div class="metric-k">Rilevamenti CFAR grezzi</div><div class="metric-v">${sar.rilevamenti_grezzi.toLocaleString("it-IT")}</div></div>
          <div class="metric-cell"><div class="metric-k">Infrastrutture filtrate</div><div class="metric-v">${sar.infrastrutture_stabili.toLocaleString("it-IT")}</div></div>
          <div class="metric-cell"><div class="metric-k">Navi rilevate (&gt;200 m)</div><div class="metric-v" style="color:var(--ok)">${sar.navi_sar.toLocaleString("it-IT")}</div></div>
          <div class="metric-cell"><div class="metric-k">Prossima regione pronta</div><div class="metric-v">Canale di Sicilia</div></div>
        </div>
      </div>

      <div class="bench-card">
        <h3>Modello VRNN · Anomalie rilevate (4.000 test)</h3>
        ${rows.map(([label, val]) => `
          <div class="bar-row">
            <div class="bar-labels"><span>${label}</span><strong class="mono">${(val * 100).toFixed(1)}%</strong></div>
            <div class="bar-track"><div class="bar-fill ${val >= 0.85 ? "fill-ok" : ""}" style="width:${Math.round(val * 100)}%"></div></div>
          </div>`).join("")}
        <div class="metrics-grid" style="margin-top:9px">
          <div class="metric-cell"><div class="metric-k">Falsi allarmi (in moto)</div><div class="metric-v">${(bm.falsi_movimento * 100).toFixed(1)}%</div></div>
          <div class="metric-cell"><div class="metric-k">Falsi allarmi (lente)</div><div class="metric-v" style="color:var(--ok)">${(bm.falsi_lente * 100).toFixed(1)}%</div></div>
        </div>
      </div>

      <div class="bench-card">
        <h3>Previsione traiettoria a 1 ora (59.023 finestre)</h3>
        <div class="bar-row">
          <div class="bar-labels"><span>Modello VRNN (base + tabella corrente)</span><strong class="mono">${kmFmt(bm.errore_1h_modello)}</strong></div>
          <div class="bar-track"><div class="bar-fill" style="width:${Math.round((bm.errore_1h_modello / bm.errore_1h_regola) * 100)}%"></div></div>
        </div>
        <div class="bar-row">
          <div class="bar-labels"><span>Regola "va dritta" (baseline)</span><strong class="mono">${kmFmt(bm.errore_1h_regola)}</strong></div>
          <div class="bar-track"><div class="bar-fill fill-rule" style="width:100%"></div></div>
        </div>
        <div class="detail-sub">A 1 ora il modello batte la baseline nel <b>${Math.round(bm.meglio_1h * 100)}%</b> delle finestre (90° pct: ${kmFmt(bm.errore_1h_p90_modello)} vs ${kmFmt(bm.errore_1h_p90_regola)}).</div>
      </div>

      <div class="disclaimer-box">
        <strong>Nota metodologica:</strong> sia un rilevamento <code>senza_ais</code> sia un'anomalia del modello sono segnali di <b>triage operativo</b> per prioritizzare il lavoro degli analisti, non una prova automatica di pesca illegale.
      </div>
    `;
  }

  // ---------- SELECTION & PLAYBACK ----------
  function syncPlayUi() {
    const running = Boolean(app.playTimer);
    $("playBtn").textContent = running ? "❚❚ Ferma" : "▶ Avvia il modello";
    $("dockLiveBadge").classList.toggle("hidden", !running);
    $("storyLiveBadge").classList.toggle("hidden", !(running && app.tourStep >= 0));
    const detailBtn = $("detailPlayBtn");
    if (detailBtn) detailBtn.textContent = running ? "❚❚ Ferma il modello" : "▶ Avvia il modello";
    const detailLabel = $("detailPlayLabel");
    if (detailLabel) detailLabel.textContent = running ? "Modello in esecuzione sulla traccia…" : "Simulazione previsione VRNN & anomalie";
    const tourPlayBtn = document.querySelector("#storyActions [data-role='tour-play']");
    if (tourPlayBtn) {
      tourPlayBtn.textContent = running ? "❚❚ Metti in pausa il modello" : "▶ Avvia il modello";
      tourPlayBtn.classList.toggle("active", running);
    }
  }

  function stopPlay() {
    if (app.playTimer) {
      clearInterval(app.playTimer);
      app.playTimer = null;
    }
    app.playLoop = false;
    syncPlayUi();
  }

  function startPlay({ loop = false, startIdx = null } = {}) {
    const m = currentModelData();
    if (!m || !m.orig || !m.orig.length) return;
    if (app.playTimer) clearInterval(app.playTimer);
    app.playLoop = loop;
    if (startIdx != null) {
      app.oi = Math.max(0, Math.min(startIdx, m.orig.length - 1));
      renderPredictionOverlay(false);
      renderDetailPane();
      renderChartsPane();
    } else if (app.oi >= m.orig.length - 1) {
      app.oi = 0;
    }
    const tickMs = PLAY_SPEEDS[app.speedIdx].ms;
    app.playTimer = setInterval(() => {
      const curM = currentModelData();
      if (!curM || !curM.orig || !curM.orig.length) return stopPlay();
      if (app.oi >= curM.orig.length - 1) {
        if (app.playLoop) {
          const sc = currentScenario();
          app.oi = sc && sc.i0 != null ? Math.max(0, curM.orig.findIndex((r) => r >= sc.i0 - 4)) : 0;
        } else {
          return stopPlay();
        }
      } else {
        app.oi++;
      }
      renderPredictionOverlay(true);
      renderDetailPane();
      renderChartsPane();
    }, tickMs);
    syncPlayUi();
  }

  function togglePlay(opts = {}) {
    if (app.playTimer) stopPlay();
    else startPlay(opts);
  }

  function applyTestScenario(testName, { autoPlay = false, loop = false } = {}) {
    stopPlay();
    app.test = testName;
    $("testSel").value = testName;
    const sc = currentScenario();
    const m = currentModelData();
    let startIdx = 0;
    if (sc && m && m.orig.length) {
      startIdx = sc.i0 == null ? 0 : Math.max(0, m.orig.findIndex((r) => r >= sc.i0 - 4));
      app.oi = startIdx;
    }
    renderActiveTrack(sc && sc.i0 != null);
    renderDetailPane();
    renderChartsPane();
    if (autoPlay && m && m.orig.length) {
      startPlay({ loop, startIdx });
    }
  }

  function selectDetection(detectId, fly = true) {
    stopPlay();
    app.selectedId = detectId;
    app.test = "nessuna";

    const det = currentDet();
    const m = currentModelData();
    if (det && m && m.orig && m.orig.length) {
      const targetPt = det.ais_point_idx != null ? det.ais_point_idx : m.orig[0];
      const idx = m.orig.findIndex((r) => r >= targetPt);
      app.oi = idx >= 0 ? idx : 0;
    } else {
      app.oi = 0;
    }

    renderBaseLayers();
    renderTriageList();
    renderActiveTrack(fly);
    renderDetailPane();
    renderChartsPane();

    if (det && det.track_index == null && fly) {
      map.flyTo([det.detect_lat, det.detect_lon], 10.5, { duration: 0.75 });
    }
  }

  function jumpToTrackPoint(ptIdx) {
    const m = currentModelData();
    if (!m || !m.orig || !m.orig.length) return;
    let k = m.orig.findIndex((r) => r >= ptIdx);
    if (k < 0) k = m.orig.length - 1;
    app.oi = k;
    renderPredictionOverlay(true);
    renderDetailPane();
    renderChartsPane();
  }

  function setFilter(f) {
    app.filter = f;
    document.querySelectorAll("#filterPills .pill").forEach((p) => {
      p.classList.toggle("active", p.dataset.filter === f);
    });
    renderHeaderKpis();
    renderBaseLayers();
    renderTriageList();
  }

  function fitOverview() {
    const bb = app.bundle && app.bundle.meta && app.bundle.meta.bbox;
    if (bb && bb.length === 4) {
      map.fitBounds([[bb[1], bb[0]], [bb[3], bb[2]]], { padding: [24, 24] });
    } else {
      map.setView([56.1, 10.8], 6.5);
    }
  }

  // ---------- GUIDED 5-STEP DEMO TOUR (FOR DEC 2 PRESENTATION) ----------
  function renderStoryActions(actions) {
    const box = $("storyActions");
    if (!actions || !actions.length) {
      box.innerHTML = "";
      box.classList.add("hidden");
      return;
    }
    box.classList.remove("hidden");
    box.innerHTML = actions
      .map((a, i) => `<button class="story-action-btn ${a.active ? "active" : ""}" data-idx="${i}" ${a.role ? `data-role="${a.role}"` : ""}>${a.label}</button>`)
      .join("");
    box.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => actions[Number(btn.dataset.idx)].onClick(btn));
    });
  }

  function hasPrediction(det) {
    if (!det || det.track_index == null) return false;
    const tr = app.bundle.marcs.tracce[det.track_index];
    const sc = tr && tr.scenari.nessuna;
    return Boolean(sc && Object.values(sc.modelli).some((m) => m.orig && m.orig.length));
  }
  function tourNotice(text) {
    $("storyActions").classList.remove("hidden");
    $("storyActions").innerHTML = `<div class="test-banner miss" style="margin-top:0"><b>Nota:</b> ${text}</div>`;
  }

  const TOUR_STEPS = [
    {
      title: "1. Occhio radar Sentinel-1 & filtro infrastrutture",
      body: "Il radar SAR vede le navi anche di notte e tra le nuvole, ma rileva anche pale eoliche e piattaforme offshore (rombi grigi). I compositi multi-mese + DBSCAN PostGIS rimuovono automaticamente le strutture fisse (1.750 nel test Danimarca).",
      action: () => {
        stopPlay();
        app.layers.infra = true;
        $("layInfra").checked = true;
        setFilter("all");
        app.selectedId = null;
        renderBaseLayers();
        renderActiveTrack(false);
        renderDetailPane();
        fitOverview();
        renderStoryActions([
          {
            label: "✦ Nascondi / Mostra infrastrutture fisse",
            active: true,
            onClick: (btn) => {
              app.layers.infra = !app.layers.infra;
              $("layInfra").checked = app.layers.infra;
              btn.classList.toggle("active", app.layers.infra);
              btn.textContent = app.layers.infra ? "✦ Nascondi infrastrutture fisse" : "✦ Mostra infrastrutture fisse";
              renderHeaderKpis();
              renderBaseLayers();
            },
          },
        ]);
      },
    },
    {
      title: "2. Smascherare le Dark Vessels (senza AIS)",
      body: "Abbinando i rilevamenti SAR ai messaggi AIS della Danish Maritime Authority, i bersagli rossi pulsanti non hanno alcuna nave AIS compatibile pur trovandosi in aree con alta copertura AIS. Sono le candidate 'dark vessels' ad alta priorità di triage.",
      action: () => {
        stopPlay();
        app.layers.infra = false;
        $("layInfra").checked = false;
        setFilter("dark");
        const dark = app.bundle.rilevamenti.find((r) => r.stato === "senza_ais");
        if (dark) selectDetection(dark.detect_id, true);
        switchTab("detail");
        renderStoryActions([]);
      },
    },
    {
      title: "3. Matching fisico SAR ↔ AIS (effetto Doppler)",
      body: "Una nave veloce in movimento appare spostata lungo l'orbita del satellite Sentinel-1 (~70 s × velocità radiale). Il matching calcola una tolleranza adattiva (cerchio tratteggiato) e collega il punto SAR alla posizione AIS reale al passaggio.",
      action: () => {
        stopPlay();
        app.layers.doppler = true;
        $("layDoppler").checked = true;
        setFilter("all");
        const fast = app.bundle.rilevamenti.find((r) => r.detect_id === "S1A_DK_009")
          || app.bundle.rilevamenti.find((r) => r.stato === "abbinata" && (r.sog_nodi || 0) >= 8 && (r.anomalie_traccia || 0) === 0)
          || app.bundle.rilevamenti.find((r) => r.stato === "abbinata");
        if (fast) {
          selectDetection(fast.detect_id, false);
          switchTab("detail");
          map.flyTo([fast.detect_lat, fast.detect_lon], 12, { duration: 0.8 });
        }
        renderStoryActions([]);
      },
    },
    {
      title: "4. Modello live su rotta reale (avvio automatico)",
      body: "Sulle navi abbinate parte il modello VRNN, che avanza automaticamente sulla traccia reale mostrando la previsione (blu + ventaglio) rispetto alla baseline 'va dritta' (arancio), sincronizzato con i punteggi ELBO e fuori-rotta nei grafici a destra.",
      action: () => {
        setFilter("anomaly");
        const rels = app.bundle.rilevamenti;
        const anom = rels.find((r) => (r.anomalie_traccia || 0) > 10 && hasPrediction(r))
          || rels.find(hasPrediction);
        if (!anom) {
          stopPlay();
          const fallback = rels.find((r) => (r.anomalie_traccia || 0) > 10) || rels.find((r) => r.track_index != null);
          if (fallback) { selectDetection(fallback.detect_id, true); switchTab("charts"); }
          tourNotice("in questo dataset nessun rilevamento ha previsioni VRNN salvate: si vedono punteggi e anomalie, ma non la previsione animata.");
          return;
        }
        if (anom) {
          selectDetection(anom.detect_id, true);
          switchTab("charts");
          startPlay({ loop: true, startIdx: 0 });
        }
        renderStoryActions([
          {
            label: "❚❚ Metti in pausa il modello",
            role: "tour-play",
            active: true,
            onClick: () => togglePlay({ loop: true }),
          },
          {
            label: "↺ Riparti dall'inizio",
            onClick: () => startPlay({ loop: true, startIdx: 0 }),
          },
        ]);
        syncPlayUi();
      },
    },
    {
      title: "5. Stress-test del modello: anomalia iniettata live",
      body: "Su una rotta reale pulita iniettiamo un comportamento sospetto ('Giri lenti', raggio 500 m a 3 nodi). Il modello parte automaticamente da subito prima dell'anomalia: guarda la nave divergere dalla previsione blu e far scattare l'allarme in tempo reale!",
      action: () => {
        setFilter("all");
        const clean = app.bundle.rilevamenti.find((r) => r.detect_id === "S1A_DK_009")
          || app.bundle.rilevamenti.find((r) => r.track_index != null && app.bundle.marcs.tracce[r.track_index].scenari.giri_lenti);
        if (!clean) {
          stopPlay();
          tourNotice("in questo dataset non ci sono tracce con anomalie inserite di prova (servono le tracce di validazione del visore).");
          return;
        }
        if (clean) {
          selectDetection(clean.detect_id, false);
          switchTab("detail");
          const tr = app.bundle.marcs.tracce[clean.track_index];
          const hasGiri = tr && tr.scenari.giri_lenti;
          if (hasGiri) {
            applyTestScenario("giri_lenti", { autoPlay: true, loop: true });
          } else {
            startPlay({ loop: true, startIdx: 0 });
          }
        }
        const switchTest = (t) => {
          const tr = currentTrack();
          if (tr && tr.scenari[t]) {
            applyTestScenario(t, { autoPlay: true, loop: true });
            document.querySelectorAll("#storyActions [data-role^='test-']").forEach((b) => {
              b.classList.toggle("active", b.dataset.role === `test-${t}`);
            });
          }
        };
        renderStoryActions([
          { label: "Giri lenti", role: "test-giri_lenti", active: true, onClick: () => switchTest("giri_lenti") },
          { label: "Salto 3 km", role: "test-salto", onClick: () => switchTest("salto") },
          { label: "Velocità +10 kn", role: "test-velocita_incoerente", onClick: () => switchTest("velocita_incoerente") },
          { label: "❚❚ Metti in pausa il modello", role: "tour-play", active: true, onClick: () => togglePlay({ loop: true }) },
        ]);
        syncPlayUi();
      },
    },
  ];

  function openTourStep(idx) {
    app.tourStep = idx;
    const step = TOUR_STEPS[idx];
    $("storyCard").classList.remove("hidden");
    $("storyStep").textContent = `Tappa ${idx + 1} / ${TOUR_STEPS.length}`;
    $("storyTitle").textContent = step.title;
    $("storyBody").textContent = step.body;
    $("storyPrev").disabled = idx === 0;
    $("storyNext").textContent = idx === TOUR_STEPS.length - 1 ? "Fine ✓" : "Avanti →";
    $("storyDots").innerHTML = TOUR_STEPS.map((_, i) => `<span class="story-dot ${i === idx ? "active" : ""}"></span>`).join("");
    step.action();
    syncPlayUi();
  }

  function closeTour() {
    stopPlay();
    app.tourStep = -1;
    $("storyCard").classList.add("hidden");
    syncPlayUi();
  }

  function switchTab(name) {
    app.activeTab = name;
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
    document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
    const mapId = { detail: "tabDetail", charts: "tabCharts", benchmark: "tabBenchmark" };
    $(mapId[name]).classList.add("active");
    if (name === "charts") renderChartsPane();
  }

  // ---------- CLIENT-SIDE CSV PARSER & IMPORTER ----------
  function parseCsv(text) {
    const rows = [];
    let row = [], cell = "", inQuotes = false;
    for (let i = 0; i < text.length; i++) {
      const ch = text[i];
      if (inQuotes) {
        if (ch === '"' && text[i + 1] === '"') { cell += '"'; i++; }
        else if (ch === '"') inQuotes = false;
        else cell += ch;
      } else {
        if (ch === '"') inQuotes = true;
        else if (ch === ",") { row.push(cell); cell = ""; }
        else if (ch === "\n" || ch === "\r") {
          if (ch === "\r" && text[i + 1] === "\n") i++;
          row.push(cell); cell = "";
          if (row.length > 1 || row[0] !== "") rows.push(row);
          row = [];
        } else cell += ch;
      }
    }
    if (cell !== "" || row.length) { row.push(cell); rows.push(row); }
    if (!rows.length) return [];
    const headers = rows[0].map((h) => h.replace(/^\uFEFF/, "").trim());
    return rows.slice(1).map((r) => {
      const obj = {};
      headers.forEach((h, i) => { obj[h] = (r[i] ?? "").trim(); });
      return obj;
    });
  }

  const numOrNull = (v) => {
    if (v == null || v === "") return null;
    const x = Number(v);
    return Number.isFinite(x) ? x : null;
  };
  const boolCsv = (v) => ["true", "1", "t", "yes", "si"].includes(String(v || "").trim().toLowerCase());

  function stateCharFromRow(r) {
    const buco = boolCsv(r.buco_segnale);
    if (boolCsv(r.salto_impossibile)) return "x";
    if (boolCsv(r.estremo) && !buco) return "e";
    if (boolCsv(r.fuori_rotta)) return "f";
    if (boolCsv(r.anomalia)) return "a";
    if (buco) return "b";
    if (boolCsv(r.sospetto)) return "s";
    if (r.esito_finestra === "ormeggiata") return "m";
    if (numOrNull(r.punteggio) != null && (numOrNull(r.storia) || 0) > 3) return "o";
    return "-";
  }

  async function handleCsvImport() {
    const fAbb = $("fileAbbinamenti").files[0];
    const fPunti = $("filePunti").files[0];
    const fInfra = $("fileInfra").files[0];
    const status = $("importStatus");

    if (!fAbb) {
      status.textContent = "Seleziona almeno abbinamenti.csv o anomalie_rilevamenti.csv.";
      return;
    }

    status.textContent = "Lettura CSV in corso…";
    const abbRows = parseCsv(await fAbb.text());
    const puntiRows = fPunti ? parseCsv(await fPunti.text()) : [];
    const infraRows = fInfra ? parseCsv(await fInfra.text()) : [];

    // Group punti by detect_id
    const perDet = new Map();
    puntiRows.forEach((r) => {
      if (!r.detect_id) return;
      if (!perDet.has(r.detect_id)) perDet.set(r.detect_id, []);
      perDet.get(r.detect_id).push(r);
    });

    const tracce = [];
    const detToTrackIdx = new Map();
    perDet.forEach((righe, detId) => {
      righe.sort((a, b) => (a.Timestamp || "").localeCompare(b.Timestamp || ""));
      const t0 = Date.parse((righe[0].Timestamp || "").replace(" ", "T") + "Z") || 0;
      const lat = [], lon = [], sog = [], cog = [], punt = [], soglia = [], orizz = [], ts = [];
      let st = "";
      righe.forEach((r, idx) => {
        const la = numOrNull(r.Latitude), lo = numOrNull(r.Longitude);
        if (la == null || lo == null) return;
        lat.push(la); lon.push(lo);
        sog.push(numOrNull(r.SOG) ?? 0);
        cog.push(Math.round(numOrNull(r.COG) ?? 0));
        punt.push(numOrNull(r.punteggio));
        soglia.push(numOrNull(r.soglia));
        orizz.push(numOrNull(r.punteggio_orizzonte));
        st += stateCharFromRow(r);
        const ti = Date.parse((r.Timestamp || "").replace(" ", "T") + "Z");
        ts.push(Number.isFinite(ti) && t0 ? Math.round((ti - t0) / 1000) : idx * 300);
      });
      if (!lat.length) return;
      const sogMed = median(sog) ?? 0;
      const ore = ts.length > 1 ? Math.round(((ts[ts.length - 1] - ts[0]) / 3600) * 10) / 10 : 0;
      detToTrackIdx.set(detId, tracce.length);
      tracce.push({
        mmsi: Number(righe[0].MMSI) || 0,
        giorno: (righe[0].Timestamp || "").slice(0, 10),
        inizio: (righe[0].Timestamp || "").slice(0, 19),
        ore,
        sog_mediana: Math.round(sogMed * 10) / 10,
        tipo: sogMed >= 6 ? "veloce" : "lenta",
        scenari: {
          nessuna: {
            i0: null, t: ts, lat, lon, sog, cog,
            modelli: { "300s": { punt, soglia, orizz, stato: st, orig: [], pla: "", plo: "", pt: "", vla: "", vlo: "", err: [] } },
          },
        },
      });
    });

    const rilevamenti = [];
    const lats = [], lons = [];
    abbRows.forEach((r) => {
      const dlat = numOrNull(r.detect_lat), dlon = numOrNull(r.detect_lon);
      if (dlat == null || dlon == null) return;
      lats.push(dlat); lons.push(dlon);
      const tIdx = detToTrackIdx.has(r.detect_id) ? detToTrackIdx.get(r.detect_id) : null;
      let aisLat = null, aisLon = null, aisPi = null;
      if (tIdx != null) {
        const sc = tracce[tIdx].scenari.nessuna;
        let bestD = Infinity;
        sc.lat.forEach((la, i) => {
          const d = haversineM(dlat, dlon, la, sc.lon[i]);
          if (d < bestD) { bestD = d; aisPi = i; aisLat = la; aisLon = sc.lon[i]; }
        });
      }
      rilevamenti.push({
        detect_id: r.detect_id,
        scene_id: r.scene_id || "",
        tempo_scena: r.tempo_scena || "",
        detect_lat: dlat, detect_lon: dlon,
        ais_lat: aisLat, ais_lon: aisLon, ais_point_idx: aisPi,
        stato: r.stato || "senza_ais",
        mmsi: r.mmsi || "",
        track_index: tIdx,
        distanza_m: numOrNull(r.distanza_m),
        tolleranza_m: numOrNull(r.tolleranza_m),
        metodo: r.metodo || "",
        eta_ais_s: numOrNull(r.eta_ais_s),
        sog_nodi: numOrNull(r.sog_nodi),
        tipo_nave: r.tipo_nave || "",
        lunghezza: numOrNull(r.lunghezza),
        n_candidati: numOrNull(r.n_candidati) ?? 0,
        secondo_mmsi: r.secondo_mmsi || "",
        secondo_distanza_m: numOrNull(r.secondo_distanza_m),
        navi_ais_vicine: numOrNull(r.navi_ais_vicine) ?? 0,
        nave_ais_piu_vicina_m: numOrNull(r.nave_ais_piu_vicina_m),
        esito_marcs: r.esito_marcs || null,
        anomalie_traccia: numOrNull(r.anomalie_traccia) ?? 0,
        anomalie_vicino_passaggio: numOrNull(r.anomalie_vicino_passaggio) ?? 0,
        fuori_rotta: numOrNull(r.fuori_rotta) ?? 0,
        salti_impossibili: numOrNull(r.salti_impossibili) ?? 0,
        buchi_segnale: numOrNull(r.buchi_segnale) ?? 0,
        punteggio_meno_soglia_min: numOrNull(r.punteggio_meno_soglia_min),
        buco_ais_al_passaggio_min: numOrNull(r.buco_ais_al_passaggio_min),
        nota_zona: "",
      });
    });

    const infrastrutture = [];
    infraRows.forEach((r, i) => {
      let lat = numOrNull(r.lat || r.detect_lat || r.latitude);
      let lon = numOrNull(r.lon || r.detect_lon || r.longitude);
      if ((lat == null || lon == null) && r.geom) {
        const m = r.geom.match(/POINT\s*\(\s*([-\d.]+)\s+([-\d.]+)\s*\)/i);
        if (m) { lon = Number(m[1]); lat = Number(m[2]); }
      }
      if (lat == null || lon == null) return;
      infrastrutture.push({
        id: r.infra_id || `INF_${i + 1}`,
        lat, lon,
        n_windows: numOrNull(r.n_windows) ?? 4,
        label: r.label || r.region || "Infrastruttura offshore fissa",
      });
    });

    const newBundle = {
      meta: {
        modalita: "reale",
        titolo: fAbb.name,
        sottotitolo: "Importato client-side da CSV reali",
        creato: new Date().toISOString().slice(0, 16).replace("T", " "),
        bbox: lats.length ? [Math.min(...lons), Math.min(...lats), Math.max(...lons), Math.max(...lats)] : [7, 53, 15, 57],
      },
      benchmark: app.originalBundle.benchmark,
      infrastrutture,
      rilevamenti,
      marcs: {
        ...app.originalBundle.marcs,
        test: ["nessuna"],
        tracce,
      },
    };

    loadBundle(newBundle);
    status.textContent = `Caricati ${rilevamenti.length} rilevamenti SAR, ${infrastrutture.length} infrastrutture, ${tracce.length} tracce AIS.`;
    $("importModal").classList.add("hidden");
  }

  // ---------- WIRE EVENTS ----------
  function bindEvents() {
    $("kpiInfra").addEventListener("click", () => {
      app.layers.infra = !app.layers.infra;
      $("layInfra").checked = app.layers.infra;
      renderHeaderKpis();
      renderBaseLayers();
    });
    ["kpiAll", "kpiMatched", "kpiDark", "kpiAnom"].forEach((id) => {
      $(id).addEventListener("click", () => setFilter($(id).dataset.filter));
    });

    $("layInfra").addEventListener("change", (e) => { app.layers.infra = e.target.checked; renderHeaderKpis(); renderBaseLayers(); });
    $("layDoppler").addEventListener("change", (e) => { app.layers.doppler = e.target.checked; renderBaseLayers(); });
    $("layBgTracks").addEventListener("change", (e) => { app.layers.bgTracks = e.target.checked; renderBaseLayers(); });
    $("laySeamarks").addEventListener("change", (e) => {
      app.layers.seamarks = e.target.checked;
      if (app.layers.seamarks) seamarksLayer.addTo(map);
      else map.removeLayer(seamarksLayer);
    });

    $("resetViewBtn").addEventListener("click", fitOverview);
    $("searchInput").addEventListener("input", (e) => { app.search = e.target.value.trim(); renderBaseLayers(); renderTriageList(); });

    document.querySelectorAll("#filterPills .pill").forEach((p) => {
      p.addEventListener("click", () => setFilter(p.dataset.filter));
    });

    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.addEventListener("click", () => switchTab(b.dataset.tab));
    });

    $("basemapSel").addEventListener("change", (e) => {
      map.removeLayer(activeBasemap);
      activeBasemap = BASEMAPS[e.target.value].addTo(map);
      if (app.layers.seamarks) seamarksLayer.bringToFront();
    });

    $("themeBtn").addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      $("themeBtn").textContent = next === "dark" ? "☀" : "☾";
      // Sync basemap automatically if matching default dark/light
      const bmSel = $("basemapSel");
      if (bmSel.value !== "sat") {
        bmSel.value = next;
        map.removeLayer(activeBasemap);
        activeBasemap = BASEMAPS[next].addTo(map);
      }
      renderActiveTrack(false);
      renderChartsPane();
    });

    // Playback controls
    $("timeSlider").addEventListener("input", (e) => {
      app.oi = Number(e.target.value);
      renderPredictionOverlay(true);
      renderDetailPane();
      renderChartsPane();
    });
    $("prevPtBtn").addEventListener("click", () => {
      if (app.oi > 0) { app.oi--; renderPredictionOverlay(true); renderDetailPane(); renderChartsPane(); }
    });
    $("nextPtBtn").addEventListener("click", () => {
      const m = currentModelData();
      if (m && app.oi < m.orig.length - 1) { app.oi++; renderPredictionOverlay(true); renderDetailPane(); renderChartsPane(); }
    });
    $("playBtn").addEventListener("click", () => togglePlay());
    $("speedBtn").addEventListener("click", () => {
      app.speedIdx = (app.speedIdx + 1) % PLAY_SPEEDS.length;
      $("speedBtn").textContent = PLAY_SPEEDS[app.speedIdx].label;
      if (app.playTimer) startPlay({ loop: app.playLoop });
    });
    $("fanChk").addEventListener("change", () => renderPredictionOverlay(false));
    $("testSel").addEventListener("change", (e) => applyTestScenario(e.target.value));

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        if (!$("importModal").classList.contains("hidden")) $("importModal").classList.add("hidden");
        else if (app.tourStep >= 0) closeTour();
        return;
      }
      if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
      const m = currentModelData();
      if (!m || !m.orig || !m.orig.length) return;
      if (e.code === "Space") {
        e.preventDefault();
        togglePlay({ loop: app.tourStep >= 0 });
      } else if (e.key === "ArrowRight" && app.oi < m.orig.length - 1) {
        app.oi++; renderPredictionOverlay(true); renderDetailPane(); renderChartsPane();
      } else if (e.key === "ArrowLeft" && app.oi > 0) {
        app.oi--; renderPredictionOverlay(true); renderDetailPane(); renderChartsPane();
      }
    });

    // Legend toggle
    $("legendToggle").addEventListener("click", () => {
      const body = $("legendBody");
      const open = body.classList.toggle("hidden");
      $("legendToggle").textContent = open ? "Legenda ▾" : "Legenda ▴";
    });

    // Guided tour
    $("tourBtn").addEventListener("click", () => openTourStep(0));
    $("storyClose").addEventListener("click", closeTour);
    $("storyPrev").addEventListener("click", () => { if (app.tourStep > 0) openTourStep(app.tourStep - 1); });
    $("storyNext").addEventListener("click", () => {
      if (app.tourStep < TOUR_STEPS.length - 1) openTourStep(app.tourStep + 1);
      else closeTour();
    });

    // Import modal
    $("importBtn").addEventListener("click", () => $("importModal").classList.remove("hidden"));
    $("importClose").addEventListener("click", () => $("importModal").classList.add("hidden"));
    $("importModal").addEventListener("click", (e) => { if (e.target === $("importModal")) $("importModal").classList.add("hidden"); });
    $("applyImportBtn").addEventListener("click", handleCsvImport);
    $("restoreDemoBtn").addEventListener("click", () => {
      if (app.originalBundle) loadBundle(app.originalBundle);
      $("importModal").classList.add("hidden");
    });
    $("exportJsonBtn").addEventListener("click", () => {
      const blob = new Blob([JSON.stringify(app.bundle)], { type: "application/json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "demo_bundle.json";
      a.click();
    });

    window.addEventListener("resize", () => {
      if (app.activeTab === "charts") renderChartsPane();
    });
  }

  // ---------- BOOTSTRAP ----------
  function loadBundle(bundle) {
    stopPlay();
    app.bundle = bundle;
    app.filter = "all";
    app.search = "";
    $("searchInput").value = "";

    renderHeaderKpis();
    renderLegendStates();
    renderBenchmarkPane();
    renderTriageList();
    fitOverview();

    // Auto-select the highest-priority matched vessel with model anomaly (or first detection)
    const firstInteresting =
      bundle.rilevamenti.find((r) => (r.anomalie_traccia || 0) > 10) ||
      bundle.rilevamenti.find((r) => r.stato === "senza_ais") ||
      bundle.rilevamenti[0];
    if (firstInteresting) {
      selectDetection(firstInteresting.detect_id, false);
    } else {
      renderBaseLayers();
      renderDetailPane();
    }
  }

  async function init() {
    bindEvents();
    try {
      const resp = await fetch("data/demo_bundle.json");
      if (resp.ok) {
        const data = await resp.json();
        app.originalBundle = data;
        loadBundle(data);
        return;
      }
    } catch (_) {
      // Fall back to window.__DEMO_DATA__ (file:// double-click mode)
    }
    if (window.__DEMO_DATA__) {
      app.originalBundle = window.__DEMO_DATA__;
      loadBundle(window.__DEMO_DATA__);
    } else {
      $("modePill").textContent = "Nessun dataset trovato (lancia prepara_dati_demo.py)";
    }
  }

  init();
})();
