import {
  applySelectedFixes,
  detectDuplicatesAndAnomalies,
  evaluateCounterfactuals,
  explainListing,
  parseShelterCsv,
  predictListing,
  runParityChecks,
} from "./inference.js";

const COLOR_MAP = {
  1: "Black",
  2: "Brown",
  3: "Golden",
  4: "Yellow",
  5: "Cream",
  6: "Gray",
  7: "White",
};

const STATE_MAP = {
  41324: "Melaka",
  41325: "Kedah",
  41326: "Selangor",
  41327: "Penang",
  41330: "Perak",
  41332: "Negeri Sembilan",
  41335: "Pahang",
  41336: "Johor",
  41342: "Sarawak",
  41345: "Sabah",
  41361: "Terengganu",
  41367: "Kelantan",
  41401: "Kuala Lumpur",
  41415: "Labuan",
  41428: "Putrajaya",
};

const METRIC_LABELS = {
  dummy_prior: "Dummy Prior Baseline",
  logreg_unreg: "Logistic Regression (Unreg)",
  logreg_l2: "L2 Logistic Regression",
  pure_gbdt_d2: "Pure Depth-2 GBDT (64 trees)",
  blend_uncalibrated: "Hybrid Blend (Uncalibrated)",
  blend_isotonic: "Hybrid Blend + Isotonic",
  blend_platt_final: "Hybrid Blend + Platt (Exported)",
  sklearn_logreg_ref: "Ref: scikit-learn LogReg",
  lightgbm_ref: "Ref: LightGBM",
};

const state = {
  artifact: null,
  queue: [],
  filter: "all",
  sortDesc: true,
  activePet: null,
  selectedFixes: new Set(),
  bioLang: "en",
  pledgeAmount: 30,
  pledgeTimestamps: [],
  pageLoadMs: Date.now(),
  uploadedPhoto: null,
  currentTab: "tab-triage",
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "text") {
      node.textContent = String(v);
    } else if (k === "class") {
      node.className = v;
    } else if (k.startsWith("on") && typeof v === "function") {
      node.addEventListener(k.slice(2), v);
    } else if (v !== null && v !== undefined && v !== false) {
      node.setAttribute(k, v === true ? "" : String(v));
    }
  }
  for (const child of children) {
    if (child !== null && child !== undefined) {
      node.append(typeof child === "string" ? document.createTextNode(child) : child);
    }
  }
  return node;
}

function pct(p, digits = 1) {
  return `${(p * 100).toFixed(digits)}%`;
}

function riskTier(p) {
  if (p >= 0.45) return { label: "High Risk", cls: "badge-high", icon: "!" };
  if (p >= 0.25) return { label: "Watch", cls: "badge-med", icon: "~" };
  return { label: "Likely Fast", cls: "badge-low", icon: "+" };
}

function formatAge(months) {
  const m = Number(months) || 0;
  if (m < 12) return `${m} mo`;
  const yrs = Math.floor(m / 12);
  const rem = m % 12;
  return rem === 0 ? `${yrs} yr` : `${yrs}y ${rem}m`;
}

function petDisplayName(pet) {
  const raw = String(pet.Name || "").trim();
  return raw || `Unnamed (${pet.PetID || "stray"})`;
}

function announce(msg) {
  const region = $("#live-status");
  if (region) region.textContent = msg;
}

/* ---------- Tabs (WAI-ARIA roving tabindex + hidden="until-found") ---------- */
function selectTab(tabId, { focusTab = false } = {}) {
  const tabs = $$('[role="tab"]');
  for (const tab of tabs) {
    const active = tab.id === tabId;
    tab.setAttribute("aria-selected", active ? "true" : "false");
    tab.setAttribute("tabindex", active ? "0" : "-1");
    if (active && focusTab) tab.focus();
  }
  for (const panel of $$('[role="tabpanel"]')) {
    const active = panel.getAttribute("aria-labelledby") === tabId;
    if (active) {
      panel.removeAttribute("hidden");
    } else {
      panel.setAttribute("hidden", "until-found");
    }
  }
  state.currentTab = tabId;
  if (tabId === "tab-share") {
    renderShareTab();
  } else if (tabId === "tab-coach") {
    renderCoachTab();
  } else if (tabId === "tab-transparency") {
    renderTransparencyTab();
  }
}

function initTabs() {
  const tabs = $$('[role="tab"]');
  for (const tab of tabs) {
    tab.addEventListener("click", () => selectTab(tab.id));
    tab.addEventListener("keydown", (e) => {
      const idx = tabs.indexOf(tab);
      if (e.key === "ArrowRight") {
        e.preventDefault();
        selectTab(tabs[(idx + 1) % tabs.length].id, { focusTab: true });
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        selectTab(tabs[(idx - 1 + tabs.length) % tabs.length].id, { focusTab: true });
      } else if (e.key === "Home") {
        e.preventDefault();
        selectTab(tabs[0].id, { focusTab: true });
      } else if (e.key === "End") {
        e.preventDefault();
        selectTab(tabs[tabs.length - 1].id, { focusTab: true });
      }
    });
  }
  for (const panel of $$('[role="tabpanel"]')) {
    panel.addEventListener("beforematch", () => {
      const tid = panel.getAttribute("aria-labelledby");
      if (tid) selectTab(tid);
    });
  }
}

/* ---------- Theme Toggle ---------- */
function initTheme() {
  const root = document.documentElement;
  const btn = $("#theme-toggle");
  const saved = (() => {
    try {
      return localStorage.getItem("furgood_theme");
    } catch {
      return null;
    }
  })();
  if (saved === "light" || saved === "dark") {
    root.dataset.theme = saved;
  }
  const updateLabel = () => {
    const cur = root.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    btn.textContent = cur === "dark" ? "Light Mode" : "Dark Mode";
  };
  updateLabel();
  btn.addEventListener("click", () => {
    const cur = root.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    const next = cur === "dark" ? "light" : "dark";
    root.dataset.theme = next;
    try {
      localStorage.setItem("furgood_theme", next);
    } catch {
      // Ignore storage errors in restricted contexts.
    }
    updateLabel();
    if (state.currentTab === "tab-share") drawAdoptionCard();
  });
}

/* ---------- Tab 1: Queue & Urgent Triage ---------- */
function setQueue(records, metaText) {
  state.queue = records;
  const meta = $("#queue-meta");
  if (meta && metaText) meta.textContent = metaText;
  renderQueue();
}

function renderQueue() {
  const tbody = $("#queue-tbody");
  if (!tbody || !state.artifact) return;
  tbody.replaceChildren();

  const flags = detectDuplicatesAndAnomalies(state.queue);
  const scored = state.queue.map((pet, idx) => ({
    pet,
    pred: predictListing(state.artifact, pet),
    alerts: flags[idx],
  }));

  const highCount = scored.filter((s) => s.pred.p_calibrated >= 0.45).length;
  const avgRisk = scored.length
    ? scored.reduce((a, s) => a + s.pred.p_calibrated, 0) / scored.length
    : 0;
  const flagCount = scored.filter((s) => s.alerts.length > 0).length;

  $("#kpi-total").textContent = String(scored.length);
  $("#kpi-high").textContent = String(highCount);
  $("#kpi-avg").textContent = pct(avgRisk, 0);
  $("#kpi-flags").textContent = String(flagCount);

  let view = scored.filter((s) => {
    if (state.filter === "high") return s.pred.p_calibrated >= 0.45;
    if (state.filter === "flags") return s.alerts.length > 0;
    if (state.filter === "dog") return Number(s.pet.Type) === 1;
    if (state.filter === "cat") return Number(s.pet.Type) === 2;
    return true;
  });

  view.sort((a, b) =>
    state.sortDesc
      ? b.pred.p_calibrated - a.pred.p_calibrated
      : a.pred.p_calibrated - b.pred.p_calibrated
  );

  if (view.length === 0) {
    tbody.append(
      el("tr", {}, [
        el("td", { colspan: "7", text: "No listings match the current filter." }),
      ])
    );
    return;
  }

  for (const item of view) {
    const p = item.pet;
    const tier = riskTier(item.pred.p_calibrated);
    const species = Number(p.Type) === 2 ? "Cat" : "Dog";
    const colorName = COLOR_MAP[Number(p.Color1)] || "Mixed";
    const medSummary = `V:${Number(p.Vaccinated) === 1 ? "Y" : Number(p.Vaccinated) === 2 ? "N" : "?"} · D:${Number(p.Dewormed) === 1 ? "Y" : Number(p.Dewormed) === 2 ? "N" : "?"} · S:${Number(p.Sterilized) === 1 ? "Y" : Number(p.Sterilized) === 2 ? "N" : "?"}`;

    const alertNodes = item.alerts.length
      ? item.alerts.map((msg) => el("span", { class: "badge badge-flag", text: msg }))
      : [el("span", { class: "small-note", text: "Clear" })];

    const tr = el("tr", {}, [
      el("th", { scope: "row" }, [
        el("div", {}, [
          el("div", { text: petDisplayName(p) }),
          el("div", { class: "small-note", style: "margin:0;font-weight:400;", text: `${p.PetID || ""} · ${species} · ${colorName}` }),
        ]),
      ]),
      el("td", { "data-label": "Long-Stay Risk" }, [
        el("div", { style: "display:flex;flex-direction:column;gap:0.25rem;align-items:flex-start;" }, [
          el("strong", { text: pct(item.pred.p_calibrated, 1) }),
          el("span", { class: `badge ${tier.cls}`, text: `${tier.icon} ${tier.label}` }),
        ]),
      ]),
      el("td", { class: "nowrap", "data-label": "Age", text: formatAge(p.Age) }),
      el("td", { class: "nowrap", "data-label": "Photo / Vid", text: `${Number(p.PhotoAmt) || 0} / ${Number(p.VideoAmt) || 0}` }),
      el("td", { class: "nowrap", "data-label": "Medical", text: medSummary }),
      el("td", { class: "flags-cell", "data-label": "Alerts" }, alertNodes),
      el("td", { "data-label": "Actions" }, [
        el("div", { class: "row-actions" }, [
          el("button", {
            type: "button",
            class: "btn btn-primary btn-sm",
            text: "Coach",
            "aria-label": `Coach listing for ${petDisplayName(p)}`,
            onclick: () => {
              loadPetIntoForm(p);
              selectTab("tab-coach");
            },
          }),
          el("button", {
            type: "button",
            class: "btn btn-sm",
            text: "Card",
            "aria-label": `Create share card for ${petDisplayName(p)}`,
            onclick: () => {
              loadPetIntoForm(p);
              selectTab("tab-share");
            },
          }),
        ]),
      ]),
    ]);
    tbody.append(tr);
  }
}

/* ---------- Tab 2: Profile Coach ---------- */
function readFormPet() {
  const form = $("#pet-form");
  const fd = new FormData(form);
  return {
    PetID: state.activePet?.PetID || "CUSTOM",
    Name: String(fd.get("Name") || ""),
    Type: Number(fd.get("Type") || 1),
    Age: Number(fd.get("Age") || 0),
    Gender: Number(fd.get("Gender") || 1),
    Breed1: Number(fd.get("Breed1") || 307),
    Breed2: 0,
    Color1: Number(fd.get("Color1") || 1),
    MaturitySize: Number(fd.get("MaturitySize") || 2),
    FurLength: Number(fd.get("FurLength") || 1),
    Vaccinated: Number(fd.get("Vaccinated") || 3),
    Dewormed: Number(fd.get("Dewormed") || 3),
    Sterilized: Number(fd.get("Sterilized") || 3),
    Health: Number(fd.get("Health") || 1),
    Quantity: Number(fd.get("Quantity") || 1),
    Fee: Number(fd.get("Fee") || 0),
    State: Number(fd.get("State") || 41326),
    shelter_backlog_count: Number(fd.get("shelter_backlog_count") || 5),
    PhotoAmt: Number(fd.get("PhotoAmt") || 0),
    VideoAmt: Number(fd.get("VideoAmt") || 0),
    Description: String(fd.get("Description") || ""),
  };
}

function loadPetIntoForm(pet) {
  state.activePet = { ...pet };
  state.selectedFixes.clear();
  const assign = (id, val) => {
    const node = $(id);
    if (node && val !== undefined && val !== null && val !== "") node.value = String(val);
  };
  $("#f-name").value = pet.Name ?? "";
  assign("#f-type", pet.Type ?? 1);
  assign("#f-age", pet.Age ?? 12);
  assign("#f-gender", pet.Gender ?? 1);
  assign("#f-breed1", pet.Breed1 ?? 307);
  assign("#f-color1", pet.Color1 ?? 1);
  assign("#f-size", pet.MaturitySize ?? 2);
  assign("#f-fur", pet.FurLength ?? 1);
  assign("#f-vacc", pet.Vaccinated ?? 3);
  assign("#f-deworm", pet.Dewormed ?? 3);
  assign("#f-ster", pet.Sterilized ?? 3);
  assign("#f-health", pet.Health ?? 1);
  assign("#f-qty", pet.Quantity ?? 1);
  assign("#f-fee", pet.Fee ?? 0);
  assign("#f-state", pet.State ?? 41326);
  assign("#f-backlog", pet.shelter_backlog_count ?? 10);
  assign("#f-photos", pet.PhotoAmt ?? 1);
  assign("#f-videos", pet.VideoAmt ?? 0);
  $("#f-desc").value = pet.Description ?? "";
}

function renderGauge(prob) {
  const wrap = $("#risk-gauge");
  wrap.replaceChildren();
  const svgNS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("viewBox", "0 0 120 120");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", `Long-stay risk gauge at ${pct(prob, 1)}`);

  const r = 46;
  const circ = 2 * Math.PI * r;
  const dash = circ * Math.max(0.02, Math.min(1, prob));
  const strokeColor = prob >= 0.45 ? "var(--risk-high)" : prob >= 0.25 ? "var(--risk-med)" : "var(--risk-low)";

  const bg = document.createElementNS(svgNS, "circle");
  bg.setAttribute("cx", "60");
  bg.setAttribute("cy", "60");
  bg.setAttribute("r", String(r));
  bg.setAttribute("fill", "none");
  bg.setAttribute("stroke", "var(--surface-alt)");
  bg.setAttribute("stroke-width", "12");

  const fg = document.createElementNS(svgNS, "circle");
  fg.setAttribute("cx", "60");
  fg.setAttribute("cy", "60");
  fg.setAttribute("r", String(r));
  fg.setAttribute("fill", "none");
  fg.setAttribute("stroke", strokeColor);
  fg.setAttribute("stroke-width", "12");
  fg.setAttribute("stroke-linecap", "round");
  fg.setAttribute("stroke-dasharray", `${dash.toFixed(1)} ${circ.toFixed(1)}`);
  fg.setAttribute("transform", "rotate(-90 60 60)");

  const txt = document.createElementNS(svgNS, "text");
  txt.setAttribute("x", "60");
  txt.setAttribute("y", "65");
  txt.setAttribute("text-anchor", "middle");
  txt.setAttribute("fill", "var(--ink)");
  txt.setAttribute("font-size", "22");
  txt.setAttribute("font-weight", "800");
  txt.textContent = `${Math.round(prob * 100)}%`;

  svg.append(bg, fg, txt);
  wrap.append(svg);
}

function renderBucketChips(descText) {
  const wrap = $("#bucket-chips");
  wrap.replaceChildren();
  const buckets = state.artifact.nlp.specificity_buckets;
  const norm = String(descText || "").trim().toLowerCase().replace(/\s+/g, " ");
  const tokSet = new Set(norm.match(/[a-z]+/g) || []);
  for (const [name, kws] of Object.entries(buckets)) {
    const hit = kws.some((kw) => (kw.includes(" ") ? norm.includes(kw) : tokSet.has(kw)));
    wrap.append(
      el("span", {
        class: hit ? "chip hit" : "chip",
        text: `${hit ? "✓ " : ""}${name}`,
      })
    );
  }
}

function renderCoachTab() {
  if (!state.artifact) return;
  const pet = readFormPet();
  state.activePet = pet;
  renderBucketChips(pet.Description);

  const { prediction, attributions } = explainListing(state.artifact, pet);
  const prob = prediction.p_calibrated;
  const tier = riskTier(prob);

  renderGauge(prob);
  $("#coach-risk-pct").textContent = pct(prob, 1);
  const badgeWrap = $("#coach-risk-badge");
  badgeWrap.replaceChildren(el("span", { class: `badge ${tier.cls}`, text: `${tier.icon} ${tier.label} (100+ days unadopted)` }));
  $("#coach-latency").textContent = `Client-side inference: ${prediction.latency_ms.toFixed(2)} ms`;
  $("#coach-lr").textContent = pct(prediction.p_logreg, 1);
  $("#coach-gb").textContent = pct(prediction.p_gbdt, 1);
  $("#coach-cal").textContent = pct(prediction.p_calibrated, 1);

  const top = attributions.slice(0, 10);
  const maxAbs = Math.max(0.01, ...top.map((t) => Math.abs(t.prob_impact)));
  const attrList = $("#attr-list");
  attrList.replaceChildren();
  for (const item of top) {
    const widthPct = Math.min(49, (Math.abs(item.prob_impact) / maxAbs) * 49);
    const bar = el("div", {
      class: `attr-bar ${item.prob_impact >= 0 ? "pos" : "neg"}`,
      style: `inline-size:${widthPct.toFixed(1)}%;`,
    });
    const sign = item.prob_impact >= 0 ? "+" : "";
    attrList.append(
      el("div", { class: "attr-row" }, [
        el("span", { text: item.label }),
        el("div", { class: "attr-track", "aria-hidden": "true" }, [el("div", { class: "attr-center" }), bar]),
        el("span", {
          class: "attr-val",
          style: `color:${item.prob_impact >= 0 ? "var(--risk-high)" : "var(--risk-low)"};`,
          text: `${sign}${(item.prob_impact * 100).toFixed(1)}pp`,
        }),
      ])
    );
  }

  const cf = evaluateCounterfactuals(state.artifact, pet);
  const validIds = new Set(cf.recommendations.map((r) => r.id));
  for (const sid of Array.from(state.selectedFixes)) {
    if (!validIds.has(sid)) state.selectedFixes.delete(sid);
  }
  const cfList = $("#cf-list");
  cfList.replaceChildren();

  if (cf.recommendations.length === 0) {
    cfList.append(el("p", { class: "small-note", text: "All core free profile optimizations are already complete for this listing." }));
  } else {
    for (const rec of cf.recommendations) {
      const id = `cf-chk-${rec.id}`;
      const chk = el("input", {
        type: "checkbox",
        id,
        checked: state.selectedFixes.has(rec.id),
        onchange: () => {
          if (chk.checked) state.selectedFixes.add(rec.id);
          else state.selectedFixes.delete(rec.id);
          updateCfPreview(pet, prob);
        },
      });
      cfList.append(
        el("div", { class: "cf-item" }, [
          chk,
          el("div", {}, [
            el("label", { for: id, class: "cf-item-title", style: "cursor:pointer;", text: rec.title }),
            el("div", { class: "cf-item-desc", text: `${rec.description} (Est. cost: MYR ${rec.cost_myr})` }),
          ]),
          el("div", { class: "cf-delta" }, [
            el("strong", { text: `-${(rec.risk_drop * 100).toFixed(1)} pp` }),
            el("span", { text: `~${Math.round(rec.est_days_saved)}d faster` }),
          ]),
        ])
      );
    }
  }
  updateCfPreview(pet, prob);
}

function updateCfPreview(pet, baseProb) {
  const res = applySelectedFixes(state.artifact, pet, Array.from(state.selectedFixes));
  const after = res.prediction.p_calibrated;
  const drop = (baseProb - after) * 100;
  $("#cf-preview-text").textContent =
    state.selectedFixes.size > 0
      ? `${pct(baseProb, 1)} -> ${pct(after, 1)} (-${drop.toFixed(1)} pp)`
      : `${pct(baseProb, 1)} (check fixes above to preview)`;
}

/* ---------- Tab 3: Share & Micro-Fundraising Studio ---------- */
function buildBioText(pet, cf, lang) {
  const name = String(pet.Name || "").trim() || (Number(pet.Type) === 2 ? "Manja" : "Sahabat");
  const speciesEn = Number(pet.Type) === 2 ? "cat" : "dog";
  const speciesBm = Number(pet.Type) === 2 ? "kucing" : "anjing";
  const ageStr = formatAge(pet.Age);
  const loc = STATE_MAP[Number(pet.State)] || "Malaysia";
  const vaccEn = Number(pet.Vaccinated) === 1 ? "Vaccinated" : "Needs vaccination";
  const sterEn = Number(pet.Sterilized) === 1 ? "Spayed/Neutered" : "Needs spay/neuter";
  const vaccBm = Number(pet.Vaccinated) === 1 ? "Sudah divaksin" : "Perlukan vaksin";
  const sterBm = Number(pet.Sterilized) === 1 ? "Sudah dimandulkan" : "Perlukan pemandulan";
  const feeStr = Number(pet.Fee) > 0 ? `MYR ${Number(pet.Fee)}` : "Free / Percuma";

  if (lang === "bm") {
    return [
      `Cari rumah untuk ${name} (${speciesBm}, ${ageStr}, ${loc})!`,
      "",
      `Status kesihatan: ${vaccBm} | ${sterBm} | Yuran angkat: ${feeStr}.`,
      pet.Description ? `Tentang ${name}: ${String(pet.Description).trim()}` : `${name} sedang menunggu keluarga penyayang di jagaan sementara.`,
      "",
      `Sasaran dana vet & makanan mikro: MYR ${cf.fundraising_goal_myr} (~USD ${cf.fundraising_goal_usd.toFixed(0)}).`,
      "Kongsi kad ini di WhatsApp/Instagram atau bantu taja penjagaan klinik melalui PetFinder.my!",
    ].join("\n");
  }

  return [
    `Meet ${name} (${speciesEn}, ${ageStr}, ${loc})!`,
    "",
    `Care status: ${vaccEn} | ${sterEn} | Adoption fee: ${feeStr}.`,
    pet.Description ? `About ${name}: ${String(pet.Description).trim()}` : `${name} is waiting safely in foster care for a patient forever home.`,
    "",
    `Urgent micro-care goal: MYR ${cf.fundraising_goal_myr} (~USD ${cf.fundraising_goal_usd.toFixed(0)}) to cover vet & 30-day food.`,
    "Share this card on WhatsApp, Instagram, or Facebook to help ${name} get seen sooner on PetFinder.my!".replace("${name}", name),
  ].join("\n");
}

function wrapCanvasText(ctx, text, x, y, maxWidth, lineHeight, maxLines = 4) {
  const words = String(text || "").split(/\s+/);
  let line = "";
  let lineCount = 0;
  for (let i = 0; i < words.length; i += 1) {
    const test = line ? `${line} ${words[i]}` : words[i];
    if (ctx.measureText(test).width > maxWidth && line) {
      ctx.fillText(line, x, y);
      y += lineHeight;
      line = words[i];
      lineCount += 1;
      if (lineCount >= maxLines - 1) {
        const rest = [line, ...words.slice(i + 1)].join(" ");
        let clipped = rest;
        while (ctx.measureText(`${clipped}...`).width > maxWidth && clipped.length > 4) {
          clipped = clipped.slice(0, -1);
        }
        ctx.fillText(clipped === rest ? clipped : `${clipped}...`, x, y);
        return y + lineHeight;
      }
    } else {
      line = test;
    }
  }
  if (line) ctx.fillText(line, x, y);
  return y + lineHeight;
}

function drawAdoptionCard() {
  const canvas = $("#share-canvas");
  if (!canvas || !state.artifact) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  const pet = state.activePet || readFormPet();
  const pred = predictListing(state.artifact, pet);
  const cf = evaluateCounterfactuals(state.artifact, pet);
  const isBm = state.bioLang === "bm";
  const name = String(pet.Name || "").trim() || (Number(pet.Type) === 2 ? "Manja" : "Sahabat");
  const species = Number(pet.Type) === 2 ? (isBm ? "Kucing" : "Cat") : isBm ? "Anjing" : "Dog";
  const loc = STATE_MAP[Number(pet.State)] || "Malaysia";

  // Warm cream editorial poster background
  ctx.fillStyle = "#f7f3eb";
  ctx.fillRect(0, 0, W, H);

  // Top forest teal banner
  ctx.fillStyle = "#0e4d45";
  ctx.fillRect(0, 0, W, 86);
  ctx.fillStyle = "#ffffff";
  ctx.font = "700 18px ui-sans-serif, system-ui, sans-serif";
  ctx.fillText(isBm ? "PELUANG RUMAH BAHARU · PETFINDER.MY" : "ADOPT OR SPONSOR · PETFINDER.MY", 28, 36);
  ctx.fillStyle = "#f5d0a9";
  ctx.font = "600 14px ui-sans-serif, system-ui, sans-serif";
  const urgencyTxt = pred.p_calibrated >= 0.45
    ? (isBm ? "KEUTAMAAN TINGGI: PERLU PERHATIAN SEGERA" : "URGENT SPOTLIGHT: HIGH LONG-STAY RISK")
    : (isBm ? "SEDANG MENUNGGU KELUARGA PENYAYANG" : "READY FOR A LOVING FOREVER HOME");
  ctx.fillText(urgencyTxt, 28, 62);

  // Photo frame (local upload or clean stylized paw-heart vector illustration)
  const fx = 28;
  const fy = 108;
  const fw = W - 56;
  const fh = 260;
  ctx.save();
  ctx.beginPath();
  ctx.roundRect(fx, fy, fw, fh, 16);
  ctx.clip();
  if (state.uploadedPhoto) {
    const img = state.uploadedPhoto;
    const scale = Math.max(fw / img.width, fh / img.height);
    const dw = img.width * scale;
    const dh = img.height * scale;
    ctx.drawImage(img, fx + (fw - dw) / 2, fy + (fh - dh) / 2, dw, dh);
  } else {
    ctx.fillStyle = Number(pet.Color1) === 1 ? "#22302d" : "#dce9e4";
    ctx.fillRect(fx, fy, fw, fh);
    const pawColor = Number(pet.Color1) === 1 ? "#f2a65a" : "#0e4d45";
    const cx = fx + fw / 2;
    const cy = fy + fh / 2 + 12;
    ctx.fillStyle = pawColor;
    ctx.beginPath(); ctx.ellipse(cx - 42, cy - 36, 16, 20, -0.25, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.ellipse(cx - 12, cy - 56, 16, 22, -0.05, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.ellipse(cx + 22, cy - 52, 16, 21, 0.15, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.ellipse(cx + 46, cy - 22, 14, 18, 0.35, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.ellipse(cx + 2, cy + 8, 38, 34, 0, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = Number(pet.Color1) === 1 ? "#f7f3eb" : "#495955";
    ctx.font = "600 13px ui-sans-serif, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(isBm ? "Tambah foto haiwan tempatan anda" : "Add a local daylight photo on the left panel", cx, fy + fh - 16);
    ctx.textAlign = "start";
  }
  ctx.restore();

  // Pet Name & Details
  ctx.fillStyle = "#172421";
  ctx.font = "700 36px Georgia, serif";
  ctx.fillText(name, 28, 416);
  ctx.fillStyle = "#495955";
  ctx.font = "600 16px ui-sans-serif, system-ui, sans-serif";
  ctx.fillText(`${species} · ${formatAge(pet.Age)} · ${COLOR_MAP[Number(pet.Color1)] || "Mixed"} · ${loc}`, 28, 442);

  // Medical pills
  const pills = [
    [Number(pet.Vaccinated) === 1 ? (isBm ? "Vaksin: Ya" : "Vaccinated") : (isBm ? "Vaksin: Belum" : "Needs Vaccine"), Number(pet.Vaccinated) === 1],
    [Number(pet.Dewormed) === 1 ? (isBm ? "Cacing: Ya" : "Dewormed") : (isBm ? "Cacing: Belum" : "Needs Deworm"), Number(pet.Dewormed) === 1],
    [Number(pet.Sterilized) === 1 ? (isBm ? "Mandul: Ya" : "Sterilized") : (isBm ? "Mandul: Belum" : "Needs Spay/Neuter"), Number(pet.Sterilized) === 1],
  ];
  let px = 28;
  for (const [label, ok] of pills) {
    ctx.font = "700 13px ui-sans-serif, system-ui, sans-serif";
    const tw = ctx.measureText(label).width + 22;
    ctx.fillStyle = ok ? "#d8efe1" : "#fceede";
    ctx.beginPath();
    ctx.roundRect(px, 458, tw, 28, 14);
    ctx.fill();
    ctx.fillStyle = ok ? "#155c37" : "#a1490a";
    ctx.fillText(label, px + 11, 476);
    px += tw + 8;
  }

  // Short bio excerpt
  ctx.fillStyle = "#22302d";
  ctx.font = "400 15px ui-sans-serif, system-ui, sans-serif";
  const excerpt = String(pet.Description || "").trim() || (isBm ? "Haiwan penyayang sedang mencari rumah baharu." : "Gentle rescue looking for a patient forever home.");
  wrapCanvasText(ctx, excerpt, 28, 514, W - 56, 21, 3);

  // Micro-fundraising goal card
  ctx.fillStyle = "#fffdf9";
  ctx.strokeStyle = "#cfc7b8";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.roundRect(28, 578, W - 56, 70, 12);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = "#0e4d45";
  ctx.font = "700 15px ui-sans-serif, system-ui, sans-serif";
  ctx.fillText(
    isBm
      ? `Sasaran Dana Penjagaan: MYR ${cf.fundraising_goal_myr}`
      : `Micro-Care Sponsorship Goal: MYR ${cf.fundraising_goal_myr} (~$${cf.fundraising_goal_usd.toFixed(0)})`,
    44,
    604
  );
  ctx.fillStyle = "#e4efe9";
  ctx.beginPath(); ctx.roundRect(44, 616, W - 88, 12, 6); ctx.fill();
  ctx.fillStyle = "#b45309";
  ctx.beginPath(); ctx.roundRect(44, 616, Math.round((W - 88) * 0.35), 12, 6); ctx.fill();
  ctx.fillStyle = "#495955";
  ctx.font = "500 11px ui-sans-serif, system-ui, sans-serif";
  ctx.fillText("FurGood Copilot · Zero-cost card generator · Simulated pledge preview", 44, 642);
}

function renderShareTab() {
  if (!state.artifact) return;
  const pet = state.activePet || readFormPet();
  const cf = evaluateCounterfactuals(state.artifact, pet);
  $("#generated-bio").value = buildBioText(pet, cf, state.bioLang);

  const list = $("#funding-list");
  list.replaceChildren();
  for (const item of cf.fundraising_items) {
    list.append(el("li", {}, [el("span", { text: item.item }), el("span", { text: `MYR ${item.amount_myr}` })]));
  }
  list.append(
    el("li", { class: "total" }, [
      el("span", { text: "Total Suggested Micro-Goal" }),
      el("span", { text: `MYR ${cf.fundraising_goal_myr} (~USD ${cf.fundraising_goal_usd.toFixed(2)})` }),
    ])
  );
  drawAdoptionCard();
}

/* ---------- Tab 4: Transparency & Calibration ---------- */
function renderCalibrationSvg(bins) {
  const wrap = $("#calibration-chart");
  wrap.replaceChildren();
  const svgNS = "http://www.w3.org/2000/svg";
  const W = 420;
  const H = 290;
  const padL = 48;
  const padR = 20;
  const padT = 18;
  const padB = 42;
  const pw = W - padL - padR;
  const ph = H - padT - padB;

  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "Calibration reliability diagram comparing predicted vs observed probability");

  const xPos = (v) => padL + v * pw;
  const yPos = (v) => padT + (1 - v) * ph;

  // Grid lines
  for (let i = 0; i <= 4; i += 1) {
    const val = i * 0.25;
    const gx = document.createElementNS(svgNS, "line");
    gx.setAttribute("x1", padL); gx.setAttribute("x2", W - padR);
    gx.setAttribute("y1", yPos(val)); gx.setAttribute("y2", yPos(val));
    gx.setAttribute("stroke", "var(--border-soft)");
    svg.append(gx);

    const lbl = document.createElementNS(svgNS, "text");
    lbl.setAttribute("x", padL - 8); lbl.setAttribute("y", yPos(val) + 4);
    lbl.setAttribute("text-anchor", "end"); lbl.setAttribute("fill", "var(--muted)");
    lbl.setAttribute("font-size", "11"); lbl.textContent = `${Math.round(val * 100)}%`;
    svg.append(lbl);

    const xlbl = document.createElementNS(svgNS, "text");
    xlbl.setAttribute("x", xPos(val)); xlbl.setAttribute("y", H - padB + 18);
    xlbl.setAttribute("text-anchor", "middle"); xlbl.setAttribute("fill", "var(--muted)");
    xlbl.setAttribute("font-size", "11"); xlbl.textContent = `${Math.round(val * 100)}%`;
    svg.append(xlbl);
  }

  // Ideal diagonal
  const diag = document.createElementNS(svgNS, "line");
  diag.setAttribute("x1", xPos(0)); diag.setAttribute("y1", yPos(0));
  diag.setAttribute("x2", xPos(1)); diag.setAttribute("y2", yPos(1));
  diag.setAttribute("stroke", "var(--muted)");
  diag.setAttribute("stroke-dasharray", "5 5");
  svg.append(diag);

  // Reliability polyline
  if (bins.length > 0) {
    const path = document.createElementNS(svgNS, "polyline");
    const pts = bins.map((b) => `${xPos(b.mean_pred).toFixed(1)},${yPos(b.obs_rate).toFixed(1)}`).join(" ");
    path.setAttribute("points", pts);
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", "var(--brand)");
    path.setAttribute("stroke-width", "3");
    svg.append(path);

    for (const b of bins) {
      const c = document.createElementNS(svgNS, "circle");
      c.setAttribute("cx", xPos(b.mean_pred));
      c.setAttribute("cy", yPos(b.obs_rate));
      c.setAttribute("r", "5");
      c.setAttribute("fill", "var(--accent)");
      c.setAttribute("stroke", "var(--surface)");
      c.setAttribute("stroke-width", "1.5");
      svg.append(c);
    }
  }

  const xAxisLabel = document.createElementNS(svgNS, "text");
  xAxisLabel.setAttribute("x", padL + pw / 2); xAxisLabel.setAttribute("y", H - 6);
  xAxisLabel.setAttribute("text-anchor", "middle"); xAxisLabel.setAttribute("fill", "var(--ink)");
  xAxisLabel.setAttribute("font-size", "12"); xAxisLabel.textContent = "Mean predicted long-stay risk";
  svg.append(xAxisLabel);

  wrap.append(svg);
}

function updateParityDisplay() {
  const parity = runParityChecks(state.artifact);
  const statusEl = $("#parity-status");
  statusEl.textContent = parity.passed ? `${parity.count}/${parity.count} PASS` : `FAIL`;
  statusEl.style.color = parity.passed ? "var(--risk-low)" : "var(--risk-high)";
  $("#parity-diff").textContent = parity.max_abs_diff.toExponential(2);
  $("#parity-latency").textContent = `Avg latency: ${parity.avg_latency_ms.toFixed(3)} ms / pet`;
}

function renderTransparencyTab() {
  if (!state.artifact) return;
  updateParityDisplay();
  $("#cv-desc").textContent = `${state.artifact.source_label} · ${state.artifact.n_splits}-fold stratified CV · GBDT blend weight alpha = ${state.artifact.alpha_gbdt}`;

  const cvTbody = $("#cv-tbody");
  cvTbody.replaceChildren();
  for (const [key, m] of Object.entries(state.artifact.metrics)) {
    const label = METRIC_LABELS[key] || key;
    const isFinal = key === "blend_platt_final";
    cvTbody.append(
      el("tr", {}, [
        el("th", { scope: "row", text: isFinal ? `${label} *` : label }),
        el("td", { class: "num-col", text: m.log_loss.toFixed(4) }),
        el("td", { class: "num-col", text: m.roc_auc.toFixed(4) }),
        el("td", { class: "num-col", text: m.brier.toFixed(4) }),
        el("td", { class: "num-col", text: m.ece.toFixed(4) }),
      ])
    );
  }

  renderCalibrationSvg(state.artifact.reliability_bins || []);

  const fairTbody = $("#fairness-tbody");
  fairTbody.replaceChildren();
  for (const row of state.artifact.fairness_audit || []) {
    const gapStr = `${row.cal_gap >= 0 ? "+" : ""}${row.cal_gap.toFixed(4)}`;
    fairTbody.append(
      el("tr", {}, [
        el("td", { text: row.dimension }),
        el("th", { scope: "row", text: row.slice }),
        el("td", { class: "num-col", text: String(row.count) }),
        el("td", { class: "num-col", text: pct(row.base_rate, 1) }),
        el("td", { class: "num-col", text: pct(row.mean_pred, 1) }),
        el("td", { class: "num-col", text: gapStr }),
        el("td", { class: "num-col", text: row.roc_auc.toFixed(3) }),
        el("td", { class: "num-col", text: pct(row.recall_at_45, 1) }),
      ])
    );
  }
}

/* ---------- Wire Events ---------- */
function bindEvents() {
  $("#btn-load-sample").addEventListener("click", () => {
    setQueue(state.artifact.sample_batch, "Loaded 12-pet sample Malaysian shelter batch (includes 1 intentional duplicate listing to demo integrity screening).");
    announce("Loaded 12 sample shelter pets.");
  });

  $("#csv-upload").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    const records = parseShelterCsv(text);
    if (records.length === 0) {
      announce("CSV file had no readable pet rows.");
      return;
    }
    setQueue(records, `Loaded ${records.length} pets locally from ${file.name}. File never left your browser.`);
    announce(`Loaded ${records.length} pets from CSV.`);
  });

  for (const pill of $$("[data-filter]")) {
    pill.addEventListener("click", () => {
      state.filter = pill.dataset.filter;
      for (const p of $$("[data-filter]")) {
        p.setAttribute("aria-pressed", p === pill ? "true" : "false");
      }
      renderQueue();
    });
  }

  $("#sort-risk").addEventListener("click", () => {
    state.sortDesc = !state.sortDesc;
    $("#sort-risk").innerHTML = state.sortDesc ? "Long-Stay Risk &#9662;" : "Long-Stay Risk &#9652;";
    renderQueue();
  });

  $("#pet-form").addEventListener("input", () => {
    if (state.currentTab === "tab-coach") renderCoachTab();
  });
  $("#pet-form").addEventListener("change", () => {
    if (state.currentTab === "tab-coach") renderCoachTab();
  });

  $("#btn-apply-fixes").addEventListener("click", () => {
    const pet = readFormPet();
    const res = applySelectedFixes(state.artifact, pet, Array.from(state.selectedFixes));
    loadPetIntoForm(res.listing);
    renderCoachTab();
    announce("Applied checked free profile fixes.");
  });

  $("#btn-open-share").addEventListener("click", () => {
    state.activePet = readFormPet();
    selectTab("tab-share");
  });

  $("#lang-en").addEventListener("click", () => {
    state.bioLang = "en";
    $("#lang-en").setAttribute("aria-pressed", "true");
    $("#lang-bm").setAttribute("aria-pressed", "false");
    renderShareTab();
  });

  $("#lang-bm").addEventListener("click", () => {
    state.bioLang = "bm";
    $("#lang-en").setAttribute("aria-pressed", "false");
    $("#lang-bm").setAttribute("aria-pressed", "true");
    renderShareTab();
  });

  $("#btn-copy-bio").addEventListener("click", async () => {
    const text = $("#generated-bio").value;
    try {
      await navigator.clipboard.writeText(text);
      $("#btn-copy-bio").textContent = "Copied!";
      setTimeout(() => { $("#btn-copy-bio").textContent = "Copy Bio Text"; }, 1600);
    } catch {
      $("#generated-bio").select();
      announce("Selected bio text for copying.");
    }
  });

  $("#photo-upload").addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = () => {
        state.uploadedPhoto = img;
        drawAdoptionCard();
      };
      img.src = String(reader.result);
    };
    reader.readAsDataURL(file);
  });

  $("#btn-clear-photo").addEventListener("click", () => {
    state.uploadedPhoto = null;
    $("#photo-upload").value = "";
    drawAdoptionCard();
  });

  $("#btn-download-card").addEventListener("click", () => {
    const src = $("#share-canvas");
    const out = document.createElement("canvas");
    out.width = 1080;
    out.height = 1350;
    const octx = out.getContext("2d");
    octx.drawImage(src, 0, 0, out.width, out.height);
    const link = document.createElement("a");
    const petName = String(state.activePet?.Name || "pet").toLowerCase().replace(/[^a-z0-9]+/g, "-") || "pet";
    link.download = `furgood-${petName}-card.png`;
    link.href = out.toDataURL("image/png");
    link.click();
  });

  for (const btn of $$("[data-amt]")) {
    btn.addEventListener("click", () => {
      state.pledgeAmount = Number(btn.dataset.amt);
      for (const b of $$("[data-amt]")) {
        b.setAttribute("aria-pressed", b === btn ? "true" : "false");
      }
      $("#btn-pledge").textContent = `Simulate Pledge MYR ${state.pledgeAmount}`;
    });
  }

  $("#pledge-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const fb = $("#pledge-feedback");
    const honeypot = $("#hp-website").value.trim();
    const now = Date.now();
    state.pledgeTimestamps = state.pledgeTimestamps.filter((ts) => now - ts < 60000);

    if (honeypot !== "") {
      fb.className = "pledge-result error";
      fb.textContent = "Blocked by anti-bot honeypot field (automated submission detected).";
      return;
    }
    if (now - state.pageLoadMs < 800) {
      fb.className = "pledge-result error";
      fb.textContent = "Blocked: interaction happened too fast for human review.";
      return;
    }
    if (!$("#pledge-confirm").checked) {
      fb.className = "pledge-result error";
      fb.textContent = "Please tick the human confirmation checkbox before simulating a pledge.";
      $("#pledge-confirm").focus();
      return;
    }
    if (state.pledgeTimestamps.length >= 3) {
      fb.className = "pledge-result error";
      fb.textContent = "Rate limit reached (max 3 simulated pledges/min). Production enforces this server-side.";
      return;
    }
    state.pledgeTimestamps.push(now);
    const ref = `SIM-${Math.random().toString(36).slice(2, 8).toUpperCase()}`;
    fb.className = "pledge-result";
    fb.textContent = `Simulated pledge recorded: MYR ${state.pledgeAmount} (ref ${ref}). No payment was processed. Next step in production: server-signed DuitNow/Stripe webhook + verified clinic receipt.`;
  });

  $("#btn-rerun-parity").addEventListener("click", () => {
    updateParityDisplay();
    announce("Re-ran Python versus JavaScript parity checks.");
  });
}

async function boot() {
  initTabs();
  initTheme();
  try {
    const resp = await fetch("./model/adoptability_model.json", { cache: "no-cache" });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    state.artifact = await resp.json();
    const kb = (JSON.stringify(state.artifact).length / 1024).toFixed(1);
    $("#model-status-pill").textContent = `${kb} KB JSON · $0.00/mo`;
    $("#source-banner-note").textContent = state.artifact.source_label;

    loadPetIntoForm(state.artifact.sample_batch[1]); // Kopi (senior black dog)
    setQueue(
      state.artifact.sample_batch,
      "Sample 12-pet Malaysian shelter batch (includes PF-112-DUP duplicate pair to test anti-abuse detection)."
    );
    bindEvents();
    renderTransparencyTab();

    if ("serviceWorker" in navigator && location.protocol === "https:") {
      navigator.serviceWorker.register("./sw.js").catch(() => {});
    }
  } catch (err) {
    $("#model-status-pill").textContent = "Model load error";
    $("#queue-tbody").append(
      el("tr", {}, [el("td", { colspan: "7", text: `Could not load model JSON: ${err.message}` })])
    );
  }
}

boot();
