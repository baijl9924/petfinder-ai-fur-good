/**
 * FurGood Copilot: pure ES module inference, attribution, counterfactual,
 * CSV parsing, and anti-abuse screening engine.
 * Runs identically in modern browsers and Node.js with zero dependencies.
 */

const HEALTH_RISK_MAP = { 1: 0.0, 0: 0.5, 2: 1.0, 3: 2.0 };

function safeFloat(val, fallback = 0.0) {
  if (val === null || val === undefined || val === "") return fallback;
  const num = Number(val);
  return Number.isFinite(num) ? num : fallback;
}

function safeInt(val, fallback = 0) {
  return Math.round(safeFloat(val, fallback));
}

function clip(val, lo, hi) {
  return val < lo ? lo : val > hi ? hi : val;
}

function sigmoid(z) {
  const c = z > 30.0 ? 30.0 : z < -30.0 ? -30.0 : z;
  return 1.0 / (1.0 + Math.exp(-c));
}

function logit(p) {
  const c = p < 1e-6 ? 1e-6 : p > 1.0 - 1e-6 ? 1.0 - 1e-6 : p;
  return Math.log(c / (1.0 - c));
}

function evalTree(node, x) {
  let cur = node;
  while (Array.isArray(cur)) {
    cur = x[cur[0]] <= cur[1] ? cur[2] : cur[3];
  }
  return Number(cur);
}

function normalizeText(text) {
  if (text === null || text === undefined) return "";
  return String(text).trim().toLowerCase().replace(/\s+/g, " ");
}

export function hasFriendlyName(name, unnamedTokens) {
  const norm = normalizeText(name);
  if (unnamedTokens.has(norm)) return false;
  return norm.length >= 2 && /[a-z]/i.test(norm);
}

export function extractFeatures(artifact, listing) {
  const nlp = artifact.nlp;
  const buckets = nlp.specificity_buckets;
  const posWords = new Set(nlp.positive_words);
  const negWords = new Set(nlp.negative_words);
  const mixedIds = new Set(nlp.mixed_breed_ids);
  const unnamed = new Set(nlp.unnamed_tokens);

  const petType = safeInt(listing.Type ?? 1, 1);
  const age = clip(safeFloat(listing.Age ?? 6, 6.0), 0.0, 240.0);
  const breed1 = safeInt(listing.Breed1 ?? 307, 307);
  const breed2 = safeInt(listing.Breed2 ?? 0, 0);
  const color1 = safeInt(listing.Color1 ?? 2, 2);
  const gender = safeInt(listing.Gender ?? 1, 1);
  const maturity = safeInt(listing.MaturitySize ?? 2, 2);
  const fur = safeInt(listing.FurLength ?? 1, 1);
  const vaccinated = safeInt(listing.Vaccinated ?? 3, 3);
  const dewormed = safeInt(listing.Dewormed ?? 3, 3);
  const sterilized = safeInt(listing.Sterilized ?? 3, 3);
  const health = safeInt(listing.Health ?? 1, 1);
  const quantity = clip(safeFloat(listing.Quantity ?? 1, 1.0), 1.0, 30.0);
  const fee = clip(safeFloat(listing.Fee ?? 0, 0.0), 0.0, 2000.0);
  const photoAmt = clip(safeFloat(listing.PhotoAmt ?? 1, 1.0), 0.0, 30.0);
  const videoAmt = clip(safeFloat(listing.VideoAmt ?? 0, 0.0), 0.0, 10.0);
  const backlog = clip(safeFloat(listing.shelter_backlog_count ?? 5, 5.0), 0.0, 200.0);

  const healthRisk = Object.hasOwn(HEALTH_RISK_MAP, health) ? HEALTH_RISK_MAP[health] : 0.5;
  const hasName = hasFriendlyName(listing.Name ?? "", unnamed) ? 1.0 : 0.0;

  const descNorm = normalizeText(listing.Description ?? "");
  const tokens = descNorm.match(/[a-z]+/g) || [];
  const tokSet = new Set(tokens);

  const bucketKeys = Object.keys(buckets);
  let hits = 0;
  for (const key of bucketKeys) {
    const kws = buckets[key];
    let matched = false;
    for (let i = 0; i < kws.length; i += 1) {
      const kw = kws[i];
      if (kw.includes(" ")) {
        if (descNorm.includes(kw)) {
          matched = true;
          break;
        }
      } else if (tokSet.has(kw)) {
        matched = true;
        break;
      }
    }
    if (matched) hits += 1;
  }
  const specificity = bucketKeys.length > 0 ? hits / bucketKeys.length : 0.0;

  let posHits = 0;
  let negHits = 0;
  for (let i = 0; i < tokens.length; i += 1) {
    const t = tokens[i];
    if (posWords.has(t)) posHits += 1;
    if (negWords.has(t)) negHits += 1;
  }
  const sentiment = (posHits - negHits) / (posHits + negHits + 2.0);

  return [
    petType === 2 ? 1.0 : 0.0,
    Math.log1p(age),
    age >= 60.0 ? 1.0 : 0.0,
    mixedIds.has(breed1) || breed2 > 0 ? 1.0 : 0.0,
    color1 === 1 ? 1.0 : 0.0,
    gender === 2 ? 1.0 : 0.0,
    maturity >= 3 ? 1.0 : 0.0,
    fur === 3 ? 1.0 : 0.0,
    vaccinated === 1 ? 1.0 : 0.0,
    vaccinated === 3 ? 1.0 : 0.0,
    dewormed === 1 ? 1.0 : 0.0,
    sterilized === 1 ? 1.0 : 0.0,
    healthRisk,
    quantity > 1.0 ? 1.0 : 0.0,
    Math.log1p(fee),
    fee >= 200.0 ? 1.0 : 0.0,
    Math.log1p(photoAmt),
    photoAmt >= 3.0 ? 1.0 : 0.0,
    videoAmt >= 1.0 ? 1.0 : 0.0,
    hasName,
    Math.log1p(Math.min(tokens.length, 400)),
    specificity,
    sentiment,
    Math.log1p(backlog),
  ];
}

export function predictFromVector(artifact, x) {
  const lr = artifact.logreg;
  let zSum = Number(lr.bias);
  for (let i = 0; i < x.length; i += 1) {
    zSum += ((x[i] - Number(lr.means[i])) / Number(lr.stds[i])) * Number(lr.weights[i]);
  }
  const pLogreg = sigmoid(zSum);

  const gb = artifact.gbdt;
  let rawGb = Number(gb.base_score);
  const lrate = Number(gb.learning_rate);
  for (let i = 0; i < gb.trees.length; i += 1) {
    rawGb += lrate * evalTree(gb.trees[i], x);
  }
  const pGbdt = sigmoid(rawGb);

  const alpha = Number(artifact.alpha_gbdt);
  const pBlend = alpha * pGbdt + (1.0 - alpha) * pLogreg;
  const platt = artifact.platt;
  const pCalibrated = sigmoid(Number(platt.a) * logit(pBlend) + Number(platt.b));

  return {
    p_logreg: pLogreg,
    p_gbdt: pGbdt,
    p_blend: pBlend,
    p_calibrated: pCalibrated,
  };
}

export function predictListing(artifact, listing) {
  const t0 = typeof performance !== "undefined" ? performance.now() : 0;
  const features = extractFeatures(artifact, listing);
  const scores = predictFromVector(artifact, features);
  const t1 = typeof performance !== "undefined" ? performance.now() : 0;
  return {
    ...scores,
    features,
    latency_ms: Math.max(0, t1 - t0),
  };
}

export function explainListing(artifact, listing) {
  const pred = predictListing(artifact, listing);
  const x = pred.features;
  const lr = artifact.logreg;
  const items = [];
  for (let i = 0; i < artifact.feature_names.length; i += 1) {
    const cf = x.slice();
    cf[i] = Number(lr.means[i]);
    const cfProb = predictFromVector(artifact, cf).p_calibrated;
    const zVal = (x[i] - Number(lr.means[i])) / Number(lr.stds[i]);
    items.push({
      feature: artifact.feature_names[i],
      label: artifact.feature_labels[i] || artifact.feature_names[i],
      value: x[i],
      lr_log_odds: zVal * Number(lr.weights[i]),
      prob_impact: pred.p_calibrated - cfProb,
    });
  }
  items.sort((a, b) => Math.abs(b.prob_impact) - Math.abs(a.prob_impact));
  return { prediction: pred, attributions: items };
}

export function applyCounterfactualEdit(listing, edit, unnamedTokens) {
  const updated = { ...listing };
  const patch = edit.patch || {};
  let changed = false;

  if (patch.PhotoAmt_min !== undefined) {
    const cur = safeFloat(updated.PhotoAmt, 0);
    if (cur < Number(patch.PhotoAmt_min)) {
      updated.PhotoAmt = Number(patch.PhotoAmt_min);
      changed = true;
    }
  }
  if (patch.VideoAmt_min !== undefined) {
    const cur = safeFloat(updated.VideoAmt, 0);
    if (cur < Number(patch.VideoAmt_min)) {
      updated.VideoAmt = Number(patch.VideoAmt_min);
      changed = true;
    }
  }
  if (patch.Name_default !== undefined && !hasFriendlyName(updated.Name ?? "", unnamedTokens)) {
    updated.Name = patch.Name_default;
    changed = true;
  }
  if (patch.Description_append !== undefined) {
    const curDesc = String(updated.Description ?? "").trim();
    const words = curDesc ? curDesc.split(/\s+/).length : 0;
    if (words < 38) {
      updated.Description = `${curDesc} ${patch.Description_append}`.trim();
      changed = true;
    }
  }
  for (const field of ["Vaccinated", "Dewormed", "Sterilized"]) {
    if (patch[field] !== undefined && safeInt(updated[field] ?? 3, 3) !== Number(patch[field])) {
      updated[field] = Number(patch[field]);
      changed = true;
    }
  }
  if (patch.Fee_max !== undefined) {
    const curFee = safeFloat(updated.Fee, 0);
    const cap = Number(patch.Fee_max);
    if (curFee >= 200 && curFee > cap) {
      updated.Fee = cap;
      changed = true;
    }
  }

  return { updated, changed };
}

export function evaluateCounterfactuals(artifact, listing) {
  const unnamed = new Set(artifact.nlp.unnamed_tokens);
  const baseProb = predictListing(artifact, listing).p_calibrated;
  const recommendations = [];
  let combined = { ...listing };
  let appliedAny = false;

  for (const edit of artifact.counterfactuals || []) {
    const { updated, changed } = applyCounterfactualEdit(listing, edit, unnamed);
    if (!changed) continue;
    const newProb = predictListing(artifact, updated).p_calibrated;
    const riskDrop = baseProb - newProb;
    if (riskDrop > 1e-4) {
      recommendations.push({
        id: edit.id,
        title: edit.title,
        category: edit.category,
        cost_myr: edit.cost_myr,
        description: edit.description,
        new_risk: newProb,
        risk_drop: riskDrop,
        est_days_saved: riskDrop * 82.0,
      });
      const step = applyCounterfactualEdit(combined, edit, unnamed);
      combined = step.updated;
      appliedAny = appliedAny || step.changed;
    }
  }

  recommendations.sort((a, b) => b.risk_drop - a.risk_drop);
  const combinedRisk = appliedAny ? predictListing(artifact, combined).p_calibrated : baseProb;

  const fundingItems = [];
  if (safeInt(listing.Vaccinated ?? 3, 3) !== 1) {
    fundingItems.push({ item: "Core vaccination shot", amount_myr: 60 });
  }
  if (safeInt(listing.Dewormed ?? 3, 3) !== 1) {
    fundingItems.push({ item: "Deworming & flea check", amount_myr: 25 });
  }
  if (safeInt(listing.Sterilized ?? 3, 3) !== 1) {
    const isCat = safeInt(listing.Type ?? 1, 1) === 2;
    fundingItems.push({ item: "Subsidized spay/neuter", amount_myr: isCat ? 160 : 220 });
  }
  const health = safeInt(listing.Health ?? 1, 1);
  if (health === 2) {
    fundingItems.push({ item: "Minor injury clinic care", amount_myr: 140 });
  } else if (health === 3) {
    fundingItems.push({ item: "Emergency vet treatment", amount_myr: 420 });
  }
  if (baseProb >= 0.45) {
    fundingItems.push({ item: "30-day food & foster litter", amount_myr: 90 });
  }
  if (fundingItems.length === 0) {
    fundingItems.push({ item: "30-day shelter food & care", amount_myr: 60 });
  }
  const goalMyr = fundingItems.reduce((acc, it) => acc + it.amount_myr, 0);

  return {
    base_risk: baseProb,
    combined_risk: combinedRisk,
    combined_risk_drop: baseProb - combinedRisk,
    recommendations,
    fundraising_goal_myr: goalMyr,
    fundraising_goal_usd: Math.round((goalMyr / 4.45) * 100) / 100,
    fundraising_items: fundingItems,
  };
}

export function applySelectedFixes(artifact, listing, selectedIds) {
  const unnamed = new Set(artifact.nlp.unnamed_tokens);
  const selected = new Set(selectedIds);
  let working = { ...listing };
  for (const edit of artifact.counterfactuals || []) {
    if (!selected.has(edit.id)) continue;
    working = applyCounterfactualEdit(working, edit, unnamed).updated;
  }
  return {
    listing: working,
    prediction: predictListing(artifact, working),
  };
}

function tokenSetForJaccard(desc) {
  const tokens = normalizeText(desc).match(/[a-z]{3,}/g) || [];
  return new Set(tokens);
}

function jaccard(a, b) {
  if (a.size === 0 || b.size === 0) return 0;
  let inter = 0;
  for (const tok of a) {
    if (b.has(tok)) inter += 1;
  }
  const union = a.size + b.size - inter;
  return union === 0 ? 0 : inter / union;
}

export function detectDuplicatesAndAnomalies(listings) {
  const flagsByIndex = listings.map(() => []);
  const sigs = listings.map((r) => ({
    tokens: tokenSetForJaccard(r.Description ?? ""),
    type: safeInt(r.Type ?? 1, 1),
    age: safeInt(r.Age ?? 6, 6),
    state: safeInt(r.State ?? 0, 0),
  }));

  for (let i = 0; i < listings.length; i += 1) {
    const r = listings[i];
    if (safeFloat(r.Fee, 0) >= 200) {
      flagsByIndex[i].push("High fee (>= MYR 200)");
    }
    if (safeInt(r.Health, 1) === 3 && safeFloat(r.PhotoAmt, 0) < 2) {
      flagsByIndex[i].push("Verify vet receipt before fundraising");
    }
    if (safeFloat(r.shelter_backlog_count, 0) >= 25) {
      flagsByIndex[i].push("Shelter backlog overload");
    }
    for (let j = i + 1; j < listings.length; j += 1) {
      if (
        sigs[i].type === sigs[j].type &&
        Math.abs(sigs[i].age - sigs[j].age) <= 2 &&
        sigs[i].state === sigs[j].state
      ) {
        const sim = jaccard(sigs[i].tokens, sigs[j].tokens);
        if (sim >= 0.72) {
          const otherId = listings[j].PetID || `row ${j + 1}`;
          const selfId = listings[i].PetID || `row ${i + 1}`;
          flagsByIndex[i].push(`Possible duplicate of ${otherId}`);
          flagsByIndex[j].push(`Possible duplicate of ${selfId}`);
        }
      }
    }
  }
  return flagsByIndex;
}

export function parseShelterCsv(csvText) {
  const text = String(csvText || "").replace(/^\uFEFF/, "");
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;

  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"' && text[i + 1] === '"') {
        field += '"';
        i += 1;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\n") {
      row.push(field);
      if (row.some((cell) => cell.trim() !== "")) rows.push(row);
      row = [];
      field = "";
    } else if (ch !== "\r") {
      field += ch;
    }
  }
  row.push(field);
  if (row.some((cell) => cell.trim() !== "")) rows.push(row);
  if (rows.length < 2) return [];

  const headers = rows[0].map((h) => h.trim());
  const records = [];
  const rescuerCounts = new Map();

  for (let r = 1; r < rows.length; r += 1) {
    const rec = {};
    for (let c = 0; c < headers.length; c += 1) {
      const key = headers[c];
      if (!key) continue;
      rec[key] = rows[r][c] !== undefined ? rows[r][c].trim() : "";
    }
    if (!rec.PetID) rec.PetID = `CSV-${r}`;
    const rid = rec.RescuerID || "default";
    rescuerCounts.set(rid, (rescuerCounts.get(rid) || 0) + 1);
    records.push(rec);
  }

  for (const rec of records) {
    if (!rec.shelter_backlog_count) {
      rec.shelter_backlog_count = rescuerCounts.get(rec.RescuerID || "default") || 1;
    }
  }
  return records;
}

export function runParityChecks(artifact) {
  const vectors = artifact.parity_vectors || [];
  let maxDiff = 0;
  let totalMs = 0;
  const details = [];

  for (const vec of vectors) {
    const res = predictListing(artifact, vec.input);
    const diff = Math.abs(res.p_calibrated - Number(vec.expected_p_calibrated));
    maxDiff = Math.max(maxDiff, diff);
    totalMs += res.latency_ms;
    details.push({
      pet_id: vec.input.PetID || "probe",
      expected: Number(vec.expected_p_calibrated),
      actual: res.p_calibrated,
      abs_diff: diff,
      latency_ms: res.latency_ms,
    });
  }

  return {
    count: vectors.length,
    max_abs_diff: maxDiff,
    avg_latency_ms: vectors.length > 0 ? totalMs / vectors.length : 0,
    passed: vectors.length > 0 && maxDiff < 1e-6,
    details,
  };
}
