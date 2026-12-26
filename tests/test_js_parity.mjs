import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  detectDuplicatesAndAnomalies,
  evaluateCounterfactuals,
  explainListing,
  parseShelterCsv,
  predictListing,
  runParityChecks,
} from "../docs/inference.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const modelPath = path.resolve(__dirname, "../docs/model/adoptability_model.json");

const rawBytes = fs.readFileSync(modelPath);
assert.ok(rawBytes.length > 1000, "Model JSON must be non-empty");
assert.ok(rawBytes.length <= 35 * 1024, `Model JSON exceeds 35 KB budget: ${rawBytes.length} bytes`);

const artifact = JSON.parse(rawBytes.toString("utf-8"));

// 1. Exact Python-vs-JS parity across all embedded validation vectors (after 1 warm-up pass)
predictListing(artifact, artifact.sample_batch[0]);
const parity = runParityChecks(artifact);
assert.ok(parity.count >= 12, "Expected >= 12 parity vectors");
assert.ok(
  parity.max_abs_diff < 1e-6,
  `Python-vs-JS max_abs_diff ${parity.max_abs_diff} exceeded 1e-6`
);
assert.ok(
  parity.avg_latency_ms < 2.0,
  `Average browser inference latency ${parity.avg_latency_ms} ms exceeded 2 ms`
);

// 2. Attribution consistency & counterfactual monotonicity
const probe = artifact.sample_batch[0];
const explained = explainListing(artifact, probe);
assert.equal(explained.attributions.length, artifact.feature_names.length);

const cf = evaluateCounterfactuals(artifact, probe);
assert.ok(cf.combined_risk < cf.base_risk, "Combined fixes must lower stay risk on sparse senior pet");
assert.ok(cf.recommendations.length >= 3, "Expected >= 3 actionable fixes on PF-101");

// 3. Anti-abuse duplicate detector catches PF-107 / PF-112-DUP pair
const flags = detectDuplicatesAndAnomalies(artifact.sample_batch);
const dupIdx = artifact.sample_batch.findIndex((p) => p.PetID === "PF-112-DUP");
assert.ok(dupIdx >= 0);
assert.ok(
  flags[dupIdx].some((msg) => msg.includes("duplicate")),
  `Expected duplicate flag on PF-112-DUP, got: ${JSON.stringify(flags[dupIdx])}`
);

// 4. Quoted CSV parser round-trip
const sampleCsv =
  'PetID,Name,Type,Age,Description,Fee,PhotoAmt,RescuerID\n' +
  'CSV-1,"Kopi, Jr.",1,60,"Gentle, calm dog.",0,3,R1\n' +
  'CSV-2,Oyen,2,4,"Playful kitten",50,5,R1\n';
const parsed = parseShelterCsv(sampleCsv);
assert.equal(parsed.length, 2);
assert.equal(parsed[0].Name, "Kopi, Jr.");
assert.equal(parsed[0].shelter_backlog_count, 2);

const singlePred = predictListing(artifact, parsed[1]);
assert.ok(singlePred.p_calibrated > 0 && singlePred.p_calibrated < 1);

console.log(
  JSON.stringify(
    {
      status: "PASS",
      bundle_bytes: rawBytes.length,
      bundle_kb: Number((rawBytes.length / 1024).toFixed(2)),
      parity_vectors: parity.count,
      max_abs_diff: parity.max_abs_diff,
      avg_latency_ms: Number(parity.avg_latency_ms.toFixed(4)),
    },
    null,
    2
  )
);
