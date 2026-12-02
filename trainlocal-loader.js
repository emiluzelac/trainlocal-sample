/**
 * TrainLocal loader: use a model trained in TrainLocal on any web page.
 *
 *   import { loadModel } from './trainlocal-loader.js';
 *   const model = await loadModel('/my-text-model.json');
 *   const result = await model.classify('Where is my parcel?');
 *   // { label: 'Question', rejected: false, probability: 0.89, scores: [{ label, probability }, ...],
 *   //   similarity: 0.52 }  similarity (0 to 1, how close the text is to the training examples) is
 *   //   present when the file carries category averages
 *
 * The file holds only the small trained layer and the name and exact version of
 * the base model. The base model is downloaded from huggingface.co by
 * Transformers.js (or read from your own server with options.baseModelPath),
 * and Transformers.js is imported from a public CDN unless you pass your own copy.
 * No dependencies, no build step. The text you classify is not sent anywhere.
 */

export const FORMAT = 'trainlocal-model';
export const FORMAT_VERSION = 1;
const LEGACY_FORMAT = 'trainlocal-lab-head'; // prototype files, version 0
const TRANSFORMERS_CDN = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2';
const MODEL_ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/;
const REVISION = /^(main|[0-9a-f]{40})$/;
const DTYPES = ['q8', 'q4', 'fp16', 'fp32'];
const MAX_CLASSES = 100;
const MAX_DIMENSION = 4096;

function fail(message) {
  throw new Error(`Invalid TrainLocal model file: ${message}`);
}

function finiteArray(value, length, what) {
  if (!Array.isArray(value) || value.length !== length) fail(`${what} has the wrong length.`);
  const out = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    if (typeof value[i] !== 'number' || !Number.isFinite(value[i])) fail(`${what} contains a non-number.`);
    out[i] = value[i];
  }
  return out;
}

function base64Floats(value, length, what) {
  if (typeof value !== 'string' || value.length > MAX_CLASSES * MAX_DIMENSION * 6) fail(`${what} is not valid.`);
  let binary;
  try {
    binary = atob(value);
  } catch {
    fail(`${what} is not valid base64.`);
  }
  if (binary.length !== length * 4) fail(`${what} has the wrong length.`);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  const view = new DataView(bytes.buffer);
  const out = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    out[i] = view.getFloat32(i * 4, true);
    if (!Number.isFinite(out[i])) fail(`${what} contains a non-number.`);
  }
  return out;
}

function parseThreshold(value) {
  if (value === null || value === undefined) return null;
  if (typeof value !== 'object' || Array.isArray(value)) fail('bad threshold.');
  const { minTopScore, minMargin, minSimilarity } = value;
  const ok = (n) => typeof n === 'number' && Number.isFinite(n) && n >= 0 && n <= 1;
  if (!ok(minTopScore) || !ok(minMargin)) fail('bad threshold.');
  if (minSimilarity === undefined) return { minTopScore, minMargin };
  if (!ok(minSimilarity)) fail('bad threshold.');
  return { minTopScore, minMargin, minSimilarity };
}

/** Validates a parsed model file and returns a clean copy. Throws on anything unexpected. */
export function parseModelFile(raw) {
  if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) fail('not an object.');
  const legacy = raw.format === LEGACY_FORMAT && raw.version === 0;
  if (!legacy) {
    if (raw.format !== FORMAT) fail('unknown format.');
    if (raw.version !== FORMAT_VERSION) {
      fail(`version ${String(raw.version)} is not supported by this loader. Update trainlocal-loader.js.`);
    }
    if (raw.task !== 'text-classification') fail('unsupported task.');
  }

  const base = raw.baseModel;
  if (base === null || typeof base !== 'object') fail('missing base model.');
  if (base.source !== 'huggingface') fail('unsupported base model source.');
  if (typeof base.id !== 'string' || !MODEL_ID.test(base.id) || base.id.includes('..')) {
    fail('bad base model ID.');
  }
  const revision = legacy ? 'main' : base.revision;
  if (typeof revision !== 'string' || !REVISION.test(revision)) fail('bad base model revision.');
  if (!DTYPES.includes(base.dtype)) fail('unsupported base model precision.');
  if (base.pooling !== 'mean' && base.pooling !== 'cls') fail('unsupported pooling.');
  if (typeof base.normalize !== 'boolean') fail('bad normalize flag.');

  if (!Array.isArray(raw.classes) || raw.classes.length < 2 || raw.classes.length > MAX_CLASSES) {
    fail('needs between 2 and 100 classes.');
  }
  const classes = raw.classes.map((c) => {
    if (typeof c !== 'string' || c.length === 0 || c.length > 200) fail('bad class name.');
    return c;
  });
  if (!Number.isInteger(raw.dimension) || raw.dimension < 1 || raw.dimension > MAX_DIMENSION) {
    fail('bad vector size.');
  }

  let weights;
  let bias;
  // Optional: each class's average example, to judge how close a text is to the training data.
  let centroids = null;
  if (legacy) {
    weights = finiteArray(raw.weights, classes.length * raw.dimension, 'weights');
    bias = finiteArray(raw.bias, classes.length, 'bias');
  } else {
    const head = raw.head;
    if (head === null || typeof head !== 'object' || head.type !== 'softmax') fail('unsupported trained layer.');
    weights = base64Floats(head.weights, classes.length * raw.dimension, 'weights');
    bias = base64Floats(head.bias, classes.length, 'bias');
    if (head.centroids !== undefined) {
      centroids = base64Floats(head.centroids, classes.length * raw.dimension, 'centroids');
    }
  }

  return {
    baseModel: {
      source: 'huggingface',
      id: base.id,
      revision,
      dtype: base.dtype,
      pooling: base.pooling,
      normalize: base.normalize,
    },
    classes,
    dimension: raw.dimension,
    weights,
    bias,
    centroids,
    threshold: legacy ? null : parseThreshold(raw.threshold),
  };
}

/**
 * Applies the trained layer to one base-model vector. Scores are sorted best
 * first. If the file sets a threshold and the result falls below it, `label`
 * is null and `rejected` is true ("none of these").
 */
export function predictFromVector(model, vector) {
  if (vector.length !== model.dimension) {
    throw new Error(
      `The base model returned ${vector.length} numbers but this file expects ${model.dimension}.`,
    );
  }
  const count = model.classes.length;
  const logits = new Array(count);
  let max = -Infinity;
  for (let c = 0; c < count; c++) {
    let sum = model.bias[c];
    const row = c * model.dimension;
    for (let d = 0; d < model.dimension; d++) sum += model.weights[row + d] * vector[d];
    logits[c] = sum;
    if (sum > max) max = sum;
  }
  let total = 0;
  for (let c = 0; c < count; c++) {
    logits[c] = Math.exp(logits[c] - max);
    total += logits[c];
  }
  const scores = model.classes
    .map((label, c) => ({ label, probability: logits[c] / total }))
    .sort((a, b) => b.probability - a.probability);
  const top = scores[0];
  const margin = top.probability - scores[1].probability;
  // How close the text is to the nearest class's average example (cosine, as the
  // base-model vector is normalized). Text on another subject scores low here even
  // when the trained layer is confident.
  /** @type {number | undefined} */
  let similarity;
  if (model.centroids) {
    similarity = -1;
    for (let c = 0; c < count; c++) {
      let dot = 0;
      const row = c * model.dimension;
      for (let d = 0; d < model.dimension; d++) dot += model.centroids[row + d] * vector[d];
      if (dot > similarity) similarity = dot;
    }
  }
  const t = model.threshold;
  const rejected =
    t !== null &&
    (top.probability < t.minTopScore ||
      margin < t.minMargin ||
      (t.minSimilarity !== undefined && similarity !== undefined && similarity < t.minSimilarity));
  const result = { label: rejected ? null : top.label, rejected, probability: top.probability, scores };
  return similarity === undefined ? result : { ...result, similarity };
}

async function readSource(source) {
  if (typeof source === 'string' || source instanceof URL) {
    const response = await fetch(source);
    if (!response.ok) throw new Error(`Could not fetch the model file (${response.status}).`);
    return response.json();
  }
  if (typeof Blob !== 'undefined' && source instanceof Blob) {
    return JSON.parse(await source.text());
  }
  return source;
}

/**
 * Transformers.js only looks for local model files under a plain path, not a
 * full URL, so a same-site URL is reduced to its path and other sites are refused.
 */
function localModelPath(value) {
  let path = value;
  if (/^https?:\/\//i.test(value)) {
    const url = new URL(value);
    if (!globalThis.location || url.origin !== globalThis.location.origin) {
      throw new Error('baseModelPath must be a folder on the same site as the page.');
    }
    path = url.pathname;
  }
  return path.endsWith('/') ? path : `${path}/`;
}

/**
 * Tidies text the way the TrainLocal app does before it reads an example or a
 * test message, so the same sentence scores the same here as it did there:
 * composed characters, no control or direction-override characters, single
 * spaces, nothing at the ends.
 */
export function normalizeText(raw) {
  return raw
    .normalize('NFC')
    // eslint-disable-next-line no-control-regex
    .replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f\u202a-\u202e\u2066-\u2069]/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}

/**
 * Loads a TrainLocal model file and its base model.
 *
 * @param source  URL, File/Blob, or the already-parsed file contents.
 * @param options.onProgress     ({ loadedBytes, totalBytes }) while the base model downloads.
 * @param options.allowedModels  If given, refuse files whose base model ID is not in this list.
 *                               Use it when loading files you did not create yourself.
 * @param options.baseModelPath  Folder on your own server holding a copy of the base model
 *                               (the `base-model/` folder of a TrainLocal bundle). When set,
 *                               nothing is fetched from huggingface.co. This switches the
 *                               shared Transformers.js settings to local models for the page.
 * @param options.transformers   Your own import of @huggingface/transformers, instead of the CDN.
 */
export async function loadModel(source, options = {}) {
  const model = parseModelFile(await readSource(source));
  if (options.allowedModels && !options.allowedModels.includes(model.baseModel.id)) {
    throw new Error(`Base model "${model.baseModel.id}" is not in the allowed list.`);
  }

  const transformers = options.transformers ?? (await import(/* @vite-ignore */ TRANSFORMERS_CDN));
  const local = typeof options.baseModelPath === 'string' && options.baseModelPath.length > 0;
  if (local && transformers.env) {
    transformers.env.localModelPath = localModelPath(options.baseModelPath);
    transformers.env.allowLocalModels = true;
    transformers.env.allowRemoteModels = false;
  }
  const files = new Map();
  const extractor = await transformers.pipeline('feature-extraction', model.baseModel.id, {
    dtype: model.baseModel.dtype,
    ...(local ? {} : { revision: model.baseModel.revision }),
    progress_callback: (event) => {
      if (!options.onProgress || event.status !== 'progress' || !event.file) return;
      files.set(event.file, { loaded: event.loaded ?? 0, total: event.total ?? 0 });
      let loadedBytes = 0;
      let totalBytes = 0;
      for (const f of files.values()) {
        loadedBytes += f.loaded;
        totalBytes += f.total;
      }
      options.onProgress({ loadedBytes, totalBytes });
    },
  });

  return {
    classes: [...model.classes],
    baseModel: { ...model.baseModel },
    threshold: model.threshold ? { ...model.threshold } : null,
    async classify(text) {
      const cleaned = typeof text === 'string' ? normalizeText(text) : '';
      if (cleaned.length === 0) {
        throw new Error('classify() needs a non-empty string.');
      }
      const output = await extractor([cleaned], {
        pooling: model.baseModel.pooling,
        normalize: model.baseModel.normalize,
      });
      return predictFromVector(model, output.data);
    },
    async dispose() {
      if (typeof extractor.dispose === 'function') await extractor.dispose();
    },
  };
}
