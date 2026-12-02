// Everything this page does with the model. To use your own, change MODEL_FILE
// (and the folder in baseModelPath if you downloaded a bundle from TrainLocal),
// then rename the trays in index.html to your categories.
import { loadModel } from './trainlocal-loader.js';

const MODEL_FILE = './sample-customer-messages.trainlocal.json';
const BASE_MODEL_FOLDER = './base-model/';

const form = document.querySelector('#sort-form');
const input = document.querySelector('#message');
const button = document.querySelector('#sort-button');
const status = document.querySelector('#status');
const progress = document.querySelector('#load-progress');
const answer = document.querySelector('#answer');

const percent = (n) => `${Math.round(n * 100)}%`;
const megabytes = (bytes) => `${(bytes / 1_000_000).toFixed(0)} MB`;

/** Builds an element with text; text is never inserted as HTML. */
function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

let model;
try {
  model = await loadModel(MODEL_FILE, {
    baseModelPath: BASE_MODEL_FOLDER,
    onProgress: ({ loadedBytes, totalBytes }) => {
      if (totalBytes > 0) {
        progress.value = loadedBytes / totalBytes;
        status.textContent = `Downloading the model: ${megabytes(loadedBytes)} of ${megabytes(totalBytes)}.`;
      }
    },
  });
  progress.hidden = true;
  button.disabled = false;
  button.textContent = 'Sort message';
  status.textContent = 'Ready. The model is running in this tab.';
} catch (error) {
  progress.hidden = true;
  button.textContent = 'Model not loaded';
  status.textContent = `The model could not be loaded. Check your connection and reload the page. (${error.message})`;
  status.classList.add('problem');
}

function showAnswer(text, result, milliseconds) {
  const verdict = el('p', undefined, 'verdict');
  verdict.dataset.tray = result.rejected ? 'none' : result.label;
  verdict.append(el('strong', result.rejected ? 'None of these' : result.label));
  verdict.append(
    result.rejected
      ? 'Not close enough to anything it was taught, or too close to call.'
      : `${percent(result.probability)} sure, in ${milliseconds} ms.`,
  );

  const bars = el('dl', undefined, 'bars');
  for (const score of result.scores) {
    const row = el('div');
    row.dataset.tray = score.label;
    row.append(el('dt', score.label), el('dd', percent(score.probability)));
    const bar = el('span', undefined, 'bar');
    bar.style.setProperty('--share', score.probability);
    row.append(bar);
    bars.append(row);
  }

  answer.replaceChildren(el('blockquote', text), verdict, bars);
  if (result.similarity !== undefined) {
    answer.append(
      el(
        'p',
        `Closeness to what it was taught: ${result.similarity.toFixed(2)} (0 is unrelated, 1 is the same meaning).`,
        'quiet',
      ),
    );
  }
}

function fileInTray(text, result) {
  const tray = document.querySelector(`[data-tray="${result.rejected ? 'none' : result.label}"].tray`);
  if (!tray) return;
  tray.querySelector('ul').prepend(el('li', text));
  const count = tray.querySelector('.count');
  count.textContent = String(Number(count.textContent) + 1);
}

async function sort(text) {
  if (!model || button.disabled) return;
  button.disabled = true;
  try {
    const started = performance.now();
    const result = await model.classify(text);
    showAnswer(text, result, Math.round(performance.now() - started));
    fileInTray(text, result);
  } catch (error) {
    answer.replaceChildren(el('p', `That could not be sorted. ${error.message}`, 'problem'));
  } finally {
    button.disabled = false;
  }
}

form.addEventListener('submit', (event) => {
  event.preventDefault();
  const text = input.value.trim();
  if (text) void sort(text);
});

// Ctrl+Enter, or Cmd+Enter on a Mac, sorts from inside the text box.
input.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) form.requestSubmit();
});

for (const tryout of document.querySelectorAll('[data-try]')) {
  tryout.addEventListener('click', () => {
    input.value = tryout.textContent;
    form.requestSubmit();
  });
}
