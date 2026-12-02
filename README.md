# TrainLocal sample: sort a customer message

A model trained in [TrainLocal](https://trainlocal.app), running on a plain web page.
Type a customer message and it is filed as a **Complaint**, **Praise** or a **Question**,
or as **None of these** when it is unlike anything the model was taught.

Everything runs in the visitor's browser. What they type is not sent anywhere.

## What is in here

| File | What it is |
|---|---|
| `index.html`, `style.css`, `demo.js`, `icon.svg` | The page, in TrainLocal's colours. No framework and no build step. |
| `sample-customer-messages.trainlocal.json` | The trained model, 13 KB. It holds no example sentences. |
| `trainlocal-loader.js` | TrainLocal's loader script, as downloaded. |
| `base-model/` | A copy of the ready-made language model the trained model builds on (BGE small, about 35 MB). |
| `vercel.json` | The security headers the page is served with. |

The last three came out of TrainLocal's Export step ("Download bundle with base model") unchanged.

## How the model was made

1. In TrainLocal, **Projects → Samples and import → Try the text sample**. That creates
   three categories with twelve example sentences each, on the BGE small base model.
2. **Train**. It takes a few seconds. The accuracy check, which tests every sentence with a
   model trained without it, reported 91.7%.
3. **Test → "None of these"**: switched on, with the closeness setting at the value the app
   suggested (0.42). This is what lets the page decline to answer an unrelated message.
4. **Export → Download bundle with base model**.

You can repeat those steps and get the same model.

## Run it on your computer

Any static file server works. For example:

```sh
npx serve .
```

Then open the address it prints. Opening `index.html` straight from the disk does not work,
because browsers do not load JavaScript modules from `file:` addresses.

## Put your own model in

1. Train a text project in TrainLocal and download the bundle from Export.
2. Replace `sample-customer-messages.trainlocal.json` and `base-model/` with yours, and
   set `MODEL_FILE` at the top of `demo.js` to your file's name.
3. In `index.html`, rename the trays (`data-tray="…"`) to your category names, and add a
   colour for each in `style.css` where the `[data-tray='…']` rules are.

The three lines that matter are these:

```js
import { loadModel } from './trainlocal-loader.js';
const model = await loadModel('./sample-customer-messages.trainlocal.json', { baseModelPath: './base-model/' });
const result = await model.classify('Can I pay by bank transfer?');
// { label: 'Question', rejected: false, probability: 0.96, scores: [...], similarity: 0.71 }
```

## What the page contacts

- **Its own site**, for the page, the trained model and the base model.
- **cdn.jsdelivr.net**, for [Transformers.js](https://github.com/huggingface/transformers.js),
  the open-source library that runs the model. The loader imports it from there unless you
  pass your own copy as `options.transformers`.

Because the base model is in `base-model/`, nothing is fetched from huggingface.co.

If you serve the page with a Content-Security-Policy, it needs what `vercel.json` has:
`'wasm-unsafe-eval'`, `blob:` and `https://cdn.jsdelivr.net` in `script-src`, and
`https://cdn.jsdelivr.net` in `connect-src`. The library starts itself from a `blob:` script
when it is loaded from another site.

## Limits

This is a sample taught with 36 sentences. It is wrong now and then, most often on praise
and complaints that share words. It knows English only.

## Licences

- The page and the loader: MIT, see `LICENSE`.
- The base model, [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5)
  in the ONNX conversion published as
  [Xenova/bge-small-en-v1.5](https://huggingface.co/Xenova/bge-small-en-v1.5): MIT, as stated
  on its Hugging Face page.
