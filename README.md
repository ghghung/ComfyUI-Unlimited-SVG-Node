# ComfyUI-Unlimited-SVG

ComfyUI custom nodes for [**baidu/Unlimited-SVG**](https://huggingface.co/baidu/Unlimited-SVG), a vision-language model that redraws any image as a **structured, editable SVG**.

> **Unofficial community project.** This repository is not affiliated with or endorsed by Baidu. The model, its weights and its remote code belong to their respective authors (see [Credits and licenses](#credits-and-licenses)).

<img width="1386" height="919" alt="image" src="https://github.com/user-attachments/assets/cee64afc-63b8-406d-92a0-485fb6f8ee69" />

## Features

- **Three nodes**: model loader, image-to-SVG generator, SVG saver.
- **Every generation parameter exposed**: sampling, temperature, top-p/top-k, repetition controls, token budget, resolution, padding color, tiling, seed.
- **Correct aspect ratio**: optionally crops the SVG `viewBox` back to the source image's shape (the model itself works on a padded square canvas).
- **Truncation repair**: if generation stops before `</svg>`, open elements are closed automatically so the file stays usable.
- **Live monitoring** in the console: prefill time, tokens/s, context length, VRAM, and warnings. Progress bar and **Cancel** button work during generation.
- **VRAM friendly**: unloads other ComfyUI models before running, then keeps / offloads to CPU / unloads the model afterwards.
- **Preview output**: the SVG is rendered to a regular `IMAGE` so you can wire it into any other node.
- **Auto-download**: the model is fetched from Hugging Face on first use.

## Requirements

| | |
|---|---|
| GPU | NVIDIA GPU with **BF16** support (RTX 30-series or newer recommended) |
| VRAM | ~7 GB for the weights, plus working memory for long outputs |
| Disk | ~7 GB for the model |
| OS | Developed on Windows 10/11; should also work on Linux. The upstream project only documents x86-64 Linux |
| ComfyUI | A recent version with a CUDA build of PyTorch |

> **Important:** the model's remote code needs `transformers==4.46.3` (the version pinned by the upstream project). Installing it may downgrade the `transformers` package used by other custom nodes. If that is a concern, use a separate ComfyUI installation for this node.

## Installation

### Option A: git clone (recommended)

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/YOUR_USERNAME/ComfyUI-Unlimited-SVG.git
```

Install the dependencies **with the same Python that runs ComfyUI**.

Windows portable build:

```bat
cd ComfyUI_windows_portable
python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\ComfyUI-Unlimited-SVG\requirements.txt
```

venv / conda / Linux:

```bash
pip install -r ComfyUI/custom_nodes/ComfyUI-Unlimited-SVG/requirements.txt
```

Restart ComfyUI.

### Option B: ComfyUI-Manager

Use *Install via Git URL*, paste the repository URL, then restart ComfyUI.

### Model files

On the first run the loader downloads `baidu/Unlimited-SVG` (~7 GB) to:

```
ComfyUI/models/unlimited_svg/Unlimited-SVG
```

You can also download it yourself (for example with `huggingface-cli download baidu/Unlimited-SVG --local-dir <folder>`) and point `local_model_dir` to that folder. If Hugging Face is slow in your region, set the `HF_ENDPOINT` environment variable to a mirror before starting ComfyUI.

## Quick start

```
Load Image ──► Unlimited-SVG Image to SVG ──► svg ──► Unlimited-SVG Save SVG
                      ▲                    └─► preview ──► Preview Image
                      │
        Unlimited-SVG Model Loader
```

1. Add **Load Image**, **Unlimited-SVG Model Loader**, **Unlimited-SVG Image to SVG** and **Unlimited-SVG Save SVG** (search for "Unlimited-SVG").
2. Connect the loader's `model` and the image to the generator, and the generator's `svg` output to the Save node.
3. Optionally connect `preview` to a **Preview Image** node.
4. Queue the prompt. SVG files are written to `ComfyUI/output/SVG/`.

## Nodes

### Unlimited-SVG Model Loader

| Parameter | Default | Description |
|---|---|---|
| `repo_id` | `baidu/Unlimited-SVG` | Hugging Face repository id |
| `download_if_missing` | on | Download the model when it is not on disk |
| `attn_implementation` | `eager` | `eager` is the safest choice. `sdpa` may be faster but is not guaranteed to work with the model's remote code |
| `local_model_dir` *(optional)* | empty | Use an existing model folder instead of `ComfyUI/models/unlimited_svg/<name>` |

The loader keeps the weights on **CPU**; they are moved to the GPU only while generating.

### Unlimited-SVG Image to SVG

Outputs: `svg` (string), `raw_text` (unprocessed model output), `preview` (rendered image). Batches are processed image by image.

| Parameter | Default | Description |
|---|---|---|
| `prompt` | `<image> SVG:` | The model's native prompt. Must contain `<image>` |
| `resolution` | 2048 | Side of the square canvas (`base_size` = `image_size`). The model targets 2048, other values are experimental |
| `crop_mode` | off | Tiling (experimental). Upstream examples keep it off |
| `pad_gray` | 127 | Gray level of the padding used to make the image square |
| `max_new_tokens` | 30000 | Token budget. Complex images can need more than 10,000 tokens |
| `do_sample` | off | Off = greedy decoding (deterministic). On = sampling, which enables `temperature`, `top_p`, `top_k`, `seed` |
| `temperature` | 0.6 | Only used when `do_sample` is on |
| `top_p` | 1.0 | Only used when `do_sample` is on |
| `top_k` | 0 | `0` disables it. Only used when `do_sample` is on |
| `repetition_penalty` | 1.0 | Upstream value. SVG is naturally repetitive, avoid high values |
| `no_repeat_ngram_size` | 0 | Upstream value (disabled). Values above 0 can break the SVG |
| `seed` | 0 | Only used when `do_sample` is on |
| `repair_truncated` | on | Close open elements when generation stops before `</svg>` |
| `validate_xml` | on | Warn in the console if the result is not well-formed XML |
| `render_preview` | on | Render the SVG into the `preview` output (needs `resvg-py`) |
| `preview_size` | 1024 | Longest edge of the preview, in pixels |
| `crop_to_original_aspect` | on | Crop the SVG `viewBox` to the original aspect ratio (see below) |
| `log_interval` | 500 | Print a status line every N tokens. `0` prints only the final summary |
| `save_svg` / `filename_prefix` | off | Save directly from this node. Usually use the Save node instead |
| `free_comfy_vram` | on | Unload other ComfyUI models before running |
| `after_run` | `offload_to_cpu` | `keep_on_gpu` (fastest, keeps ~7 GB busy), `offload_to_cpu`, or `unload` |

### Unlimited-SVG Save SVG

| Parameter | Default | Description |
|---|---|---|
| `svg` | | Connect the `svg` output of the generator |
| `filename_prefix` | `SVG/unlimited_svg` | Saved under `ComfyUI/output` as `<prefix>_00001_.svg`, with an auto-incremented counter |

## Choosing sampling settings

Following the upstream recommendations:

- **CAD drawings, diagrams, charts, anything that needs exact geometry and text**: keep `do_sample` **off** (greedy), or turn it on with a low temperature (`0`–`0.3`).
- **Natural scenes and photos**: turn `do_sample` **on** with `temperature` around `0.5`–`0.8` to avoid repetition loops and get more varied strokes.

## Aspect ratio and the `crop_to_original_aspect` option

Like the official examples, the node resizes the image's long edge to the canvas size (2048 px), centers it on a **gray square canvas** and sends that to the model. The model therefore draws on a square canvas, and the raw SVG contains empty margins when the source is not square.

With `crop_to_original_aspect` enabled, the node rewrites the root `<svg>` attributes so that:

- `viewBox` covers only the region where the original image sits,
- `width` / `height` equal the original image size.

No vector element is modified, and `raw_text` still contains the untouched model output. The crop assumes the SVG's coordinate system is a square canvas; if the `viewBox` is not square the step is skipped. Turn the option off if you ever see content cut off.

## Reading the console log

A typical run prints:

```
[Unlimited-SVG] GPU: NVIDIA GeForce RTX 4080 SUPER (16.0 GB) | model on GPU in 3.1s | attn=eager | resolution=2048 | ...
[Unlimited-SVG] Prefill: initial context = <N> tokens (vision + prompt) | preprocessing + vision encoder: <t>s | ...
[Unlimited-SVG] tokens 1500/30000 | context <N> | 55.0 tok/s (recent), 56.0 tok/s (avg) | elapsed 31s | VRAM alloc 7.1 GB
[Unlimited-SVG] DONE: <n> tokens generated in <t>s | decode <x> tok/s | final context <N> | VRAM alloc ...
```

What to look at:

- **Steady tok/s** over the whole run is healthy. A sudden, large drop usually means VRAM is full and the Windows NVIDIA driver is spilling into system RAM. The node prints a warning when peak VRAM exceeds 92 % of the card.
- **`Reached max_new_tokens`** means the SVG was cut. Raise `max_new_tokens`, or turn on `do_sample` (greedy decoding can fall into repetition loops on natural images).
- Reference point: on a Windows PC with an RTX 4080 SUPER and default settings, generation ran at roughly 55 tokens/s. Speed is mostly limited by per-token overhead of the Transformers implementation rather than raw GPU power; the upstream project reports real-time generation with vLLM.

## Troubleshooting

| Problem | What to try |
|---|---|
| Import error mentioning `LlamaFlashAttention2` or other `transformers` internals | Check `pip show transformers` **with ComfyUI's Python**. It must be `4.46.3` (and `tokenizers` `0.20.3`) |
| Installing requirements breaks other custom nodes | Use a separate ComfyUI install for this node |
| `CUDA is not available` | Your ComfyUI has a CPU-only PyTorch, or the NVIDIA driver is missing |
| CUDA out of memory | Keep `free_comfy_vram` on, use `after_run = offload_to_cpu`, lower `resolution`, close other GPU apps |
| Very slow after a while | Check the VRAM warning in the log; see "Reading the console log" |
| SVG is cut / invalid | Increase `max_new_tokens`; try `do_sample` on with `temperature` ≈ 0.6; keep `repair_truncated` on |
| `preview` is a white image | `pip install resvg-py` (using ComfyUI's Python) and restart |
| Download is slow or fails | Use a mirror via `HF_ENDPOINT`, or download the model manually and set `local_model_dir` |
| Content looks cut off after cropping | Turn `crop_to_original_aspect` off and open an issue with the `raw_text` output |

When reporting a bug, please include the `[Unlimited-SVG]` console lines and your package versions.

## How it works (short version)

1. The input image is flattened onto white (to handle transparency), resized and centered on a gray square canvas.
2. The model's own `infer()` method is called with the prompt `<image> SVG:`. The node replaces the generation arguments hard-coded in the upstream code with the values set on the node.
3. The first complete `<svg>…</svg>` block is extracted from the text output (repaired if truncated), optionally cropped to the source aspect ratio, validated, and returned.

## Security note

The model repository contains Python code that is executed on your machine through `trust_remote_code=True`. This is how the upstream project is distributed. Only load repositories you trust, and review the code if you point `repo_id` at anything other than `baidu/Unlimited-SVG`.

## Credits and licenses

- **Unlimited-SVG model**: Baidu ERNIE, Multimodal Team. Model: <https://huggingface.co/baidu/Unlimited-SVG>, code: <https://github.com/baidu/Unlimited-SVG>, project page: <https://unlimited-svg.github.io>. The model is listed on Hugging Face under the MIT license; please check the model card for the current terms.
- The model is built on **DeepSeek-OCR**; its remote code is downloaded together with the model.
- The code in this repository is released under the [MIT License](LICENSE).

If you use the model in research, cite the authors:

```bibtex
@misc{unlimitedsvg2026,
  title  = {Unlimited SVG Works: Trace On -- Projection of Visual Worlds into SVG-Anything},
  author = {Baidu ERNIE, Multimodal Team},
  year   = {2026},
  url    = {https://unlimited-svg.github.io/}
}
```

## Contributing

Issues and pull requests are welcome. For bug reports, please use the issue template and include your console log.
