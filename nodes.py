"""
ComfyUI-Unlimited-SVG
=====================

ComfyUI custom nodes for `baidu/Unlimited-SVG`, a vision-language model that
redraws any image as a structured, editable SVG.

Nodes
-----
1. Unlimited-SVG Model Loader : finds / downloads the model, returns a lazy handle
                                (weights stay on CPU until generation starts).
2. Unlimited-SVG Image to SVG : runs inference, outputs the SVG (STRING), the raw
                                model text (STRING) and a rendered preview (IMAGE).
3. Unlimited-SVG Save SVG     : writes the SVG string to ComfyUI's output folder.

Security note: the model repository ships its own Python code which is executed
through ``trust_remote_code=True``. Only load repositories you trust.
"""

import gc
import io
import os
import re
import tempfile
import time
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import torch
from PIL import Image, ImageOps

import folder_paths

try:
    import comfy.model_management as mm
    from comfy.utils import ProgressBar
except Exception:  # pragma: no cover - allows importing outside ComfyUI (tests)
    mm = None
    ProgressBar = None

LOG = "[Unlimited-SVG]"
CATEGORY = "Unlimited-SVG"
DEFAULT_REPO = "baidu/Unlimited-SVG"
MODEL_TYPE = "UNLIMITED_SVG_MODEL"


def log(*args):
    print(LOG, *args, flush=True)


# --------------------------------------------------------------------------- #
# Model handle
# --------------------------------------------------------------------------- #
class SVGModelHandle:
    """Holds model + tokenizer. Weights are loaded on CPU and moved to the GPU only for inference."""

    def __init__(self, model_dir: str, attn_implementation: str):
        self.model_dir = model_dir
        self.attn_implementation = attn_implementation
        self.model = None
        self.tokenizer = None
        self.on_gpu = False
        # Read by the patched `generate` on every call.
        self.gen_overrides = {}
        # Called right before generation starts (used for timing / context size).
        self.gen_hook = None

    # -- loading ----------------------------------------------------------- #
    def ensure_loaded(self):
        if self.model is not None:
            return self
        from transformers import AutoModel, AutoTokenizer
        from safetensors import safe_open
        from safetensors.torch import load_file

        log(f"Loading model from {self.model_dir} (CPU, bfloat16) ...")
        tokenizer = AutoTokenizer.from_pretrained(self.model_dir, trust_remote_code=True)

        # Same workaround as the official example: a single safetensors shard
        # without metadata has to be loaded as an explicit state_dict.
        options = {"low_cpu_mem_usage": True}
        weights = list(Path(self.model_dir).glob("model*.safetensors"))
        if len(weights) == 1:
            with safe_open(str(weights[0]), framework="pt", device="cpu") as shard:
                metadata = shard.metadata()
            if metadata is None:
                options = {"low_cpu_mem_usage": False, "state_dict": load_file(str(weights[0]))}

        model = AutoModel.from_pretrained(
            self.model_dir,
            trust_remote_code=True,
            use_safetensors=True,
            torch_dtype=torch.bfloat16,
            attn_implementation=self.attn_implementation,
            **options,
        ).eval()

        original_generate = model.generate
        overrides = self.gen_overrides
        owner = self

        def generate(*args, **kwargs):
            # The remote code hard-codes temperature=0, no_repeat_ngram_size=20,
            # max_new_tokens=8192, ... -> replace them with the values set on the node.
            for key in ("temperature", "top_p", "top_k"):
                kwargs.pop(key, None)
            kwargs.update(overrides)
            if owner.gen_hook is not None:
                owner.gen_hook(args, kwargs)
            return original_generate(*args, **kwargs)

        model.generate = generate
        self.model = model
        self.tokenizer = tokenizer
        self.on_gpu = False
        log("Model loaded.")
        return self

    # -- device management -------------------------------------------------- #
    def to_gpu(self):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available. This model needs an NVIDIA GPU (BF16) and a CUDA build of PyTorch."
            )
        if not self.on_gpu:
            self.model.cuda()
            self.on_gpu = True

    def to_cpu(self):
        if self.model is not None and self.on_gpu:
            self.model.to("cpu")
            self.on_gpu = False
        _empty_cuda_cache()

    def unload(self):
        self.model = None
        self.tokenizer = None
        self.on_gpu = False
        self.gen_overrides.clear()
        self.gen_hook = None
        _empty_cuda_cache()


_HANDLES = {}


def _empty_cuda_cache():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _free_comfy_vram():
    if mm is None:
        return
    try:
        mm.unload_all_models()
        mm.soft_empty_cache()
    except Exception as exc:  # noqa: BLE001
        log("Could not free ComfyUI VRAM:", exc)


def _has_weights(path: str) -> bool:
    p = Path(path)
    return p.is_dir() and (p / "config.json").exists() and any(p.glob("*.safetensors"))


# --------------------------------------------------------------------------- #
# Loader node
# --------------------------------------------------------------------------- #
class UnlimitedSVGLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "repo_id": ("STRING", {
                    "default": DEFAULT_REPO,
                    "tooltip": "Hugging Face repository id of the model.",
                }),
                "download_if_missing": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Download the model (~7 GB) if it is not found in ComfyUI/models/unlimited_svg.",
                }),
                "attn_implementation": (["eager", "sdpa"], {
                    "default": "eager",
                    "tooltip": "'eager' is the recommended, most compatible choice (also on Windows). "
                               "'sdpa' may be faster but is not guaranteed to work with this model's remote code.",
                }),
            },
            "optional": {
                "local_model_dir": ("STRING", {
                    "default": "",
                    "tooltip": "Leave empty to use ComfyUI/models/unlimited_svg/<repo-name>, "
                               "or enter the path of an existing local model folder.",
                }),
            },
        }

    RETURN_TYPES = (MODEL_TYPE,)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(self, repo_id, download_if_missing, attn_implementation, local_model_dir=""):
        local_model_dir = (local_model_dir or "").strip().strip('"')
        if local_model_dir:
            target = local_model_dir
        else:
            target = os.path.join(
                folder_paths.models_dir, "unlimited_svg", repo_id.strip().split("/")[-1]
            )

        if not _has_weights(target):
            if not download_if_missing:
                raise FileNotFoundError(
                    f"Model not found in '{target}'. Enable 'download_if_missing' "
                    f"or download it manually from https://huggingface.co/{repo_id}"
                )
            from huggingface_hub import snapshot_download

            log(f"Downloading {repo_id} -> {target} (this can take a few minutes) ...")
            os.makedirs(target, exist_ok=True)
            snapshot_download(repo_id=repo_id.strip(), local_dir=target)
            log("Download finished.")

        key = (os.path.abspath(target), attn_implementation)
        handle = _HANDLES.get(key)
        if handle is None:
            handle = SVGModelHandle(target, attn_implementation)
            _HANDLES[key] = handle
        handle.ensure_loaded()
        return (handle,)


# --------------------------------------------------------------------------- #
# Helpers: image / svg
# --------------------------------------------------------------------------- #
def _tensor_to_pil(t: torch.Tensor) -> Image.Image:
    arr = (t.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    return Image.fromarray(arr)


def _flatten_alpha(image: Image.Image) -> Image.Image:
    """Composite transparent pixels onto white so they do not turn black (as in the official example)."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


_TAG_RE = re.compile(r"<(/?)([A-Za-z_][\w:.\-]*)((?:[^>\"']|\"[^\"]*\"|'[^']*')*)>")


def _repair_truncated_svg(fragment: str):
    """Cut at the last complete tag, then close every element that is still open."""
    last = fragment.rfind(">")
    if last == -1:
        return None
    fragment = fragment[: last + 1]
    stack = []
    for m in _TAG_RE.finditer(fragment):
        closing, name, rest = m.groups()
        if closing:
            if name in stack:
                while stack and stack.pop() != name:
                    pass
        elif not rest.rstrip().endswith("/"):
            stack.append(name)
    return fragment + "".join(f"</{n}>" for n in reversed(stack))


def _extract_svg(raw: str, repair: bool):
    m = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
    if m:
        return m.group(), False
    if not repair:
        return None, False
    start = raw.find("<svg")
    if start == -1:
        return None, False
    fixed = _repair_truncated_svg(raw[start:])
    return fixed, fixed is not None


_ROOT_RE = re.compile(r"<svg\b((?:[^>\"']|\"[^\"]*\"|'[^']*')*)>", re.DOTALL)
_ATTR_RE = re.compile(r"([\w:.\-]+)\s*=\s*(\"[^\"]*\"|'[^']*')", re.DOTALL)


def _num(text):
    if text is None or "%" in text:
        return None
    m = re.match(r"\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", text)
    return float(m.group(1)) if m else None


def _fmt(x: float) -> str:
    return f"{x:.2f}".rstrip("0").rstrip(".")


def _svg_geometry(svg: str):
    """Return (viewBox | None, width | None, height | None) of the root <svg> element."""
    m = _ROOT_RE.search(svg)
    if not m:
        return None, None, None
    attrs = {k: v[1:-1] for k, v in _ATTR_RE.findall(m.group(1))}
    vb = None
    if "viewBox" in attrs:
        parts = [p for p in re.split(r"[\s,]+", attrs["viewBox"].strip()) if p]
        if len(parts) == 4:
            try:
                vb = tuple(float(p) for p in parts)
            except ValueError:
                vb = None
    return vb, _num(attrs.get("width")), _num(attrs.get("height"))


def _rewrite_root(svg: str, viewbox=None, width=None, height=None) -> str:
    """Overwrite viewBox / width / height on the root <svg> tag and keep every other attribute."""
    m = _ROOT_RE.search(svg)
    if not m:
        return svg
    attr_text = m.group(1)
    kept = [(k, v) for k, v in _ATTR_RE.findall(attr_text) if k not in ("viewBox", "width", "height")]
    new = []
    if viewbox is not None:
        new.append(("viewBox", '"' + " ".join(_fmt(x) for x in viewbox) + '"'))
    if width is not None:
        new.append(("width", f'"{_fmt(float(width))}"'))
    if height is not None:
        new.append(("height", f'"{_fmt(float(height))}"'))
    tail = "/" if attr_text.rstrip().endswith("/") else ""
    tag = "<svg " + " ".join(f"{k}={v}" for k, v in new + kept) + tail + ">"
    return svg[: m.start()] + tag + svg[m.end():]


def _pad_geometry(orig_w: int, orig_h: int, canvas: int):
    """Where the original image sits inside the square canvas after ImageOps.pad (computed with PIL itself)."""
    resized = ImageOps.contain(Image.new("L", (orig_w, orig_h)), (canvas, canvas))
    nw, nh = resized.size
    return nw, nh, int((canvas - nw) * 0.5), int((canvas - nh) * 0.5)


def _crop_to_original(svg: str, orig_w: int, orig_h: int, canvas: int) -> str:
    """Crop the SVG viewBox to the region holding the original image (drops the square canvas padding)."""
    vb, w, h = _svg_geometry(svg)
    if vb is None:
        vb = (0.0, 0.0, w, h) if (w and h) else (0.0, 0.0, float(canvas), float(canvas))
    vx, vy, vw, vh = vb
    if vw <= 0 or vh <= 0 or abs(vw - vh) > 0.02 * max(vw, vh):
        log(f"viewBox is not square ({_fmt(vw)} x {_fmt(vh)}) -> skipping the crop to the original aspect ratio.")
        return svg
    nw, nh, ox, oy = _pad_geometry(orig_w, orig_h, canvas)
    kx, ky = vw / canvas, vh / canvas
    rect = (vx + ox * kx, vy + oy * ky, nw * kx, nh * ky)
    log(f"Cropped viewBox -> {' '.join(_fmt(x) for x in rect)} (source {orig_w}x{orig_h}, canvas {canvas})")
    return _rewrite_root(svg, viewbox=rect, width=orig_w, height=orig_h)


def _render_svg(svg: str, max_edge: int) -> Image.Image:
    """Render the SVG to a PIL image whose longest edge is `max_edge`, keeping the SVG's aspect ratio."""
    target = None
    vb, w, h = _svg_geometry(svg)
    if vb is None and w and h:
        vb = (0.0, 0.0, w, h)
    to_render = svg
    if vb and vb[2] > 0 and vb[3] > 0:
        aspect = vb[2] / vb[3]
        if aspect >= 1:
            target = (max_edge, max(1, round(max_edge / aspect)))
        else:
            target = (max(1, round(max_edge * aspect)), max_edge)
        to_render = _rewrite_root(svg, viewbox=vb, width=target[0], height=target[1])

    png = None
    try:
        import resvg_py

        png = bytes(resvg_py.svg_to_bytes(svg_string=to_render))
    except Exception as exc:  # noqa: BLE001
        try:
            import cairosvg

            png = cairosvg.svg2png(bytestring=to_render.encode("utf-8"))
        except Exception:  # noqa: BLE001
            log("Preview rendering failed (install 'resvg-py' to enable it):", exc)
    if png is None:
        return Image.new("RGB", target or (max_edge, max_edge), (255, 255, 255))
    img = _flatten_alpha(Image.open(io.BytesIO(png)))
    if max(img.size) != max_edge:
        img = ImageOps.contain(img, (max_edge, max_edge), method=Image.Resampling.LANCZOS)
    return img


def _save_svg(svg: str, prefix: str) -> str:
    out_root = os.path.abspath(folder_paths.get_output_directory())
    sub, name = os.path.split(prefix.strip() or "SVG/unlimited_svg")
    name = name or "unlimited_svg"
    full_dir = os.path.abspath(os.path.join(out_root, sub))
    if os.path.commonpath([out_root, full_dir]) != out_root:
        raise ValueError("filename_prefix must stay inside ComfyUI's output folder.")
    os.makedirs(full_dir, exist_ok=True)
    pattern = re.compile(rf"^{re.escape(name)}_(\d+)_?\.svg$")
    counter = 1
    for f in os.listdir(full_dir):
        m = pattern.match(f)
        if m:
            counter = max(counter, int(m.group(1)) + 1)
    path = os.path.join(full_dir, f"{name}_{counter:05}_.svg")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(svg)
    return path


def _vram_text() -> str:
    if not torch.cuda.is_available():
        return ""
    return f" | VRAM alloc {torch.cuda.memory_allocated() / 1024 ** 3:.1f} GB"


def _describe_tensors(args, kwargs) -> str:
    items = [f"arg{i}{tuple(a.shape)}" for i, a in enumerate(args) if torch.is_tensor(a)]
    items += [f"{k}{tuple(v.shape)}" for k, v in kwargs.items() if torch.is_tensor(v)]
    return ", ".join(items) or "none"


def _make_monitor(total_tokens: int, interval: int):
    """A StoppingCriteria used as a monitor: progress bar, Cancel support, tok/s + context logging."""
    from transformers import StoppingCriteria

    class Monitor(StoppingCriteria):
        def __init__(self):
            self.total = total_tokens
            self.interval = interval
            self.pbar = ProgressBar(total_tokens) if ProgressBar else None
            self.t_infer_start = time.perf_counter()
            self.t_gen_start = None
            self.t_first = None
            self.t_last = None
            self.id_offset = 0   # length of input_ids that belongs to the prompt
            self.ctx_offset = 0  # tokens already in context before the first generated token
            self.generated = 0
            self._log_n = 0
            self._log_t = None
            self._pbar_n = 0

        # Called by the patched generate(), right before decoding starts.
        def on_generate_start(self, args, kwargs):
            self.t_gen_start = time.perf_counter()
            ids = kwargs.get("input_ids")
            if ids is None and args and torch.is_tensor(args[0]):
                ids = args[0]
            emb = kwargs.get("inputs_embeds")
            if ids is not None and ids.dim() >= 1 and int(ids.shape[-1]) > 0:
                self.id_offset = self.ctx_offset = int(ids.shape[-1])
            elif emb is not None:
                self.id_offset, self.ctx_offset = 0, int(emb.shape[1])
            else:
                log("Could not determine the prompt length; 'context' values below exclude the prompt.")
            log(
                f"Prefill: initial context = {self.ctx_offset} tokens (vision + prompt) | "
                f"preprocessing + vision encoder: {self.t_gen_start - self.t_infer_start:.1f}s | "
                f"generate() tensors: {_describe_tensors(args, kwargs)}"
            )

        def __call__(self, input_ids, scores, **kwargs):
            if mm is not None:
                mm.throw_exception_if_processing_interrupted()
            now = time.perf_counter()
            n = max(0, int(input_ids.shape[-1]) - self.id_offset)
            self.generated = n
            self.t_last = now
            if self.t_first is None and n >= 1:
                self.t_first = now
                self._log_n, self._log_t = n, now
                if self.t_gen_start is not None:
                    log(f"First token after {now - self.t_gen_start:.1f}s (prefill).")
            if self.pbar is not None and n - self._pbar_n >= 32:
                self.pbar.update_absolute(min(n, self.total), self.total)
                self._pbar_n = n
            if self.interval > 0 and self._log_t is not None and n - self._log_n >= self.interval:
                recent = (n - self._log_n) / max(now - self._log_t, 1e-9)
                avg = (n - 1) / max(now - self.t_first, 1e-9)
                log(
                    f"tokens {n}/{self.total} | context {n + self.ctx_offset} | "
                    f"{recent:.1f} tok/s (recent), {avg:.1f} tok/s (avg) | "
                    f"elapsed {now - self.t_infer_start:.0f}s{_vram_text()}"
                )
                self._log_n, self._log_t = n, now
            return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)

        def summary(self):
            n = self.generated
            total_time = time.perf_counter() - self.t_infer_start
            parts = [f"DONE: {n} tokens generated in {total_time:.1f}s"]
            if self.t_first is not None and self.t_last is not None and n > 1 and self.t_last > self.t_first:
                parts.append(f"decode {(n - 1) / (self.t_last - self.t_first):.1f} tok/s")
            parts.append(f"final context {n + self.ctx_offset}")
            log(" | ".join(parts) + _vram_text())
            if n >= self.total - 1:
                log("Reached max_new_tokens -> the SVG is probably truncated. Increase max_new_tokens if needed.")
            if torch.cuda.is_available():
                total_mem = torch.cuda.get_device_properties(0).total_memory
                peak = torch.cuda.max_memory_reserved()
                if peak > 0.92 * total_mem:
                    log(
                        "WARNING: VRAM is almost full (peak reserved "
                        f"{peak / 1024 ** 3:.1f}/{total_mem / 1024 ** 3:.1f} GB). On Windows the NVIDIA driver may "
                        "spill into system RAM, which slows generation a lot. Lower 'resolution' or close other apps."
                    )

    return Monitor()


# --------------------------------------------------------------------------- #
# Generate node
# --------------------------------------------------------------------------- #
class UnlimitedSVGGenerate:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model": (MODEL_TYPE,),
                "prompt": ("STRING", {
                    "default": "<image> SVG:",
                    "tooltip": "The model's native prompt. It must contain <image>.",
                }),
                # ---- image preprocessing ----
                "resolution": ("INT", {
                    "default": 2048, "min": 512, "max": 4096, "step": 64,
                    "tooltip": "Side of the square canvas (base_size = image_size). The model targets 2048; "
                               "other values are experimental.",
                }),
                "crop_mode": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Enable tiling (experimental). The official examples keep it OFF.",
                }),
                "pad_gray": ("INT", {
                    "default": 127, "min": 0, "max": 255,
                    "tooltip": "Gray level of the padding added to make the image square (official: 127).",
                }),
                # ---- generation ----
                "max_new_tokens": ("INT", {
                    "default": 30000, "min": 256, "max": 200000, "step": 256,
                    "tooltip": "Complex SVGs can exceed 10,000 tokens. Increase if the SVG gets truncated.",
                }),
                "do_sample": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "OFF = greedy decoding (deterministic; best for CAD, diagrams, charts). "
                               "ON = sampling (recommended for natural images and photos).",
                }),
                "temperature": ("FLOAT", {
                    "default": 0.6, "min": 0.01, "max": 2.0, "step": 0.05,
                    "tooltip": "Only used when do_sample is ON. Suggested: 0-0.3 for exact detail, "
                               "0.5-0.8 for natural images (avoids repetition loops).",
                }),
                "top_p": ("FLOAT", {
                    "default": 1.0, "min": 0.01, "max": 1.0, "step": 0.01,
                    "tooltip": "Only used when do_sample is ON.",
                }),
                "top_k": ("INT", {
                    "default": 0, "min": 0, "max": 1000,
                    "tooltip": "0 = disabled. Only used when do_sample is ON.",
                }),
                "repetition_penalty": ("FLOAT", {
                    "default": 1.0, "min": 0.5, "max": 2.0, "step": 0.01,
                    "tooltip": "Official value: 1.0. SVG is naturally repetitive, so avoid high values.",
                }),
                "no_repeat_ngram_size": ("INT", {
                    "default": 0, "min": 0, "max": 100,
                    "tooltip": "Official value: 0 (disabled). Values > 0 forbid repeated n-grams and can break the SVG.",
                }),
                "seed": ("INT", {
                    "default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF,
                    "tooltip": "Only used when do_sample is ON.",
                }),
                # ---- post-processing ----
                "repair_truncated": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "If generation stops before </svg>, close the open elements so the file is still usable.",
                }),
                "validate_xml": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Check that the SVG is well-formed XML (prints a warning only, never blocks).",
                }),
                "render_preview": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Render the SVG to an IMAGE output (requires the 'resvg-py' package).",
                }),
                "preview_size": ("INT", {
                    "default": 1024, "min": 256, "max": 4096, "step": 64,
                    "tooltip": "Longest edge of the preview image in pixels.",
                }),
                "crop_to_original_aspect": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "The model draws on a square canvas (the input is padded). ON = crop the SVG viewBox "
                               "back to the original image's aspect ratio. Turn OFF if content appears cut off.",
                }),
                "log_interval": ("INT", {
                    "default": 500, "min": 0, "max": 10000, "step": 50,
                    "tooltip": "Print a console line (tok/s, context, VRAM) every N generated tokens. "
                               "0 = only print the final summary.",
                }),
                "save_svg": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Save the SVG directly from this node. Usually better to use the 'Unlimited-SVG Save SVG' node.",
                }),
                "filename_prefix": ("STRING", {
                    "default": "SVG/unlimited_svg",
                    "tooltip": "Only used when save_svg is ON.",
                }),
                # ---- memory ----
                "free_comfy_vram": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Unload other ComfyUI models before running so the GPU has enough free VRAM.",
                }),
                "after_run": (["offload_to_cpu", "keep_on_gpu", "unload"], {
                    "default": "offload_to_cpu",
                    "tooltip": "offload_to_cpu: give VRAM back to other nodes, quick to reload next time. "
                               "keep_on_gpu: fastest, but keeps ~7 GB+ of VRAM occupied. "
                               "unload: free everything (the model is reloaded from disk next time).",
                }),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "IMAGE")
    RETURN_NAMES = ("svg", "raw_text", "preview")
    OUTPUT_IS_LIST = (True, True, False)
    FUNCTION = "generate"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def generate(self, image, model, prompt, resolution, crop_mode, pad_gray,
                 max_new_tokens, do_sample, temperature, top_p, top_k,
                 repetition_penalty, no_repeat_ngram_size, seed,
                 repair_truncated, validate_xml, render_preview, preview_size,
                 crop_to_original_aspect, log_interval,
                 save_svg, filename_prefix, free_comfy_vram, after_run):
        handle: SVGModelHandle = model
        handle.ensure_loaded()
        if free_comfy_vram:
            _free_comfy_vram()
        t0 = time.perf_counter()
        handle.to_gpu()
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            log(
                f"GPU: {props.name} ({props.total_memory / 1024 ** 3:.1f} GB) | model on GPU in "
                f"{time.perf_counter() - t0:.1f}s | attn={handle.attn_implementation} | "
                f"resolution={resolution} | max_new_tokens={max_new_tokens} | "
                f"{'sampling T=' + str(temperature) if do_sample else 'greedy'}"
            )

        if "<image>" not in prompt:
            prompt = "<image>\n" + prompt

        svgs, raws, previews, saved = [], [], [], []
        try:
            for idx in range(image.shape[0]):
                log(f"Image {idx + 1}/{image.shape[0]} ...")
                orig_h, orig_w = int(image.shape[1]), int(image.shape[2])
                raw = self._infer_one(
                    handle, image[idx], prompt, resolution, crop_mode, pad_gray,
                    max_new_tokens, do_sample, temperature, top_p, top_k,
                    repetition_penalty, no_repeat_ngram_size, seed + idx, log_interval,
                )
                svg, repaired = _extract_svg(raw, repair_truncated)
                if svg is None:
                    log("No complete SVG found in the output (you may need a larger max_new_tokens).")
                    svg = ""
                elif repaired:
                    log("The SVG was truncated -> open elements were closed automatically.")

                if svg and crop_to_original_aspect:
                    svg = _crop_to_original(svg, orig_w, orig_h, resolution)

                if svg and validate_xml:
                    try:
                        ElementTree.fromstring(svg)
                    except ElementTree.ParseError as exc:
                        log("Warning: the SVG is not well-formed XML:", exc)

                if svg and save_svg:
                    path = _save_svg(svg, filename_prefix)
                    saved.append(path)
                    log("Saved:", path)

                svgs.append(svg)
                raws.append(raw)
                if render_preview:
                    if svg:
                        img = _render_svg(svg, preview_size)
                    else:
                        img = Image.new("RGB", (preview_size, preview_size), (255, 255, 255))
                    previews.append(img.convert("RGB"))
        finally:
            handle.gen_overrides.clear()
            handle.gen_hook = None
            if after_run == "offload_to_cpu":
                handle.to_cpu()
            elif after_run == "unload":
                handle.unload()

        if previews:
            # Images may differ in size / aspect ratio -> center them on a white canvas so they can be batched.
            pw = max(p.width for p in previews)
            ph = max(p.height for p in previews)
            arrays = []
            for p in previews:
                if p.size != (pw, ph):
                    bg = Image.new("RGB", (pw, ph), (255, 255, 255))
                    bg.paste(p, ((pw - p.width) // 2, (ph - p.height) // 2))
                    p = bg
                arrays.append(np.asarray(p, dtype=np.float32) / 255.0)
            preview_tensor = torch.from_numpy(np.stack(arrays, axis=0))
        else:
            preview_tensor = torch.ones((1, 64, 64, 3), dtype=torch.float32)

        ui_text = saved if saved else ["(nothing saved - connect the 'svg' output to an Unlimited-SVG Save SVG node)"]
        return {"ui": {"text": ui_text}, "result": (svgs, raws, preview_tensor)}

    @staticmethod
    def _infer_one(handle, img_tensor, prompt, resolution, crop_mode, pad_gray,
                   max_new_tokens, do_sample, temperature, top_p, top_k,
                   repetition_penalty, no_repeat_ngram_size, seed, log_interval):
        pil = _flatten_alpha(_tensor_to_pil(img_tensor))
        pil = ImageOps.pad(
            pil, (resolution, resolution), method=Image.Resampling.BICUBIC,
            color=(pad_gray, pad_gray, pad_gray),
        )

        overrides = {
            "max_new_tokens": int(max_new_tokens),
            "no_repeat_ngram_size": int(no_repeat_ngram_size),
            "repetition_penalty": float(repetition_penalty),
            "do_sample": bool(do_sample),
        }
        if do_sample:
            overrides.update(temperature=float(temperature), top_p=float(top_p), top_k=int(top_k))
            torch.manual_seed(int(seed) % (2 ** 63))
            torch.cuda.manual_seed_all(int(seed) % (2 ** 63))

        from transformers import StoppingCriteriaList

        monitor = _make_monitor(int(max_new_tokens), int(log_interval))
        overrides["stopping_criteria"] = StoppingCriteriaList([monitor])
        handle.gen_overrides.clear()
        handle.gen_overrides.update(overrides)
        handle.gen_hook = monitor.on_generate_start
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        with tempfile.TemporaryDirectory() as directory:
            prepared = Path(directory) / "input.png"
            pil.save(prepared)
            with torch.inference_mode():
                raw = handle.model.infer(
                    handle.tokenizer,
                    prompt=prompt,
                    image_file=str(prepared),
                    output_path=directory,
                    base_size=int(resolution),
                    image_size=int(resolution),
                    crop_mode=bool(crop_mode),
                    eval_mode=True,
                )
        monitor.summary()
        return raw if isinstance(raw, str) else str(raw)


# --------------------------------------------------------------------------- #
# Save node
# --------------------------------------------------------------------------- #
class UnlimitedSVGSave:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "svg": ("STRING", {
                    "forceInput": True,
                    "tooltip": "Connect the 'svg' output of the Unlimited-SVG Image to SVG node here.",
                }),
                "filename_prefix": ("STRING", {
                    "default": "SVG/unlimited_svg",
                    "tooltip": "Saved inside ComfyUI/output. Sub-folders are allowed, e.g. SVG/my_file.",
                }),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("file_path",)
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def save(self, svg, filename_prefix):
        if isinstance(svg, (list, tuple)):
            svg = svg[0] if svg else ""
        if not svg or not svg.strip():
            log("Save SVG: the SVG string is empty, nothing was saved.")
            return {"ui": {"text": ["(empty SVG - nothing saved)"]}, "result": ("",)}
        path = _save_svg(svg, filename_prefix)
        log("Saved:", path)
        return {"ui": {"text": [path]}, "result": (path,)}


NODE_CLASS_MAPPINGS = {
    "UnlimitedSVGLoader": UnlimitedSVGLoader,
    "UnlimitedSVGGenerate": UnlimitedSVGGenerate,
    "UnlimitedSVGSave": UnlimitedSVGSave,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "UnlimitedSVGLoader": "Unlimited-SVG Model Loader",
    "UnlimitedSVGGenerate": "Unlimited-SVG Image to SVG",
    "UnlimitedSVGSave": "Unlimited-SVG Save SVG",
}
