# Changelog

## 0.1.0

- Initial release.
- Nodes: **Unlimited-SVG Model Loader**, **Unlimited-SVG Image to SVG**, **Unlimited-SVG Save SVG**.
- All generation parameters exposed (sampling, repetition, token budget, resolution, padding, tiling).
- Automatic repair of SVGs truncated by `max_new_tokens`.
- Optional crop of the SVG `viewBox` back to the source image's aspect ratio.
- Console monitoring: prefill time, tokens/s, context length, VRAM, truncation and VRAM warnings.
- Cancel button support and progress bar during generation.
- VRAM management: free other ComfyUI models before running, keep / offload / unload afterwards.
