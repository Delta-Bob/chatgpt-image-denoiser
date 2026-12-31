# GPT Image denoiser

Removes the grainy noise that ChatGPT leaves in its images, most visible in skies, skin, hair and dark areas. Detail is kept, and it doesn't use AI, so nothing gets redrawn.

![A street lamp against an evening sky, before and after: the grainy noise in the sky is gone and the thin wires are still there](before-after.png)

## Use it

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```
git clone https://github.com/Delta-Bob/gpt-image-denoiser
cd gpt-image-denoiser
uv run denoise.py picture.png
```

This saves `picture-denoised.png` next to your picture. It takes about 20 seconds on a recent Mac.

If too much noise stays, add `--photo 0`. If detail got lost, add `--photo 1` or `--gentle`.

Use the original picture from GPT Image, not one that was already cleaned.

MIT licence. Not connected to OpenAI.
