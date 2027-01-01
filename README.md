# ChatGPT image denoiser

Removes the grainy noise that ChatGPT leaves in its images, most visible in skies, skin, hair and dark areas. Detail is kept, and it doesn't use AI, so nothing gets redrawn.

![A cloud in a blue sky, before and after: the grainy noise in the sky is gone and the edge of the cloud is still sharp](before-after.png)

A close-up of a picture straight from GPT Image, cleaned with `--photo 0`.

## Use it

**[Try it in your browser](https://delta-bob.github.io/chatgpt-image-denoiser/)**. There's nothing to install, and your pictures stay on your computer.

It's about three times faster if you run it yourself. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```
git clone https://github.com/Delta-Bob/chatgpt-image-denoiser
cd chatgpt-image-denoiser
uv run denoise.py picture.png
```

This saves `picture-denoised.png` next to your picture. It takes about 20 seconds on a recent Mac.

If too much noise stays, add `--photo 0`. If detail got lost, add `--photo 1` or `--gentle`.

Use the original picture from GPT Image, not one that was already cleaned.

MIT licence. Not connected to OpenAI.
