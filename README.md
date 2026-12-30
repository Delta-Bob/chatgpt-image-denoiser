# GPT Image denoiser

Removes the noise from pictures made with GPT Image and keeps the detail.

It works on any subject, because it doesn't look at what is in the picture. It relies on how noise differs from drawing:

- **Noise is weak.** Mostly only small differences are evened out. Where many lines run the same way, noise is easier to tell apart, so it cleans harder there.
- **Noise is random.** A line, an edge or a brush stroke keeps its shade along its length, while noise comes and goes. So the picture is evened out along its own lines, not across them.
- **Lost detail comes back.** The result is compared with the original, and faint lines, small dots and printed dot patterns that were lost are put back.

It is all image math, without AI, so nothing is redrawn or made up.

## Use it

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```
git clone https://github.com/Delta-Bob/gpt-image-denoiser
cd gpt-image-denoiser
uv run denoise.py picture.png
```

This saves `picture-denoised.png` next to your picture. The original is never changed.

| Option | What it does |
| --- | --- |
| `--photo 0` | cleans more; for drawings and flat colour |
| `--photo 1` | cleans gently; for photos and fine texture |
| `--gentle` | cleans less along lines, if soft detail got lost there |
| `-o name.png` | chooses the name of the result |
| `--overwrite` | replaces a result that is already there |

Without `--photo` it decides by itself. Very detailed drawings are sometimes cleaned gently, like photos; add `--photo 0` if too much noise stays.

## What to expect

- Smooth areas and flat colour improve the most.
- Some noise stays where lines are close together, because removing more would cost detail.
- Very faint texture and soft changes of tint can be evened out along with the noise, most of all between steady lines, such as worn paint on a ribbed metal shutter. `--gentle` keeps more of it.
- Use it on the picture as it came from GPT Image. Cleaning one twice only softens it.
- It is made for GPT Image's noise. Pictures from other generators don't need it.

It takes about 20 seconds per picture on a recent Mac, up to two minutes on a small or busy computer, and needs about 1 GB of memory, but no graphics card. Tested on macOS and Linux; Windows is untested.

Your pictures stay on your computer. The first run only downloads the Python packages.

MIT licence. Not made by or connected to OpenAI.
