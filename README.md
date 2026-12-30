# GPT Image denoiser

Takes the blotchy noise out of pictures made with GPT Image, and keeps the detail: freckles, lashes, stitches, printed dots and single hairs.

GPT Image often leaves uneven, smudgy patches in areas that should be smooth, such as skin, sky and hair. Ordinary noise removers blur the fine detail away along with them. This one looks for the detail first and puts back whatever the cleaning lost.

## Use it

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```
git clone https://github.com/Delta-Bob/gpt-image-denoiser
cd gpt-image-denoiser
uv run denoise.py picture.png
```

This saves `picture-denoised.png` next to your picture. The original is never changed.

It decides by itself whether a picture is a drawing or a photo. If it guesses wrong, add `--photo 1` (photo) or `--photo 0` (drawing). `-o name.png` chooses another name for the result.

## What to expect

- **Drawings and anime:** blotches in skin, sky and other flat colour mostly go away.
- **Hair:** the blotches get weaker but don't disappear. Going further damages single strands.
- **Knitting and other busy texture:** mostly left as it is.
- **Photos:** only cleaned gently, so skin keeps its pores. Some blotches stay.

It was tuned on a small set of pictures, mostly anime-style portraits, so other kinds may come out less well.

It takes about 10 to 30 seconds per picture, needs about 1 GB of memory and no graphics card. Tested on macOS and Linux; Windows is untested.

## Privacy

Your pictures stay on your computer. The first run downloads the Python packages and a 16 MB model that finds hair.

## Credits

Hair is found with Google's [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter) selfie segmenter (Apache 2.0). The model isn't part of this repository; it is downloaded from Google.

MIT licence. Not made by or connected to OpenAI.
