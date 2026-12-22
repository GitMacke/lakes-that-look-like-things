# Lakes that look like things

Which real lake looks most like a duck? Or a cat, a guitar, a dragon? This project compares 494,469 real lakes with the 345 classes of Google's [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) dataset and shows the ten best lakes for each, with links to Google Maps satellite view.

![The top duck lakes](docs/preview.png)

**[Browse all 345 shapes](https://gitmacke.github.io/lakes-that-look-like-things/)**, or open `docs/index.html` locally. No server or build step is needed.

Inspired by [this video](https://www.youtube.com/watch?v=YMRlpJbKiKU) about searching the world's lakes for the most duck-like one.

## How it works

1. **Lakes.** HydroLAKES has 1.43 million lake outlines. Many are only a handful of corners or a pixel staircase, so lakes whose outline holds too little real detail are dropped, leaving 494,469.
2. **Silhouettes.** A lake has no eyes or whiskers, only an outer shape. So each of 3.45 million doodles (10,000 per class) is filled in to a solid silhouette, and lakes are drawn the same way.
3. **Classifier.** A ConvNeXt-Nano pretrained on ImageNet is fine-tuned on the doodle silhouettes. It reaches 60% top-1 and 85% top-5 accuracy over 345 classes on held-out doodles. It never sees a lake in training.
4. **Search.** Every lake is scored at 16 rotations. Lakes are never mirrored, since a mirrored lake is not what is on the map.
5. **Stress test.** The best 200 lakes per class are scored again under 24 small random distortions and ranked by the average, so one lucky angle cannot win.
6. **Second opinion.** The best 60 per class are also scored by CLIP. The final order is `network log-probability + 0.25 * CLIP log-probability`.

## Limitations

- "Match" on the page is the classifier's confidence compared with the other 344 classes, not a measure of likeness.
- Plain shapes such as square, circle and donut score low, because many classes share the same outline.
- Small lakes dominate, and many are in Canada, which supplies most of the lakes that pass the detail filter.
- The CLIP weight and the detail thresholds were chosen by looking at results, not tuned on labelled lakes.

## Run it yourself

You need [uv](https://docs.astral.sh/uv/), an NVIDIA GPU and about 8 GB of free disk space. On an RTX 4070 Ti SUPER with 8 CPU cores the whole thing takes under an hour, mostly training and scoring.

```sh
uv sync
uv run python pipeline/download.py     # Quick, Draw! sample and HydroLAKES
uv run python pipeline/prep_lakes.py   # filter lakes by outline detail
uv run python pipeline/masks.py        # draw every silhouette once
uv run python pipeline/train.py        # fine-tune the classifier
uv run python pipeline/score.py        # rank lakes for every class
uv run python pipeline/build_page.py   # write docs/data.js
```

## Data and credits

- **HydroLAKES** v1.0, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), from [hydrosheds.org](https://www.hydrosheds.org/products/hydrolakes). Outlines in `docs/data.js` are rotated, rescaled and simplified. Messager, M.L., Lehner, B., Grill, G., Nedeva, I., Schmitt, O. (2016): Estimating the volume and age of water stored in global lakes using a geo-statistical approach. *Nature Communications*, 13603. [doi:10.1038/ncomms13603](https://doi.org/10.1038/ncomms13603)
- **Quick, Draw!** dataset by Google, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Models: [timm](https://github.com/huggingface/pytorch-image-models) (`convnext_nano.in12k_ft_in1k`) and [OpenCLIP](https://github.com/mlfoundations/open_clip) (`ViT-B-16`, `datacomp_xl_s13b_b90k`).
- The code was written with [Claude Code](https://claude.com/claude-code).

## License

The code is under the [MIT License](LICENSE). The lake outlines and doodles in `docs/data.js` stay under CC BY 4.0, as credited above.
