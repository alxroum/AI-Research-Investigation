# AI-Research-Investigation
COSC 461/561 Project 2: AI Research Investigation

## Setup

Install the packages listed in `requirements.txt` in your Python environment:

```powershell
python -m pip install -r requirements.txt
```

The first run downloads the Flickr8k dataset and pretrained VGG16 ImageNet weights.

## Train on common images

Run:

```powershell
python main.py
```

Training and validation use only the `jxie/flickr8k` common-image dataset. WHOOPS
is not loaded by the training script. The best validation checkpoint is saved to
`checkpoints/flickr8k_captioner.pt`.

Use `--max-images 100` for a small smoke run, or adjust `--epochs`, `--batch-size`,
and `--device` as needed.

## Test on unusual images

After training, run:

```powershell
python experiment.py
```

This generates captions for 16 images from the WHOOPS test split and prints each
prediction beside its human reference captions. The structured results are
saved to `experiment_results.json`, and a readable prediction/reference report
is saved to `experiment_results.txt`. Use `--limit 0` to run the complete WHOOPS
test split, or pass `--checkpoint`, `--output`, `--text-output`, and `--device`
to change the paths or execution device. Add `--show` to browse each tested
image with the model description and all provided references in the visualizer.
Use `python experiment.py --show-existing` to display captions from the saved
text report against WHOOPS without running the model again.

## Compare training strategies

Run the controlled comparison:

```powershell
python research_study.py
```

This trains a common-only model, then fine-tunes a copy on common training data
plus WHOOPS training data. Flickr8k is split 80/10/10; the current 500-image
WHOOPS split is partitioned 70/15/15 into training, validation, and held-out
test images. The two models are scored on the same held-out Flickr8k and WHOOPS
images using corpus BLEU-1 and BLEU-4. Positive WHOOPS score differences indicate
better n-gram overlap with the held-out reference captions, not necessarily
better semantic quality.

Check `research_results/summary.json` for scores and deltas. Model checkpoints
and per-image JSON/text predictions are saved in `research_results/`. A smaller
run for testing the pipeline is:

```powershell
python research_study.py --max-common-images 100 --max-whoops-images 100 --epochs 1
```

This comparison deliberately uses a portion of the dataset's provided test
split for training, as agreed for this study; the reserved WHOOPS test partition
is never used for training or model selection.

`vizualizer.py` contains an optional image-and-caption viewer.
