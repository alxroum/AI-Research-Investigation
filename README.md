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

## Compare training and test datasets

Train two independent captioners once, each using only its own dataset's
training split:

```powershell
python research_study.py --action train
```

Flickr8k is split 80/10/10 and WHOOPS 70/15/15 into train/validation/test.
Each model's vocabulary is built only from its training captions. Checkpoints
and exact held-out indices are saved, so these four commands evaluate without
training:

```powershell
python research_study.py --action evaluate --case common-common
python research_study.py --action evaluate --case whoops-whoops
python research_study.py --action evaluate --case common-whoops
python research_study.py --action evaluate --case whoops-common
```

The cases are train-common/test-common, train-WHOOPS/test-WHOOPS,
train-common/test-WHOOPS, and train-WHOOPS/test-common. The two models are
compared on the same held-out images for each test dataset. Once both cases for
a test dataset have been evaluated, the summary reports the metric deltas for
WHOOPS-trained versus common-trained. Each prediction gets an individual CIDEr
score in JSON and text output; the summary includes mean CIDEr and BLEU-1/BLEU-4.
CIDEr is designed for image-caption evaluation against multiple references;
higher indicates greater reference-caption agreement, not necessarily semantic
accuracy. Scores are on an approximately 0-to-10 scale. The implementation
lowercases and normalizes punctuation before scoring. CIDEr's IDF weights are
computed from the evaluation references, so compare models on the same held-out
split rather than comparing raw scores across Flickr8k and WHOOPS.
Evaluation loads the saved captioner and does not train it; it still runs frozen
VGG16 feature extraction and caption inference.

Check `research_results/evaluations/<run-id>/summary.json` for results. Each
case writes its own JSON and text predictions in that folder. To train and
evaluate all four cases together, use `--action all`. A smaller run for testing
the pipeline is:

```powershell
python research_study.py --action train --max-common-images 100 --max-whoops-images 100 --epochs 1
```

This comparison deliberately uses a portion of the dataset's provided test
split for training, as agreed for this study; the reserved WHOOPS test partition
is never used for training or model selection. To evaluate the saved study,
omit the image-limit options and use `--action evaluate` with a case.

`vizualizer.py` contains an optional image-and-caption viewer.
