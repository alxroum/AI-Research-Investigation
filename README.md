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

Train the two comparison checkpoints once:

```powershell
python research_study.py --action train
```

This trains a common-only captioner, then fine-tunes a copy using common plus
WHOOPS training data. Checkpoints and the exact held-out split indices are
saved, so the following evaluation commands do not train:

```powershell
python research_study.py --action evaluate --case whoops-common
python research_study.py --action evaluate --case common-common
python research_study.py --action evaluate --case whoops-combined
```

These are: common-trained model on WHOOPS; common-trained model on Flickr8k;
and combined-trained model on WHOOPS. The two WHOOPS cases use the same held-out
images. Once both have been evaluated, the summary reports their BLEU-1/BLEU-4
difference. These scores indicate n-gram overlap with references, not necessarily
semantic accuracy. Evaluation loads the saved captioner and does not train it;
it still runs frozen VGG16 feature extraction and caption inference.

The script uses Flickr8k 80/10/10 and WHOOPS 70/15/15 splits. The existing
checkpoints can be evaluated too: if no split metadata exists, the script adopts
the test image indices recorded in the existing result JSON files.

Check `research_results/evaluations/<run-id>/summary.json` for results. Each
case writes its own JSON and text predictions in that folder. To train and
evaluate all cases together, use `--action all`. A smaller run for testing the
pipeline is:

```powershell
python research_study.py --action train --max-common-images 100 --max-whoops-images 100 --epochs 1
```

This comparison deliberately uses a portion of the dataset's provided test
split for training, as agreed for this study; the reserved WHOOPS test partition
is never used for training or model selection. To evaluate the saved study,
omit the image-limit options and use `--action evaluate` with a case.

`vizualizer.py` contains an optional image-and-caption viewer.
