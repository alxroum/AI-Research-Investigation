"""Compare common-only caption training with common-plus-WHOOPS training."""

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from datasets import concatenate_datasets, load_dataset
from torch import Tensor
from torch.utils.data import DataLoader

from experiment import decode_caption
from main import (
    BOS_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    UNK_TOKEN,
    CaptionDataset,
    build_vocabulary,
    captions_for,
    collate_captions,
    extract_image_features,
    run_epoch,
    tokenize,
)
from model import MultimodalRNN, VGG16FeatureExtractor
from uncommon_data import load_whoops


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare a common-image captioner with one fine-tuned on "
            "common and WHOOPS training splits."
        )
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-common-images", type=int, default=None)
    parser.add_argument("--max-whoops-images", type=int, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent / "research_results",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    return parser.parse_args()


def add_source_indices(dataset):
    return dataset.add_column("source_index", list(range(len(dataset))))


def deterministic_split(
    dataset,
    train_fraction: float,
    validation_fraction: float,
    seed: int,
):
    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)
    train_count = round(len(indices) * train_fraction)
    validation_count = round(len(indices) * validation_fraction)
    test_count = len(indices) - train_count - validation_count
    if min(train_count, validation_count, test_count) < 1:
        raise ValueError("Each split must contain at least one image.")
    train_end = train_count
    validation_end = train_end + validation_count
    return {
        "train": dataset.select(indices[:train_end]),
        "validation": dataset.select(indices[train_end:validation_end]),
        "test": dataset.select(indices[validation_end:]),
    }


def split_common_images(dataset, seed: int):
    return deterministic_split(dataset, 0.8, 0.1, seed)


def split_whoops_images(dataset, seed: int):
    return deterministic_split(dataset, 0.7, 0.15, seed)


def extend_vocabulary(
    common_vocabulary: Dict[str, int],
    whoops_training_rows: Sequence[dict],
    min_frequency: int = 2,
) -> Dict[str, int]:
    vocabulary = dict(common_vocabulary)
    counts = Counter(
        token
        for row in whoops_training_rows
        for caption in captions_for(row)
        for token in tokenize(caption)
    )
    for token, count in counts.most_common():
        if count < min_frequency:
            break
        if token not in vocabulary:
            vocabulary[token] = len(vocabulary)
    return vocabulary


def expand_model_vocabulary(
    model: MultimodalRNN,
    vocabulary: Dict[str, int],
    old_vocabulary: Dict[str, int],
    device: torch.device,
) -> MultimodalRNN:
    if any(vocabulary.get(token) != index for token, index in old_vocabulary.items()):
        raise ValueError("The expanded vocabulary must preserve existing indices.")

    expanded_model = MultimodalRNN(
        vocab_size=len(vocabulary),
        visual_dim=model.visual_dim,
        hidden_dim=model.hidden_dim,
        word_embed_dim=model.embedding.embedding_dim,
        pad_idx=model.pad_idx,
    ).to(device)
    old_state = model.state_dict()
    expanded_state = expanded_model.state_dict()
    vocabulary_parameters = {
        "embedding.weight",
        "output_projection.weight",
        "output_projection.bias",
    }
    with torch.no_grad():
        for name, old_parameter in old_state.items():
            if name in vocabulary_parameters:
                expanded_state[name][: old_parameter.size(0)].copy_(old_parameter)
            else:
                expanded_state[name].copy_(old_parameter)
    expanded_model.load_state_dict(expanded_state)
    return expanded_model


def create_loader(
    rows,
    image_features: Tensor,
    vocabulary: Dict[str, int],
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    pad_index = vocabulary[PAD_TOKEN]
    caption_data = CaptionDataset(image_features, rows, vocabulary)
    return DataLoader(
        caption_data,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda batch: collate_captions(batch, pad_index),
    )


def train_model(
    name: str,
    train_rows,
    train_features: Tensor,
    validation_rows,
    validation_features: Tensor,
    vocabulary: Dict[str, int],
    device: torch.device,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    checkpoint_path: Path,
    initial_model: Optional[MultimodalRNN] = None,
) -> Tuple[MultimodalRNN, float]:
    pad_index = vocabulary[PAD_TOKEN]
    train_loader = create_loader(
        train_rows, train_features, vocabulary, batch_size, shuffle=True
    )
    validation_loader = create_loader(
        validation_rows, validation_features, vocabulary, batch_size, shuffle=False
    )
    model = (
        initial_model
        if initial_model is not None
        else MultimodalRNN(len(vocabulary), pad_idx=pad_index).to(device)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_validation_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(
            model, train_loader, device, pad_index, optimizer=optimizer
        )
        validation_loss = run_epoch(
            model, validation_loader, device, pad_index
        )
        print(
            f"{name} epoch {epoch}/{epochs}: "
            f"train loss {train_loss:.4f}, validation loss {validation_loss:.4f}"
        )
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            torch.save(
                {
                    "model_state_dict": best_state,
                    "vocabulary": vocabulary,
                    "pad_token": PAD_TOKEN,
                    "unknown_token": UNK_TOKEN,
                    "start_token": BOS_TOKEN,
                    "end_token": EOS_TOKEN,
                    "visual_dim": model.visual_dim,
                    "hidden_dim": model.hidden_dim,
                    "word_embed_dim": model.embedding.embedding_dim,
                    "dataset": name,
                    "best_validation_loss": best_validation_loss,
                },
                checkpoint_path,
            )

    if best_state is None:
        raise RuntimeError(f"{name} training produced no validation checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    return model, best_validation_loss


@torch.inference_mode()
def generate_captions(
    model: MultimodalRNN,
    image_features: Tensor,
    rows,
    vocabulary: Dict[str, int],
    device: torch.device,
    batch_size: int,
) -> List[dict]:
    index_to_token = {index: token for token, index in vocabulary.items()}
    pad_index = vocabulary[PAD_TOKEN]
    start_index = vocabulary[BOS_TOKEN]
    end_index = vocabulary[EOS_TOKEN]
    results = []
    model.eval()
    for start in range(0, len(rows), batch_size):
        stop = min(start + batch_size, len(rows))
        generated = model.greedy_decode(
            image_features[start:stop].to(device),
            start_index,
            end_index,
            max_length=30,
        )
        for offset, token_ids in enumerate(generated):
            row = rows[start + offset]
            results.append(
                {
                    "image_index": int(row["source_index"]),
                    "prediction": decode_caption(
                        token_ids,
                        index_to_token,
                        start_index,
                        end_index,
                        pad_index,
                    ),
                    "references": captions_for(row),
                }
            )
    return results


def corpus_bleu(results: Sequence[dict]) -> Dict[str, float]:
    if not results:
        raise ValueError("Cannot score an empty evaluation set.")
    clipped_matches = [0] * 4
    possible_matches = [0] * 4
    candidate_length = 0
    reference_length = 0

    for result in results:
        candidate = tokenize(result["prediction"])
        references = [tokenize(text) for text in result["references"]]
        if not references:
            raise ValueError("Every evaluation image must have a reference caption.")
        candidate_length += len(candidate)
        reference_lengths = [len(reference) for reference in references]
        reference_length += min(
            reference_lengths,
            key=lambda length: (abs(length - len(candidate)), length),
        )
        candidate_counts = [
            Counter(
                tuple(candidate[index : index + order])
                for index in range(len(candidate) - order + 1)
            )
            for order in range(1, 5)
        ]
        reference_counts = []
        for order in range(1, 5):
            max_counts = Counter()
            for reference in references:
                counts = Counter(
                    tuple(reference[index : index + order])
                    for index in range(len(reference) - order + 1)
                )
                for ngram, count in counts.items():
                    max_counts[ngram] = max(max_counts[ngram], count)
            reference_counts.append(max_counts)
        for order_index in range(4):
            clipped_matches[order_index] += sum(
                min(count, reference_counts[order_index][ngram])
                for ngram, count in candidate_counts[order_index].items()
            )
            possible_matches[order_index] += sum(
                candidate_counts[order_index].values()
            )

    if candidate_length == 0:
        return {"bleu_1": 0.0, "bleu_4": 0.0}
    brevity_penalty = (
        1.0
        if candidate_length > reference_length
        else math.exp(1.0 - reference_length / candidate_length)
    )
    precisions = [
        (matches + 1) / (possible + 1) if possible else 0.0
        for matches, possible in zip(clipped_matches, possible_matches)
    ]
    return {
        "bleu_1": brevity_penalty * precisions[0],
        "bleu_4": (
            brevity_penalty
            * math.exp(sum(math.log(precision) for precision in precisions) / 4)
            if all(precisions)
            else 0.0
        ),
    }


def write_results(
    name: str,
    results: List[dict],
    output_dir: Path,
) -> Dict[str, str]:
    json_path = output_dir / f"{name}.json"
    text_path = output_dir / f"{name}.txt"
    with json_path.open("w", encoding="utf-8") as result_file:
        json.dump(results, result_file, ensure_ascii=False, indent=2)
    with text_path.open("w", encoding="utf-8") as result_file:
        for result in results:
            result_file.write(f"Image {result['image_index']}\n")
            result_file.write(
                f"Model: {' '.join(result['prediction'].split())}\n"
            )
            for index, reference in enumerate(result["references"], start=1):
                result_file.write(
                    f"Reference {index}: {' '.join(reference.split())}\n"
                )
            result_file.write("\n")
    return {"json": str(json_path), "text": str(text_path)}


def main() -> None:
    args = parse_args()
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.image_batch_size < 1
        or args.learning_rate <= 0
    ):
        raise ValueError("Epoch and batch sizes and learning rate must be positive.")
    if args.max_common_images is not None and args.max_common_images < 10:
        raise ValueError("--max-common-images must be at least 10.")
    if args.max_whoops_images is not None and args.max_whoops_images < 10:
        raise ValueError("--max-whoops-images must be at least 10.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(
        "cuda" if args.device == "cuda" or (
            args.device == "auto" and torch.cuda.is_available()
        ) else "cpu"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    common = load_dataset("jxie/flickr8k", split="train")
    if args.max_common_images is not None:
        common = common.select(
            range(min(args.max_common_images, len(common)))
        )
    whoops = load_whoops()
    if args.max_whoops_images is not None:
        whoops = whoops.select(
            range(min(args.max_whoops_images, len(whoops)))
        )
    common = add_source_indices(common)
    whoops = add_source_indices(whoops)

    common_splits = split_common_images(common, args.seed)
    whoops_splits = split_whoops_images(whoops, args.seed)
    print(
        "Flickr8k split (train/validation/test): "
        + "/".join(str(len(common_splits[key])) for key in ("train", "validation", "test"))
    )
    print(
        "WHOOPS split (train/validation/test): "
        + "/".join(str(len(whoops_splits[key])) for key in ("train", "validation", "test"))
    )

    extractor = VGG16FeatureExtractor().to(device).eval()
    feature_splits = {}
    for dataset_name, splits in (
        ("Flickr8k", common_splits),
        ("WHOOPS", whoops_splits),
    ):
        for split_name, rows in splits.items():
            print(f"Extracting {dataset_name} {split_name} image features...")
            feature_splits[(dataset_name, split_name)] = extract_image_features(
                rows, extractor, device, args.image_batch_size
            )
    del extractor

    common_train = common_splits["train"]
    whoops_train = whoops_splits["train"]
    common_vocabulary = build_vocabulary(common_train)
    combined_vocabulary = extend_vocabulary(common_vocabulary, whoops_train)
    combined_train_rows = concatenate_datasets([common_train, whoops_train])
    combined_train_features = torch.cat(
        [
            feature_splits[("Flickr8k", "train")],
            feature_splits[("WHOOPS", "train")],
        ]
    )

    common_model, common_validation_loss = train_model(
        "common_only",
        common_train,
        feature_splits[("Flickr8k", "train")],
        common_splits["validation"],
        feature_splits[("Flickr8k", "validation")],
        common_vocabulary,
        device,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        args.output_dir / "common_only.pt",
    )

    torch.manual_seed(args.seed + 1)
    combined_initial_model = expand_model_vocabulary(
        common_model,
        combined_vocabulary,
        common_vocabulary,
        device,
    )
    combined_model, combined_validation_loss = train_model(
        "common_plus_whoops",
        combined_train_rows,
        combined_train_features,
        whoops_splits["validation"],
        feature_splits[("WHOOPS", "validation")],
        combined_vocabulary,
        device,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        args.output_dir / "common_plus_whoops.pt",
        initial_model=combined_initial_model,
    )

    summary = {
        "seed": args.seed,
        "split_sizes": {
            "flickr8k": {
                key: len(rows) for key, rows in common_splits.items()
            },
            "whoops": {
                key: len(rows) for key, rows in whoops_splits.items()
            },
        },
        "split_image_indices": {
            "flickr8k": {
                key: [int(index) for index in rows["source_index"]]
                for key, rows in common_splits.items()
            },
            "whoops": {
                key: [int(index) for index in rows["source_index"]]
                for key, rows in whoops_splits.items()
            },
        },
        "validation_loss": {
            "common_only": common_validation_loss,
            "common_plus_whoops": combined_validation_loss,
        },
        "scores": {},
        "result_files": {},
    }
    for model_name, model, vocabulary in (
        ("common_only", common_model, common_vocabulary),
        ("common_plus_whoops", combined_model, combined_vocabulary),
    ):
        for dataset_name, split_name in (
            ("flickr8k", "Flickr8k"),
            ("whoops", "WHOOPS"),
        ):
            results = generate_captions(
                model,
                feature_splits[(split_name, "test")],
                (common_splits if dataset_name == "flickr8k" else whoops_splits)[
                    "test"
                ],
                vocabulary,
                device,
                args.batch_size,
            )
            result_name = f"{model_name}_{dataset_name}_test"
            summary["scores"][result_name] = corpus_bleu(results)
            summary["result_files"][result_name] = write_results(
                result_name, results, args.output_dir
            )

    baseline_whoops = summary["scores"]["common_only_whoops_test"]
    combined_whoops = summary["scores"]["common_plus_whoops_test"]
    summary["whoops_change"] = {
        metric: combined_whoops[metric] - baseline_whoops[metric]
        for metric in ("bleu_1", "bleu_4")
    }
    summary_path = args.output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, ensure_ascii=False, indent=2)

    print("\nHeld-out test scores (corpus BLEU; higher is better):")
    for result_name, scores in summary["scores"].items():
        print(
            f"{result_name}: BLEU-1={scores['bleu_1']:.4f}, "
            f"BLEU-4={scores['bleu_4']:.4f}"
        )
    print(
        "WHOOPS change after common+WHOOPS training: "
        f"BLEU-1 {summary['whoops_change']['bleu_1']:+.4f}, "
        f"BLEU-4 {summary['whoops_change']['bleu_4']:+.4f}"
    )
    print(f"Detailed scores and file paths: {summary_path}")


if __name__ == "__main__":
    main()
