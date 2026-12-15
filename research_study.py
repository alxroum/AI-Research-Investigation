"""Compare common-only caption training with common-plus-WHOOPS training."""

import argparse
import json
import math
import random
from datetime import datetime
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


CASE_CONFIG = {
    "whoops-common": ("common_only", "whoops", "WHOOPS"),
    "common-common": ("common_only", "flickr8k", "Flickr8k"),
    "whoops-combined": ("common_plus_whoops", "whoops", "WHOOPS"),
}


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
        "--action",
        choices=("all", "train", "evaluate"),
        default="evaluate",
        help=(
            "Train once, evaluate saved checkpoints (default), or run both "
            "phases."
        ),
    )
    parser.add_argument(
        "--case",
        choices=("all", *CASE_CONFIG),
        default="all",
        help="Evaluation case to run when --action is evaluate or all.",
    )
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
    if "source_index" in dataset.column_names:
        dataset = dataset.remove_columns("source_index")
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


def new_run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def save_study_config(
    output_dir: Path,
    common_splits,
    whoops_splits,
    common_dataset_size: int,
    whoops_dataset_size: int,
    seed: int,
    run_id: str,
) -> dict:
    config = {
        "format_version": 1,
        "run_id": run_id,
        "seed": seed,
        "dataset_sizes": {
            "flickr8k": common_dataset_size,
            "whoops": whoops_dataset_size,
        },
        "selection_sizes": {
            "flickr8k": sum(len(rows) for rows in common_splits.values()),
            "whoops": sum(len(rows) for rows in whoops_splits.values()),
        },
        "test_indices": {
            "flickr8k": [
                int(index)
                for index in common_splits["test"]["source_index"]
            ],
            "whoops": [
                int(index)
                for index in whoops_splits["test"]["source_index"]
            ],
        },
        "checkpoints": {
            "common_only": str(
                Path("checkpoints") / run_id / "common_only.pt"
            ),
            "common_plus_whoops": str(
                Path("checkpoints") / run_id / "common_plus_whoops.pt"
            ),
        },
    }
    config_path = output_dir / "study_config.json"
    with config_path.open("w", encoding="utf-8") as config_file:
        json.dump(config, config_file, ensure_ascii=False, indent=2)
    return config


def migrate_existing_study_config(output_dir: Path) -> dict:
    legacy_files = {
        f"{model}_{dataset}_test.json"
        for model in ("common_only", "common_plus_whoops")
        for dataset in ("flickr8k", "whoops")
    }
    missing_files = [
        name for name in sorted(legacy_files)
        if not (output_dir / name).is_file()
    ]
    if missing_files:
        raise FileNotFoundError(
            "No saved study split metadata exists. Run with --action train "
            "once first. Existing checkpoints can be migrated automatically "
            "when the four prior test-result JSON files are present."
        )

    test_indices = {}
    for dataset_name in ("flickr8k", "whoops"):
        expected_indices = None
        for model_name in ("common_only", "common_plus_whoops"):
            result_path = output_dir / f"{model_name}_{dataset_name}_test.json"
            with result_path.open(encoding="utf-8") as result_file:
                results = json.load(result_file)
            indices = [int(result["image_index"]) for result in results]
            if not indices or len(indices) != len(set(indices)):
                raise ValueError(
                    f"Cannot migrate invalid test indices from {result_path}."
                )
            if expected_indices is not None and indices != expected_indices:
                raise ValueError(
                    "The saved model results do not use the same test split; "
                    "cannot safely migrate split metadata."
                )
            expected_indices = indices
        test_indices[dataset_name] = expected_indices

    config = {
        "format_version": 1,
        "run_id": "existing-checkpoints",
        "seed": None,
        "dataset_sizes": {"flickr8k": None, "whoops": None},
        "selection_sizes": {"flickr8k": None, "whoops": None},
        "test_indices": test_indices,
        "checkpoints": {
            "common_only": "common_only.pt",
            "common_plus_whoops": "common_plus_whoops.pt",
        },
        "migrated_from_existing_results": True,
    }
    config_path = output_dir / "study_config.json"
    with config_path.open("w", encoding="utf-8") as config_file:
        json.dump(config, config_file, ensure_ascii=False, indent=2)
    print(
        "Using the test-image indices recorded in existing result files to "
        "migrate the saved checkpoints."
    )
    return config


def load_study_config(output_dir: Path) -> dict:
    config_path = output_dir / "study_config.json"
    if not config_path.is_file():
        return migrate_existing_study_config(output_dir)
    with config_path.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    if config.get("format_version") != 1:
        raise ValueError(f"Unsupported study configuration: {config_path}")
    return config


def load_checkpoint(checkpoint_path: Path, device: torch.device):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found at {checkpoint_path}. "
            "Run with --action train first."
        )
    try:
        return torch.load(
            checkpoint_path, map_location=device, weights_only=True
        )
    except TypeError:
        return torch.load(checkpoint_path, map_location=device)


def make_model_from_checkpoint(checkpoint: dict, device: torch.device):
    vocabulary = checkpoint["vocabulary"]
    model = MultimodalRNN(
        vocab_size=len(vocabulary),
        visual_dim=checkpoint["visual_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        word_embed_dim=checkpoint["word_embed_dim"],
        pad_idx=vocabulary[checkpoint["pad_token"]],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def update_evaluation_summary(
    run_directory: Path,
    run_id: str,
    case_name: str,
    scores: Dict[str, float],
    result_files: Dict[str, str],
) -> dict:
    summary_path = run_directory / "summary.json"
    if summary_path.is_file():
        with summary_path.open(encoding="utf-8") as summary_file:
            summary = json.load(summary_file)
        if summary.get("run_id") != run_id:
            raise ValueError(
                f"Summary at {summary_path} belongs to another study run."
            )
    else:
        summary = {
            "run_id": run_id,
            "scores": {},
            "result_files": {},
        }

    summary["scores"][case_name] = scores
    summary["result_files"][case_name] = result_files
    whoops_common = summary["scores"].get("whoops-common")
    whoops_combined = summary["scores"].get("whoops-combined")
    if whoops_common is not None and whoops_combined is not None:
        summary["whoops_change"] = {
            metric: whoops_combined[metric] - whoops_common[metric]
            for metric in ("bleu_1", "bleu_4")
        }

    with summary_path.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, ensure_ascii=False, indent=2)
    return summary


def evaluate_cases(
    args: argparse.Namespace,
    device: torch.device,
    cases: Sequence[str],
) -> None:
    config = load_study_config(args.output_dir)
    dataset_names = {
        CASE_CONFIG[case_name][1] for case_name in cases
    }
    datasets = {}
    for dataset_name in dataset_names:
        if dataset_name == "flickr8k":
            dataset = load_dataset("jxie/flickr8k", split="train")
        else:
            dataset = load_whoops()

        expected_size = config["dataset_sizes"].get(dataset_name)
        if expected_size is not None and len(dataset) != expected_size:
            raise ValueError(
                f"{dataset_name} dataset has {len(dataset)} images, but the "
                f"saved study used {expected_size}; refusing to evaluate a "
                "different split."
            )
        test_indices = config["test_indices"].get(dataset_name)
        if not test_indices:
            raise ValueError(
                f"No saved test indices for {dataset_name} in study_config.json."
            )
        if min(test_indices) < 0 or max(test_indices) >= len(dataset):
            raise ValueError(
                f"Saved test indices for {dataset_name} do not fit the "
                "currently loaded dataset."
            )
        dataset = add_source_indices(dataset)
        datasets[dataset_name] = dataset.select(test_indices)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_directory = args.output_dir / "evaluations" / config["run_id"]
    run_directory.mkdir(parents=True, exist_ok=True)
    extractor = VGG16FeatureExtractor().to(device).eval()
    feature_cache = {}
    for dataset_name, rows in datasets.items():
        print(f"Extracting held-out {dataset_name} image features...")
        feature_cache[dataset_name] = extract_image_features(
            rows, extractor, device, args.image_batch_size
        )
    del extractor

    for case_name in cases:
        model_name, dataset_name, _ = CASE_CONFIG[case_name]
        checkpoint_relative_path = config.get("checkpoints", {}).get(model_name)
        if checkpoint_relative_path is None:
            checkpoint_relative_path = f"{model_name}.pt"
        checkpoint = load_checkpoint(
            args.output_dir / checkpoint_relative_path, device
        )
        model = make_model_from_checkpoint(checkpoint, device)
        results = generate_captions(
            model,
            feature_cache[dataset_name],
            datasets[dataset_name],
            checkpoint["vocabulary"],
            device,
            args.batch_size,
        )
        scores = corpus_bleu(results)
        result_files = write_results(case_name, results, run_directory)
        summary = update_evaluation_summary(
            run_directory,
            config["run_id"],
            case_name,
            scores,
            result_files,
        )
        print(
            f"{case_name}: BLEU-1={scores['bleu_1']:.4f}, "
            f"BLEU-4={scores['bleu_4']:.4f}"
        )
        change = summary.get("whoops_change")
        if case_name == "whoops-combined" and change is not None:
            print(
                "WHOOPS change vs common-only: "
                f"BLEU-1 {change['bleu_1']:+.4f}, "
                f"BLEU-4 {change['bleu_4']:+.4f}"
            )
        print(f"Predictions saved under {run_directory}")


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

    device = torch.device(
        "cuda" if args.device == "cuda" or (
            args.device == "auto" and torch.cuda.is_available()
        ) else "cpu"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.action == "evaluate":
        if args.max_common_images is not None or args.max_whoops_images is not None:
            raise ValueError(
                "Dataset limits are fixed by the saved study. Train a new "
                "study to use different image limits."
            )
        cases = tuple(CASE_CONFIG) if args.case == "all" else (args.case,)
        evaluate_cases(args, device, cases)
        return

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    common = load_dataset("jxie/flickr8k", split="train")
    common_dataset_size = len(common)
    if args.max_common_images is not None:
        common = common.select(
            range(min(args.max_common_images, len(common)))
        )
    whoops = load_whoops()
    whoops_dataset_size = len(whoops)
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
        + "/".join(
            str(len(common_splits[key]))
            for key in ("train", "validation", "test")
        )
    )
    print(
        "WHOOPS split (train/validation/test): "
        + "/".join(
            str(len(whoops_splits[key]))
            for key in ("train", "validation", "test")
        )
    )

    extractor = VGG16FeatureExtractor().to(device).eval()
    feature_splits = {}
    for dataset_name, splits in (
        ("Flickr8k", common_splits),
        ("WHOOPS", whoops_splits),
    ):
        for split_name in ("train", "validation"):
            rows = splits[split_name]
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
    run_id = new_run_id()
    checkpoint_directory = args.output_dir / "checkpoints" / run_id
    checkpoint_directory.mkdir(parents=True, exist_ok=True)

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
        checkpoint_directory / "common_only.pt",
    )

    torch.manual_seed(args.seed + 1)
    combined_initial_model = expand_model_vocabulary(
        common_model,
        combined_vocabulary,
        common_vocabulary,
        device,
    )
    _, combined_validation_loss = train_model(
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
        checkpoint_directory / "common_plus_whoops.pt",
        initial_model=combined_initial_model,
    )

    config = save_study_config(
        args.output_dir,
        common_splits,
        whoops_splits,
        common_dataset_size,
        whoops_dataset_size,
        args.seed,
        run_id,
    )
    config["model_selection_validation"] = {
        "common_only": {
            "dataset": "flickr8k",
            "loss": common_validation_loss,
        },
        "common_plus_whoops": {
            "dataset": "whoops",
            "loss": combined_validation_loss,
        },
    }
    with (args.output_dir / "study_config.json").open(
        "w", encoding="utf-8"
    ) as config_file:
        json.dump(config, config_file, ensure_ascii=False, indent=2)

    print(f"Training complete. Saved study metadata for run {run_id}.")
    print(
        "Common-only checkpoint: "
        f"{checkpoint_directory / 'common_only.pt'}"
    )
    print(
        "Combined checkpoint: "
        f"{checkpoint_directory / 'common_plus_whoops.pt'}"
    )
    if args.action == "all":
        cases = tuple(CASE_CONFIG) if args.case == "all" else (args.case,)
        evaluate_cases(args, device, cases)


if __name__ == "__main__":
    main()
