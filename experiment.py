"""Generate captions for the WHOOPS unusual-image test set."""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

import torch
from uncommon_data import load_whoops
from model import MultimodalRNN, VGG16FeatureExtractor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a Flickr8k-trained captioner on WHOOPS images."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(__file__).parent / "checkpoints" / "flickr8k_captioner.pt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "experiment_results.json",
    )
    parser.add_argument(
        "--text-output",
        type=Path,
        default=Path(__file__).parent / "experiment_results.txt",
        help="Human-readable predictions and WHOOPS reference captions.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=16,
        help="Number of images to test; use 0 for the complete WHOOPS test set.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    display_group = parser.add_mutually_exclusive_group()
    display_group.add_argument(
        "--show",
        action="store_true",
        help="Browse images and captions after generating results.",
    )
    display_group.add_argument(
        "--show-existing",
        action="store_true",
        help="Browse WHOOPS images using captions from the saved text report.",
    )
    return parser.parse_args()


def reference_captions(row: dict) -> List[str]:
    columns = sorted(
        (key for key in row if re.fullmatch(r"caption_\d+", key)),
        key=lambda key: int(key.rsplit("_", 1)[1]),
    )
    return [
        str(row[key])
        for key in columns
        if row[key] is not None and str(row[key]).strip()
    ]


def decode_caption(
    token_ids: torch.Tensor,
    index_to_token: Dict[int, str],
    start_index: int,
    end_index: int,
    pad_index: int,
) -> str:
    words = []
    for token_id in token_ids.tolist():
        if token_id == end_index:
            break
        if token_id in (start_index, pad_index):
            continue
        words.append(index_to_token.get(token_id, "<unk>"))
    caption = " ".join(words)
    return re.sub(r"\s+([,.!?;:])", r"\1", caption)


def write_text_results(results: List[dict], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as result_file:
        for result in results:
            result_file.write(f"WHOOPS image {result['image_index']}\n")
            prediction = " ".join(result["prediction"].split())
            result_file.write(f"Model: {prediction}\n")
            for index, reference in enumerate(result["references"], start=1):
                reference = " ".join(reference.split())
                result_file.write(f"Reference {index}: {reference}\n")
            result_file.write("\n")


def read_text_results(input_path: Path) -> List[dict]:
    results = []
    current = None
    with input_path.open(encoding="utf-8") as result_file:
        for line_number, raw_line in enumerate(result_file, start=1):
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            image_match = re.fullmatch(r"WHOOPS image (\d+)", line)
            if image_match:
                if current is not None:
                    results.append(current)
                current = {
                    "image_index": int(image_match.group(1)),
                    "prediction": None,
                    "references": [],
                }
                continue
            if current is None:
                raise ValueError(
                    f"Expected an image header at line {line_number}."
                )
            if line.startswith("Model: "):
                if current["prediction"] is not None:
                    raise ValueError(
                        f"Duplicate model caption at line {line_number}."
                    )
                current["prediction"] = line[len("Model: "):]
                continue
            reference_match = re.fullmatch(r"Reference (\d+): (.*)", line)
            if reference_match:
                expected_index = len(current["references"]) + 1
                if int(reference_match.group(1)) != expected_index:
                    raise ValueError(
                        f"Unexpected reference number at line {line_number}."
                    )
                current["references"].append(reference_match.group(2))
                continue
            raise ValueError(f"Unrecognized report line {line_number}.")

    if current is not None:
        results.append(current)
    if any(result["prediction"] is None for result in results):
        raise ValueError("Each image entry must include a model caption.")
    image_indices = [result["image_index"] for result in results]
    if len(image_indices) != len(set(image_indices)):
        raise ValueError("The text report contains duplicate image indices.")
    return results


class CaptionedWhoopsResults:
    def __init__(self, dataset, results: List[dict]) -> None:
        self.dataset = dataset
        self.results = results
        for result in results:
            image_index = result["image_index"]
            if image_index < 0 or image_index >= len(dataset):
                raise ValueError(
                    f"WHOOPS image index {image_index} is outside the dataset."
                )

    def __len__(self) -> int:
        return len(self.results)

    def __getitem__(self, index: int) -> dict:
        result = self.results[index]
        display_row = {
            "image": self.dataset[result["image_index"]]["image"],
            "caption_0": f"Model: {result['prediction']}",
        }
        for reference_index, reference in enumerate(
            result["references"], start=1
        ):
            display_row[f"caption_{reference_index}"] = (
                f"Reference {reference_index}: {reference}"
            )
        return display_row


def show_results(results: List[dict], dataset) -> None:
    if not results:
        raise ValueError("No experiment results are available to display.")
    from vizualizer import Visualizer

    display_data = CaptionedWhoopsResults(dataset, results)
    Visualizer(True, display_data, 1, 1).display()


def main() -> None:
    args = parse_args()
    if args.limit < 0 or args.batch_size < 1:
        raise ValueError("--limit must be nonnegative and --batch-size positive.")
    if args.output.resolve() == args.text_output.resolve():
        raise ValueError("JSON and text results must use different output paths.")
    if args.show_existing:
        if not args.text_output.is_file():
            raise FileNotFoundError(
                f"Text report not found at {args.text_output}."
            )
        show_results(read_text_results(args.text_output), load_whoops())
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    device = torch.device(
        "cuda" if args.device == "cuda" or (
            args.device == "auto" and torch.cuda.is_available()
        ) else "cpu"
    )
    if not args.checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found at {args.checkpoint}. Run main.py first."
        )

    try:
        checkpoint = torch.load(
            args.checkpoint, map_location="cpu", weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(args.checkpoint, map_location="cpu")

    vocabulary = checkpoint["vocabulary"]
    token_to_index = vocabulary
    index_to_token = {index: token for token, index in vocabulary.items()}
    pad_index = token_to_index[checkpoint["pad_token"]]
    start_index = token_to_index[checkpoint["start_token"]]
    end_index = token_to_index[checkpoint["end_token"]]

    model = MultimodalRNN(
        vocab_size=len(vocabulary),
        visual_dim=checkpoint["visual_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        word_embed_dim=checkpoint["word_embed_dim"],
        pad_idx=pad_index,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    extractor = VGG16FeatureExtractor().to(device).eval()
    dataset = load_whoops()
    count = len(dataset) if args.limit == 0 else min(args.limit, len(dataset))
    if count == 0:
        raise ValueError("The WHOOPS test split contains no images.")

    results = []
    with torch.inference_mode():
        for start in range(0, count, args.batch_size):
            stop = min(start + args.batch_size, count)
            rows = [dataset[index] for index in range(start, stop)]
            images = torch.stack(
                [
                    extractor.image_transform(row["image"].convert("RGB"))
                    for row in rows
                ]
            ).to(device)
            visual_features = extractor(images)
            generated = model.greedy_decode(
                visual_features,
                start_index,
                end_index,
                max_length=30,
            )
            for offset, row in enumerate(rows):
                references = reference_captions(row)
                prediction = decode_caption(
                    generated[offset],
                    index_to_token,
                    start_index,
                    end_index,
                    pad_index,
                )
                results.append(
                    {
                        "image_index": start + offset,
                        "prediction": prediction,
                        "references": references,
                    }
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.text_output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as result_file:
        json.dump(results, result_file, ensure_ascii=False, indent=2)
    write_text_results(results, args.text_output)

    print(f"Generated captions for {len(results)} WHOOPS images.")
    print(f"Structured results: {args.output}")
    print(f"Text report: {args.text_output}")
    for result in results:
        print(f"\nImage {result['image_index']}: {result['prediction']}")
        for reference in result["references"]:
            print(f"  Reference: {reference}")
    if args.show:
        show_results(results, dataset)


if __name__ == "__main__":
    main()
