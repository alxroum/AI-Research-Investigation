"""Train the image-captioning model using Flickr8k (common images) only."""

import argparse
import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from datasets import load_dataset
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from model import MultimodalRNN, VGG16FeatureExtractor, clip_gradients


PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]
CAPTION_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def caption_columns(row: dict) -> List[str]:
    return sorted(
        (key for key in row if re.fullmatch(r"caption_\d+", key)),
        key=lambda key: int(key.rsplit("_", 1)[1]),
    )


def captions_for(row: dict) -> List[str]:
    return [
        str(row[key])
        for key in caption_columns(row)
        if row[key] is not None and str(row[key]).strip()
    ]


def tokenize(caption: str) -> List[str]:
    return CAPTION_PATTERN.findall(caption.lower())


def build_vocabulary(rows: Sequence[dict], min_frequency: int = 2) -> Dict[str, int]:
    counts = Counter(
        token
        for row in rows
        for caption in captions_for(row)
        for token in tokenize(caption)
    )
    vocabulary = {token: index for index, token in enumerate(SPECIAL_TOKENS)}
    for token, count in counts.most_common():
        if count < min_frequency:
            break
        if token not in vocabulary:
            vocabulary[token] = len(vocabulary)
    return vocabulary


class CaptionDataset(Dataset):
    def __init__(
        self,
        image_features: Tensor,
        rows: Sequence[dict],
        vocabulary: Dict[str, int],
    ) -> None:
        self.image_features = image_features
        self.examples: List[Tuple[int, List[int]]] = []
        unknown_index = vocabulary[UNK_TOKEN]
        for image_index, row in enumerate(rows):
            for caption in captions_for(row):
                token_ids = [
                    vocabulary.get(token, unknown_index)
                    for token in tokenize(caption)
                ]
                self.examples.append(
                    (
                        image_index,
                        [
                            vocabulary[BOS_TOKEN],
                            *token_ids,
                            vocabulary[EOS_TOKEN],
                        ],
                    )
                )
        if not self.examples:
            raise ValueError("The image split contains no usable captions.")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> Tuple[Tensor, Tensor]:
        image_index, token_ids = self.examples[index]
        return self.image_features[image_index], torch.tensor(token_ids)


def collate_captions(
    batch: Sequence[Tuple[Tensor, Tensor]], pad_index: int
) -> Tuple[Tensor, Tensor, Tensor]:
    image_features, sequences = zip(*batch)
    padded = pad_sequence(
        sequences, batch_first=True, padding_value=pad_index
    )
    return torch.stack(image_features), padded[:, :-1], padded[:, 1:]


@torch.inference_mode()
def extract_image_features(
    rows: Sequence[dict],
    extractor: VGG16FeatureExtractor,
    device: torch.device,
    batch_size: int,
) -> Tensor:
    feature_batches = []
    for start in range(0, len(rows), batch_size):
        image_tensors = [
            extractor.image_transform(rows[index]["image"].convert("RGB"))
            for index in range(start, min(start + batch_size, len(rows)))
        ]
        images = torch.stack(image_tensors).to(device)
        feature_batches.append(extractor(images).cpu())
    return torch.cat(feature_batches)


def run_epoch(
    model: MultimodalRNN,
    loader: DataLoader,
    device: torch.device,
    pad_index: int,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_tokens = 0
    for image_features, input_ids, target_ids in loader:
        image_features = image_features.to(device)
        input_ids = input_ids.to(device)
        target_ids = target_ids.to(device)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)

        logits, _ = model(image_features, input_ids)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            target_ids.reshape(-1),
            ignore_index=pad_index,
        )
        if optimizer is not None:
            loss.backward()
            clip_gradients(model)
            optimizer.step()

        token_count = int(target_ids.ne(pad_index).sum().item())
        total_loss += float(loss.item()) * token_count
        total_tokens += token_count
    return total_loss / total_tokens


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a caption generator on Flickr8k only."
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(__file__).parent / "checkpoints" / "flickr8k_captioner.pt",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.image_batch_size < 1
        or args.learning_rate <= 0
    ):
        raise ValueError("Epoch and batch sizes and learning rate must be positive.")
    if args.max_images is not None and args.max_images < 2:
        raise ValueError("--max-images must be at least 2.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(
        "cuda" if args.device == "cuda" or (
            args.device == "auto" and torch.cuda.is_available()
        ) else "cpu"
    )
    print(f"Loading Flickr8k common-image training data on {device}...")
    common_images = load_dataset("jxie/flickr8k", split="train")
    if args.max_images is not None:
        common_images = common_images.select(
            range(min(args.max_images, len(common_images)))
        )
    if len(common_images) < 2:
        raise ValueError("Flickr8k must contain at least two images to split.")

    splits = common_images.train_test_split(test_size=0.1, seed=args.seed)
    train_rows = splits["train"]
    validation_rows = splits["test"]
    vocabulary = build_vocabulary(train_rows)
    pad_index = vocabulary[PAD_TOKEN]

    extractor = VGG16FeatureExtractor().to(device).eval()
    print("Extracting frozen VGG16 features for Flickr8k...")
    train_features = extract_image_features(
        train_rows, extractor, device, args.image_batch_size
    )
    validation_features = extract_image_features(
        validation_rows, extractor, device, args.image_batch_size
    )
    del extractor

    train_data = CaptionDataset(train_features, train_rows, vocabulary)
    validation_data = CaptionDataset(
        validation_features, validation_rows, vocabulary
    )
    collate = lambda batch: collate_captions(batch, pad_index)
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True, collate_fn=collate
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
    )

    model = MultimodalRNN(
        vocab_size=len(vocabulary),
        visual_dim=4096,
        pad_idx=pad_index,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    best_validation_loss = float("inf")

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(
            model, train_loader, device, pad_index, optimizer=optimizer
        )
        validation_loss = run_epoch(
            model, validation_loader, device, pad_index
        )
        print(
            f"Epoch {epoch}/{args.epochs} - "
            f"train loss: {train_loss:.4f}, "
            f"validation loss: {validation_loss:.4f}"
        )
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "vocabulary": vocabulary,
                    "pad_token": PAD_TOKEN,
                    "unknown_token": UNK_TOKEN,
                    "start_token": BOS_TOKEN,
                    "end_token": EOS_TOKEN,
                    "visual_dim": 4096,
                    "hidden_dim": model.hidden_dim,
                    "word_embed_dim": model.embedding.embedding_dim,
                    "vgg_weights": "VGG16_Weights.DEFAULT",
                    "dataset": "jxie/flickr8k",
                    "best_validation_loss": best_validation_loss,
                },
                args.checkpoint,
            )
            print(f"Saved best checkpoint to {args.checkpoint}")


if __name__ == "__main__":
    main()
