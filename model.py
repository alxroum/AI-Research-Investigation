"""PyTorch models for the visual-semantic image-captioning project.

The module contains:
  * a VGG16 feature-to-multimodal-space image projection,
  * a bidirectional sentence encoder,
  * max-margin visual-semantic ranking,
  * a small Viterbi decoder for region-to-word alignment,
  * and a multimodal recurrent caption generator.
"""

import math
from typing import Optional, Sequence, Tuple # language features

import torch
from torch import Tensor, nn # torch's Tensor and neural network modules


class VisualEncoder(nn.Module):
    """Project 4096-dimensional VGG16 region features into embedding space."""

    def __init__(self, region_dim: int = 4096, embed_dim: int = 512) -> None:
        super().__init__() # call constructor for nn.Module
        self.region_dim = region_dim # region dimension
        self.embed_dim = embed_dim # embedding dimension (smaller than region dimension)
        self.projection = nn.Linear(region_dim, embed_dim) # linear layer to project region features to embedding space

    # compute embeddings
    def forward(self, region_features: Tensor) -> Tensor:
        """Return normalized embeddings for shape (..., regions, 4096)."""
        embeddings = torch.relu(self.projection(region_features))
        return embeddings


ImageEncoder = VisualEncoder # create VisualEncoder object


class VGG16FeatureExtractor(nn.Module):
    """Extract frozen 4096-dimensional VGG16 features from images."""

    def __init__(self) -> None:
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16

        weights = VGG16_Weights.DEFAULT
        backbone = vgg16(weights=weights)
        self.image_transform = weights.transforms()
        self.network = nn.Sequential(
            backbone.features,
            backbone.avgpool,
            nn.Flatten(),
            backbone.classifier[0],
            backbone.classifier[1],
        )
        self.network.requires_grad_(False)
        self.network.eval()

    def forward(self, images: Tensor) -> Tensor:
        """Return one pretrained visual feature vector per image."""
        return self.network(images)


class SentenceEncoder(nn.Module):
    """Bidirectional word encoder from Section 3.1 of the paper."""

    def __init__(
        self,
        vocab_size: int,
        word_embed_dim: int = 300,
        hidden_dim: int = 300,
        embed_dim: int = 512,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embed_dim = embed_dim
        self.word_embed_dim = word_embed_dim

        self.embedding = nn.Embedding(
            vocab_size, word_embed_dim, padding_idx=pad_idx
        )
        self.word_projection = nn.Linear(word_embed_dim, hidden_dim)
        self.forward_rnn = nn.RNN(
            hidden_dim, hidden_dim, batch_first=True, nonlinearity="relu"
        )
        self.backward_rnn = nn.RNN(
            hidden_dim, hidden_dim, batch_first=True, nonlinearity="relu"
        )
        self.output_projection = nn.Linear(hidden_dim, embed_dim)

    # forward method to compute embeddings for a batch of word indices
    def forward( 
        self,
        word_ids: Tensor,
        lengths: Optional[Tensor] = None,
    ) -> Tensor:
        """Encode padded word indices into one embedding per word."""
        projected = torch.relu(self.word_projection(self.embedding(word_ids)))

        if lengths is None:
            forward_states, _ = self.forward_rnn(projected)
            backward_states, _ = self.backward_rnn(torch.flip(projected, dims=[1]))
            backward_states = torch.flip(backward_states, dims=[1])
        else:
            lengths_cpu = lengths.detach().to("cpu")
            forward_states, _ = self.forward_rnn(
                nn.utils.rnn.pack_padded_sequence(
                    projected, lengths_cpu, batch_first=True, enforce_sorted=False
                )
            )
            forward_states, _ = nn.utils.rnn.pad_packed_sequence(
                forward_states, batch_first=True, total_length=word_ids.size(1)
            )

            reverse_indices = torch.argsort(lengths_cpu, descending=True)
            unsort_indices = torch.argsort(reverse_indices)
            reversed_ids = torch.index_select(projected, 0, reverse_indices)
            reversed_sequences = torch.zeros_like(reversed_ids)
            for batch_index, length in enumerate(lengths_cpu[reverse_indices].tolist()):
                if length > 0:
                    reversed_sequences[batch_index, :length] = reversed_ids[
                        batch_index, :length
                    ].flip(dims=[0])
            reversed_packed = nn.utils.rnn.pack_padded_sequence(
                reversed_sequences, lengths_cpu[reverse_indices],
                batch_first=True, enforce_sorted=False
            )
            backward_states, _ = self.backward_rnn(reversed_packed)
            backward_states, _ = nn.utils.rnn.pad_packed_sequence(
                backward_states,
                batch_first=True,
                total_length=word_ids.size(1),
            )
            backward_states = torch.index_select(
                backward_states, 0, unsort_indices
            )

        combined = forward_states + backward_states
        states = torch.relu(self.output_projection(combined))

        if lengths is not None:
            mask = (
                torch.arange(word_ids.size(1), device=word_ids.device)[None, :]
                < lengths[:, None].to(word_ids.device)
            )
            states = states * mask.unsqueeze(-1)
        return states

# 
class VisualSemanticAlignment(nn.Module):
    """Stage 1 visual-semantic alignment model."""

    def __init__(
        self,
        vocab_size: int,
        region_dim: int = 4096,
        embed_dim: int = 512,
        word_embed_dim: int = 300,
        hidden_dim: int = 300,
        pad_idx: int = 0,
        margin: float = 1.0,
    ) -> None:
        super().__init__()
        self.margin = margin
        self.pad_idx = pad_idx
        self.image_encoder = VisualEncoder(region_dim, embed_dim)
        self.sentence_encoder = SentenceEncoder(
            vocab_size,
            word_embed_dim=word_embed_dim,
            hidden_dim=hidden_dim,
            embed_dim=embed_dim,
            pad_idx=pad_idx,
        )

    def forward(
        self,
        region_features: Tensor,
        word_ids: Tensor,
        lengths: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute image-sentence similarity scores for a batch."""
        region_embeddings = self.image_encoder(region_features)
        word_embeddings = self.sentence_encoder(word_ids, lengths)

        scores = torch.bmm(
            word_embeddings,
            region_embeddings.transpose(1, 2),
        )
        if lengths is not None:
            word_mask = (
                torch.arange(word_ids.size(1), device=word_ids.device)[None, :]
                < lengths[:, None].to(word_ids.device)
            )
            scores = scores.masked_fill(~word_mask[:, :, None], -torch.inf)

        max_region_scores = scores.max(dim=2).values
        image_sentence_scores = max_region_scores.sum(dim=1)
        return image_sentence_scores

    def ranking_loss( # ranking_loss is a method that computes the bidirectional max-margin ranking loss for a batch of image-sentence pairs. It takes in region features, word IDs, and optional lengths, and returns the computed loss as a tensor.
        self,
        region_features: Tensor,
        word_ids: Tensor,
        lengths: Optional[Tensor] = None,
    ) -> Tensor:
        """Bidirectional max-margin ranking loss."""
        region_embeddings = self.image_encoder(region_features)
        word_embeddings = self.sentence_encoder(word_ids, lengths)

        scores = torch.bmm(
            word_embeddings,
            region_embeddings.transpose(1, 2),
        )
        if lengths is not None:
            word_mask = (
                torch.arange(word_ids.size(1), device=word_ids.device)[None, :]
                < lengths[:, None].to(word_ids.device)
            )
            scores = scores.masked_fill(~word_mask[:, :, None], -torch.inf)

        max_region_scores = scores.max(dim=2).values
        batch_size = region_features.size(0)
        if batch_size < 2:
            return region_features.new_zeros(())

        score_matrix = torch.empty(
            batch_size,
            batch_size,
            device=region_features.device,
            dtype=region_features.dtype,
        )
        for image_index in range(batch_size):
            for caption_index in range(batch_size):
                dot_products = torch.matmul(
                    region_embeddings[image_index],
                    word_embeddings[caption_index].transpose(0, 1),
                )
                if lengths is not None:
                    valid_length = int(lengths[caption_index].item())
                    dot_products = dot_products[:, :valid_length]
                score_matrix[image_index, caption_index] = dot_products.max(
                    dim=0
                ).values.sum()

        diagonal = score_matrix.diagonal()
        loss_to_captions = torch.clamp(
            score_matrix - diagonal[:, None] + self.margin,
            min=0,
        )
        loss_to_images = torch.clamp(
            score_matrix.transpose(0, 1) - diagonal[:, None] + self.margin,
            min=0,
        )
        loss_to_captions.fill_diagonal_(0)
        loss_to_images.fill_diagonal_(0)
        loss = loss_to_captions.sum() + loss_to_images.sum()
        return loss / batch_size


def mrf_decode(
    region_features: Tensor,
    word_states: Tensor,
    beta: float = 0.1,
) -> Tuple[Tensor, Tensor]:
    """Viterbi align a 1D sequence of word states to image regions.

    Returns (region_indices, alignment_score).  Both inputs may be tensors or
    NumPy arrays; NumPy arrays are automatically converted to CPU tensors.
    """
    if not isinstance(region_features, Tensor):
        region_features = torch.as_tensor(region_features, dtype=torch.float32)
    if not isinstance(word_states, Tensor):
        word_states = torch.as_tensor(word_states, dtype=torch.float32)

    region_features = region_features.detach().cpu()
    word_states = word_states.detach().cpu()

    if region_features.dim() != 2:
        raise ValueError("region_features must have shape (num_regions, feature_dim)")
    if word_states.dim() != 2:
        raise ValueError("word_states must have shape (num_words, feature_dim)")

    num_regions = region_features.size(0)
    num_words = word_states.size(0)
    if num_regions == 0 or num_words == 0:
        return torch.empty(0, dtype=torch.long), torch.zeros(())

    emissions = word_states @ region_features.t()
    scores = emissions[0].clone()
    backpointers = torch.zeros(
        (num_words, num_regions), dtype=torch.long
    )

    transition = torch.zeros(
        (num_regions, num_regions),
        dtype=torch.float32,
    )
    transition.fill_diagonal_(beta)

    for word_index in range(1, num_words):
        candidates = scores[:, None] + transition
        best_previous = candidates.max(dim=0).values
        backpointers[word_index] = candidates.max(dim=0).indices
        scores = emissions[word_index] + best_previous

    region_indices = torch.empty(num_words, dtype=torch.long)
    region_indices[-1] = scores.argmax()
    for word_index in range(num_words - 1, 0, -1):
        region_indices[word_index - 1] = backpointers[
            word_index, region_indices[word_index]
        ]

    alignment_score = emissions[
        torch.arange(num_words), region_indices
    ].sum()
    alignment_score = alignment_score + beta * (
        region_indices[1:] == region_indices[:-1]
    ).sum().float()
    return region_indices, alignment_score


class MultimodalRNN(nn.Module):
    """Stage 2 multimodal recurrent caption generator."""

    def __init__(
        self,
        vocab_size: int,
        visual_dim: int = 4096,
        hidden_dim: int = 512,
        word_embed_dim: int = 300,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.visual_dim = visual_dim
        self.hidden_dim = hidden_dim
        self.pad_idx = pad_idx

        self.embedding = nn.Embedding(
            vocab_size, word_embed_dim, padding_idx=pad_idx
        )
        self.visual_bias = nn.Linear(visual_dim, hidden_dim)
        self.input_projection = nn.Linear(word_embed_dim, hidden_dim)
        self.recurrent_projection = nn.Linear(hidden_dim, hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, vocab_size)

    def forward(
        self,
        visual_features: Tensor,
        input_ids: Tensor,
        hidden: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Return logits and hidden state for an input-token sequence."""
        batch_size = input_ids.size(0)
        if hidden is None:
            hidden = torch.zeros(
                batch_size,
                self.hidden_dim,
                device=visual_features.device,
                dtype=visual_features.dtype,
            )

        visual_bias = self.visual_bias(visual_features)
        outputs = []
        sequence_length = input_ids.size(1)
        for timestep in range(sequence_length):
            words = self.embedding(input_ids[:, timestep])
            hidden = torch.relu(
                self.input_projection(words)
                + self.recurrent_projection(hidden)
                + (visual_bias if timestep == 0 else 0.0)
            )
            outputs.append(self.output_projection(hidden))

        logits = torch.stack(outputs, dim=1)
        return logits, hidden

    def initialize_output_bias(self, unigram_probabilities: Sequence[float]) -> None:
        """Initialize the output bias with log unigram probabilities."""
        probabilities = torch.as_tensor(
            unigram_probabilities,
            dtype=self.output_projection.bias.dtype,
            device=self.output_projection.bias.device,
        )
        probabilities = probabilities.clamp_min(1e-12)
        with torch.no_grad():
            self.output_projection.bias.copy_(probabilities.log())

    def greedy_decode(
        self,
        visual_features: Tensor,
        start_idx: int,
        end_idx: int,
        max_length: int = 20,
    ) -> Tensor:
        """Greedily generate a token sequence."""
        visual_features = visual_features
        batch_size = visual_features.size(0)
        device = visual_features.device
        tokens = torch.full(
            (batch_size, 1), start_idx, dtype=torch.long, device=device
        )
        hidden = torch.zeros(
            batch_size, self.hidden_dim, dtype=visual_features.dtype, device=device
        )

        generated = []
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        visual_bias = self.visual_bias(visual_features)
        for timestep in range(max_length):
            words = self.embedding(tokens[:, -1])
            hidden = torch.relu(
                self.input_projection(words)
                + self.recurrent_projection(hidden)
                + (visual_bias if timestep == 0 else 0.0)
            )
            logits = self.output_projection(hidden)
            next_tokens = logits.argmax(dim=-1)
            next_tokens = torch.where(
                finished,
                torch.full_like(next_tokens, self.pad_idx),
                next_tokens,
            )
            generated.append(next_tokens)
            tokens = torch.cat((tokens, next_tokens[:, None]), dim=1)
            finished = finished | next_tokens.eq(end_idx)
            if finished.all():
                break

        generated_ids = torch.stack(generated, dim=1)
        return generated_ids

    def beam_search(
        self,
        visual_features: Tensor,
        start_idx: int,
        end_idx: int,
        beam_size: int = 3,
        max_length: int = 20,
    ) -> Tuple[Tensor, Tensor]:
        """Simple beam search with beam_size paths per image."""
        visual_features = visual_features
        if visual_features.size(0) != 1:
            raise ValueError("beam_search currently supports one image at a time")

        device = visual_features.device
        hidden = torch.zeros(
            1, self.hidden_dim, dtype=visual_features.dtype, device=device
        )
        visual_bias = self.visual_bias(visual_features)
        beams = [(0.0, [start_idx], hidden)]

        for timestep in range(max_length):
            candidates = []
            for log_prob, sequence, previous_hidden in beams:
                if sequence[-1] == end_idx:
                    candidates.append((log_prob, sequence, previous_hidden))
                    continue

                token = torch.tensor(
                    [[sequence[-1]]], dtype=torch.long, device=device
                )
                word = self.embedding(token[:, 0])
                next_hidden = torch.relu(
                    self.input_projection(word)
                    + self.recurrent_projection(previous_hidden)
                    + (visual_bias if timestep == 0 else 0.0)
                )
                log_probs = torch.log_softmax(
                    self.output_projection(next_hidden), dim=-1
                ).squeeze(0)
                top_probs, top_tokens = log_probs.topk(beam_size)

                for probability, next_token in zip(top_probs, top_tokens):
                    candidates.append(
                        (
                            log_prob + probability.item(),
                            sequence + [next_token.item()],
                            next_hidden,
                        )
                    )

            candidates.sort(key=lambda candidate: candidate[0], reverse=True)
            beams = candidates[:beam_size]
            if all(sequence[-1] == end_idx for _, sequence, _ in beams):
                break

        best = beams[0]
        sequence = torch.tensor(best[1], dtype=torch.long, device=device)
        score = torch.tensor(best[0], dtype=torch.float32, device=device)
        return sequence, score


def clip_gradients(model: nn.Module, max_norm: float = 5.0) -> float:
    """Element-wise clip PyTorch gradients to [-max_norm, max_norm]."""
    squared_norm = 0.0
    for parameter in model.parameters():
        if parameter.grad is not None:
            torch.nn.utils.clip_grad_value_(parameter, max_norm)
            squared_norm += float(parameter.grad.norm(2).item()) ** 2
    return math.sqrt(squared_norm)