"""
Data loading and preprocessing utilities for sentiment analysis.

This module handles dataset loading, preprocessing, tokenization,
and data augmentation for sentiment classification tasks.
"""

import torch
from torch.utils.data import Dataset, DataLoader, random_split
from typing import Dict, List, Tuple, Optional
import re
import random
from collections import Counter
import pickle
import os
from datasets import load_dataset
import numpy as np


class Tokenizer:
    """Simple word-level tokenizer with vocabulary management."""

    def __init__(self, vocab_size: int = 30000, max_length: int = 512):
        """
        Args:
            vocab_size: Maximum vocabulary size
            max_length: Maximum sequence length
        """
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.word2idx = {"<PAD>": 0, "<UNK>": 1, "<SOS>": 2, "<EOS>": 3}
        self.idx2word = {0: "<PAD>", 1: "<UNK>", 2: "<SOS>", 3: "<EOS>"}
        self.vocab_built = False

    def preprocess_text(self, text: str) -> str:
        """
        Preprocess text by lowercasing and removing special characters.

        Args:
            text: Input text
        Returns:
            Preprocessed text
        """
        # Lowercase
        text = text.lower()
        # Remove HTML tags
        text = re.sub(r"<.*?>", "", text)
        # Keep only alphanumeric and basic punctuation
        text = re.sub(r"[^a-z0-9\s.,!?]", "", text)
        # Remove extra whitespace
        text = " ".join(text.split())
        return text

    def build_vocabulary(self, texts: List[str]):
        """
        Build vocabulary from list of texts.

        Args:
            texts: List of text strings
        """
        word_counts = Counter()

        for text in texts:
            text = self.preprocess_text(text)
            words = text.split()
            word_counts.update(words)

        # Get most common words
        most_common = word_counts.most_common(self.vocab_size - len(self.word2idx))

        # Build vocabulary
        for word, _ in most_common:
            if word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word

        self.vocab_built = True
        print(f"Vocabulary built with {len(self.word2idx)} words")

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """
        Encode text to token IDs.

        Args:
            text: Input text
            add_special_tokens: Whether to add SOS/EOS tokens
        Returns:
            List of token IDs
        """
        if not self.vocab_built:
            raise ValueError("Vocabulary not built. Call build_vocabulary first.")

        text = self.preprocess_text(text)
        words = text.split()

        # Convert to IDs
        token_ids = [self.word2idx.get(word, self.word2idx["<UNK>"]) for word in words]

        # Add special tokens
        if add_special_tokens:
            token_ids = [self.word2idx["<SOS>"]] + token_ids + [self.word2idx["<EOS>"]]

        # Truncate or pad
        if len(token_ids) > self.max_length:
            token_ids = token_ids[: self.max_length]

        return token_ids

    def decode(self, token_ids: List[int]) -> str:
        """
        Decode token IDs to text.

        Args:
            token_ids: List of token IDs
        Returns:
            Decoded text
        """
        words = [self.idx2word.get(idx, "<UNK>") for idx in token_ids]
        # Remove special tokens and padding
        words = [w for w in words if w not in ["<PAD>", "<SOS>", "<EOS>"]]
        return " ".join(words)

    def save(self, filepath: str):
        """Save tokenizer to file."""
        with open(filepath, "wb") as f:
            pickle.dump(
                {
                    "word2idx": self.word2idx,
                    "idx2word": self.idx2word,
                    "vocab_size": self.vocab_size,
                    "max_length": self.max_length,
                    "vocab_built": self.vocab_built,
                },
                f,
            )

    def load(self, filepath: str):
        """Load tokenizer from file."""
        with open(filepath, "rb") as f:
            data = pickle.load(f)
            self.word2idx = data["word2idx"]
            self.idx2word = data["idx2word"]
            self.vocab_size = data["vocab_size"]
            self.max_length = data["max_length"]
            self.vocab_built = data["vocab_built"]


class TextAugmenter:
    """Text augmentation techniques for data augmentation."""

    @staticmethod
    def synonym_replacement(text: str, n: int = 1) -> str:
        """
        Simple synonym replacement (placeholder for more sophisticated methods).

        Args:
            text: Input text
            n: Number of words to replace
        Returns:
            Augmented text
        """
        # Simple implementation - in practice, use WordNet or similar
        words = text.split()
        if len(words) < 3:
            return text

        # Randomly swap some words
        for _ in range(n):
            if len(words) < 2:
                break
            idx1, idx2 = random.sample(range(len(words)), 2)
            words[idx1], words[idx2] = words[idx2], words[idx1]

        return " ".join(words)

    @staticmethod
    def random_deletion(text: str, p: float = 0.1) -> str:
        """
        Randomly delete words with probability p.

        Args:
            text: Input text
            p: Probability of deleting each word
        Returns:
            Augmented text
        """
        words = text.split()
        if len(words) == 1:
            return text

        new_words = [word for word in words if random.random() > p]

        # If all words deleted, return random word
        if len(new_words) == 0:
            return random.choice(words)

        return " ".join(new_words)

    @staticmethod
    def random_swap(text: str, n: int = 1) -> str:
        """
        Randomly swap n pairs of words.

        Args:
            text: Input text
            n: Number of swaps
        Returns:
            Augmented text
        """
        words = text.split()
        if len(words) < 2:
            return text

        for _ in range(n):
            idx1, idx2 = random.sample(range(len(words)), 2)
            words[idx1], words[idx2] = words[idx2], words[idx1]

        return " ".join(words)


class SentimentDataset(Dataset):
    """Dataset class for sentiment analysis."""

    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        tokenizer: Tokenizer,
        max_length: int = 512,
        augment: bool = False,
    ):
        """
        Args:
            texts: List of text strings
            labels: List of label integers
            tokenizer: Tokenizer instance
            max_length: Maximum sequence length
            augment: Whether to apply data augmentation
        """
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.augment = augment
        self.augmenter = TextAugmenter()

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.texts[idx]
        label = self.labels[idx]

        # Apply augmentation during training
        if self.augment and random.random() < 0.5:
            aug_choice = random.choice(["swap", "delete"])
            if aug_choice == "swap":
                text = self.augmenter.random_swap(text, n=1)
            else:
                text = self.augmenter.random_deletion(text, p=0.1)

        # Tokenize
        token_ids = self.tokenizer.encode(text)

        # Pad to max_length
        if len(token_ids) < self.max_length:
            token_ids = token_ids + [0] * (self.max_length - len(token_ids))

        return {
            "input_ids": torch.tensor(token_ids, dtype=torch.long),
            "labels": torch.tensor(label, dtype=torch.long),
            "text": text,
        }


def load_imdb_dataset(config: dict) -> Tuple[Dataset, Dataset, Dataset, Tokenizer]:
    """
    Load and preprocess IMDB dataset.

    Args:
        config: Configuration dictionary
    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset, tokenizer)
    """
    print("Loading IMDB dataset...")

    # Load dataset from HuggingFace
    dataset = load_dataset("imdb")

    # Extract texts and labels
    train_texts = dataset["train"]["text"]
    train_labels = dataset["train"]["label"]
    test_texts = dataset["test"]["text"]
    test_labels = dataset["test"]["label"]

    # Split train into train and validation
    train_size = int(
        len(train_texts)
        * config["data"]["train_split"]
        / (config["data"]["train_split"] + config["data"]["val_split"])
    )

    val_texts = train_texts[train_size:]
    val_labels = train_labels[train_size:]
    train_texts = train_texts[:train_size]
    train_labels = train_labels[:train_size]

    print(f"Train size: {len(train_texts)}")
    print(f"Validation size: {len(val_texts)}")
    print(f"Test size: {len(test_texts)}")

    # Build tokenizer
    tokenizer = Tokenizer(
        vocab_size=config["model"]["vocab_size"],
        max_length=config["data"]["max_length"],
    )
    tokenizer.build_vocabulary(train_texts)

    # Create datasets
    train_dataset = SentimentDataset(
        train_texts,
        train_labels,
        tokenizer,
        max_length=config["data"]["max_length"],
        augment=config["data"]["use_augmentation"],
    )

    val_dataset = SentimentDataset(
        val_texts,
        val_labels,
        tokenizer,
        max_length=config["data"]["max_length"],
        augment=False,
    )

    test_dataset = SentimentDataset(
        test_texts,
        test_labels,
        tokenizer,
        max_length=config["data"]["max_length"],
        augment=False,
    )

    return train_dataset, val_dataset, test_dataset, tokenizer


def create_dataloaders(
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Dataset,
    batch_size: int,
    num_workers: int = 4,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create data loaders for train, validation, and test sets.

    Args:
        train_dataset: Training dataset
        val_dataset: Validation dataset
        test_dataset: Test dataset
        batch_size: Batch size
        num_workers: Number of worker processes
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Test the data utilities
    import yaml

    config = {
        "model": {"vocab_size": 30000},
        "data": {
            "train_split": 0.8,
            "val_split": 0.1,
            "test_split": 0.1,
            "max_length": 512,
            "use_augmentation": True,
        },
        "training": {"batch_size": 32},
    }

    # Test tokenizer
    tokenizer = Tokenizer(vocab_size=1000, max_length=128)
    texts = ["This is a great movie!", "Terrible film, waste of time."]
    tokenizer.build_vocabulary(texts)

    for text in texts:
        encoded = tokenizer.encode(text)
        decoded = tokenizer.decode(encoded)
        print(f"Original: {text}")
        print(f"Encoded: {encoded}")
        print(f"Decoded: {decoded}")
        print()
