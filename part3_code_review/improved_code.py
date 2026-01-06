import torch
import torch.nn as nn


class TransformerLM(nn.Module):
    """
    Transformer-based language model using an encoder-only architecture.

    Inputs:
        x: LongTensor of shape (batch_size, seq_len)
    Outputs:
        logits: FloatTensor of shape (batch_size, seq_len, vocab_size)
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        max_len: int = 512,
        dropout: float = 0.1,
        pad_id: int = 0,
    ):
        super().__init__()

        self.pad_id = pad_id
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.ln = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying (common in language models)
        self.fc.weight = self.token_emb.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != torch.long:
            raise TypeError("Input tokens must be of type torch.long")

        batch_size, seq_len = x.shape
        device = x.device

        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        h = self.token_emb(x) + self.pos_emb(positions)

        # Padding mask: True where padding tokens exist
        padding_mask = (x == self.pad_id)

        # Causal mask to prevent attention to future tokens
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device), diagonal=1
        ).bool()

        h = self.encoder(
            h,
            mask=causal_mask,
            src_key_padding_mask=padding_mask,
        )

        h = self.ln(h)
        logits = self.fc(h)
        return logits


def train_model(
    model: nn.Module,
    dataloader,
    epochs: int = 10,
    lr: float = 3e-4,
    pad_id: int = 0,
    max_grad_norm: float = 1.0,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=pad_id)

    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        steps = 0

        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)

            logits = model(inputs)
            loss = loss_fn(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            total_loss += loss.item()
            steps += 1

        avg_loss = total_loss / max(steps, 1)
        print(f"Epoch {epoch:02d} | Average Loss: {avg_loss:.4f}")
