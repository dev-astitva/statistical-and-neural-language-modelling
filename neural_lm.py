import torch
from torch import nn
from tokenizer import read_book, tokenize, split_data, vocabulary, encode
from pathlib import Path


torch.set_num_threads(4)
EMBED=32
HIDDEN=64
LR=0.003
EPOCHS=4
BATCH=512


def windows(sentences, vocab):
    ids={w: i for i, w in enumerate(vocab + ["<s>"])}
    rows=[]
    for sentence in sentences:
        seq=[ids["<s>"]] * 2 + [ids[w] for w in sentence]
        rows.extend(seq[i-3:i+1] for i in range(3, len(seq)))
    return torch.tensor(rows, dtype=torch.long)


class FFNN(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.layers=nn.Sequential(
            nn.Embedding(size + 1, EMBED),
            nn.Flatten(),
            nn.Linear(3 * EMBED, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, size)
        )

    def forward(self, x):
        return self.layers(x)


class LSTM(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embedding=nn.Embedding(size + 1, EMBED)
        self.lstm=nn.LSTM(EMBED, HIDDEN, batch_first=True)
        self.output=nn.Linear(HIDDEN, size)

    def forward(self, x):
        states, _=self.lstm(self.embedding(x))
        return self.output(states[:, -1])


def train_model(model_class, rows, vocab):
    torch.manual_seed(42)
    model=model_class(len(vocab))
    optimizer=torch.optim.Adam(model.parameters(), lr=LR)
    criterion=nn.CrossEntropyLoss()
    for epoch in range(EPOCHS):
        total=0
        for idx in torch.randperm(len(rows)).split(BATCH):
            batch=rows[idx]
            optimizer.zero_grad()
            loss=criterion(model(batch[:, :3]), batch[:, 3])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        print(f"Epoch {epoch+1}   loss {total/len(rows):.4f}")
    return model.eval()


def save_model(model, vocab, name):
    torch.save({"weights": model.state_dict(), "vocab": vocab}, name + ".pt")


@torch.no_grad()
def neural_losses(model, rows):
    criterion=nn.CrossEntropyLoss(reduction="none")
    losses=[]
    for batch in rows.split(BATCH):
        logits=model(batch[:, :3])
        losses.extend(criterion(logits, batch[:, 3]).tolist())
    return losses


if __name__ == "__main__":
    for key, path in [("pnp", "Pride and Prejudice - Jane Austen.txt"), ("ulysses", "Ulysses - James Joyce.txt")]:
        train, _=split_data(tokenize(read_book(Path("data") / path)))
        vocab=vocabulary(train)
        rows=windows(encode(train, vocab), vocab)
        for kind, cls in [("ffnn", FFNN), ("lstm", LSTM)]:
            print(key, kind)
            model=train_model(cls, rows, vocab)
            save_model(model, vocab, key + "_" + kind)
