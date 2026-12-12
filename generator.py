import argparse
from pathlib import Path
import torch
from tokenizer import tokens, tokenize, read_book, split_data, vocabulary, encode
from ngram import laplace, interpolate, components, fit_counts, tune
from neural_lm import FFNN, LSTM


def load_model(cls, vocab, path):
    checkpoint=torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["vocab"] != vocab:
        raise ValueError("Vocabulary differs. Retrain using neural_lm.py.")
    model=cls(len(vocab))
    model.load_state_dict(checkpoint["weights"])
    return model.eval()


def prompt_context(prompt, vocab):
    known=set(vocab)
    words=[w if w in known else "<unk>" for w in tokens(prompt)]
    return (["<s>"] * 3 + words)[-3:]


@torch.no_grad()
def predict(kind, prompt, k, vocab, model, weights=None):
    context=prompt_context(prompt, vocab)
    history=tuple(context[-2:])
    if kind in ("f", "r"):
        ids={w: i for i, w in enumerate(vocab + ["<s>"])}
        x=torch.tensor([[ids[w] for w in context]])
        probs=model(x).softmax(dim=1)[0].tolist()
    elif kind == "i":
        probs=[interpolate(components(model, history, w), weights) for w in vocab]
    else:
        n={"u": 1, "b": 2, "l": 3}[kind]
        probs=[laplace(model, history[3-n:], w, len(vocab)) for w in vocab]
    return sorted(zip(vocab, probs), key=lambda pair: pair[1], reverse=True)[:k]


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model_type", choices=["l", "i", "f", "r", "u", "b"])
    parser.add_argument("corpus_path")
    parser.add_argument("k", type=int)
    args=parser.parse_args()
    if args.k < 1:
        parser.error("k must be positive")
    train, _=split_data(tokenize(read_book(args.corpus_path)))
    vocab=vocabulary(train)
    kind=args.model_type
    weights=None
    if kind in ("f", "r"):
        key="pnp" if read_book(args.corpus_path).startswith("It is a truth universally acknowledged") else "ulysses"
        cls, suffix=(FFNN, "ffnn") if kind == "f" else (LSTM, "lstm")
        model=load_model(cls, vocab, Path(__file__).with_name(f"{key}_{suffix}.pt"))
    else:
        model=fit_counts(encode(train, vocab))
        if kind == "i":
            scores=tune(train)
            weights=min(scores, key=scores.get)
    prompt=input("input sentence: ")
    for word, p in predict(kind, prompt, args.k, vocab, model, weights):
        print(f"{word}\t{p:.8f}")
