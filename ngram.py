import math
from collections import Counter
from pathlib import Path
from tokenizer import read_book, tokenize, split_data, vocabulary, encode


def count_ngrams(n, sentences):
    counts=Counter()
    contexts=Counter()
    for sentence in sentences:
        seq=["<s>"] * (n - 1) + sentence[1:]
        for i in range(n - 1, len(seq)):
            context=tuple(seq[i-n+1:i])
            counts[context + (seq[i],)] += 1
            contexts[context] += 1
    return counts, contexts


def fit_counts(sentences):
    return {n: count_ngrams(n, sentences) for n in (1, 2, 3)}


def laplace(counts, context, word, size):
    grams, totals=counts[len(context) + 1]
    return (grams[context + (word,)] + 1) / (totals[context] + size)


def components(counts, history, word):
    probabilities=[]
    for n in (1, 2, 3):
        context=history[3-n:]
        grams, totals=counts[n]
        if totals[context]:
            p=grams[context + (word,)] / totals[context]
        else:
            p=probabilities[-1]
        probabilities.append(p)
    return probabilities


def interpolate(probs, weights):
    return sum(p * weight for p, weight in zip(probs, weights))


def events(sentences):
    for sentence in sentences:
        history=("<s>", "<s>")
        for word in sentence[1:]:
            yield history, word
            history=(history[1], word)


candidates=[(0.1, 0.2, 0.7), (0.1, 0.4, 0.5), (0.2, 0.5, 0.3),
              (0.3, 0.5, 0.2), (0.4, 0.4, 0.2), (0.6, 0.3, 0.1)]


def tune(train):
    subtrain, validation=split_data(train, len(train) // 10)
    vocab=vocabulary(subtrain)
    counts=fit_counts(encode(subtrain, vocab))
    parts=[components(counts, h, w) for h, w in events(encode(validation, vocab))]
    scores={}
    for weights in candidates:
        loss=sum(-math.log(interpolate(p, weights)) for p in parts)
        scores[weights]=math.exp(loss / len(parts))
    return scores


def ngram_losses(counts, sentences, size, weights):
    losses={"laplace_n1": [], "laplace_n2": [], "laplace_n3": [], "interpolation": []}
    for history, word in events(sentences):
        for n in (1, 2, 3):
            p=laplace(counts, history[3-n:], word, size)
            losses[f"laplace_n{n}"].append(-math.log(p))
        p=interpolate(components(counts, history, word), weights)
        losses["interpolation"].append(-math.log(p))
    return losses


def save_scores(name, sentences, losses):
    scores=[]
    start=0
    for sentence in sentences:
        length=len(sentence) - 1
        scores.append(math.exp(sum(losses[start:start+length]) / length))
        start += length
    assert start == len(losses)
    average=sum(scores) / len(scores)
    Path("outputs").mkdir(exist_ok=True)
    with open(f"outputs/{name}.txt", "w", encoding="utf-8") as file:
        print(f"{average:.8f}", file=file)
        for sentence, score in zip(sentences, scores):
            print(" ".join(sentence), f"{score:.8f}", sep="\t", file=file)
    return average


def evaluate_counts(key, counts, sentences, size, weights, split):
    losses=ngram_losses(counts, sentences, size, weights)
    return {name: save_scores(f"{key}_{name}_{split}", sentences, values)
            for name, values in losses.items()}


if __name__ == "__main__":
    for key, path in [("pnp", "Pride and Prejudice - Jane Austen.txt"), ("ulysses", "Ulysses - James Joyce.txt")]:
        train, test=split_data(tokenize(read_book(Path("data") / path)))
        scores=tune(train)
        weights=min(scores, key=scores.get)
        print(key, weights)
        vocab=vocabulary(train)
        counts=fit_counts(encode(train, vocab))
        for split, data in [("train", train), ("test", test)]:
            print(split, evaluate_counts(key, counts, encode(data, vocab), len(vocab), weights, split))
