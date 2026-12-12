# Next-token prediction with n-grams and neural networks

[Notebook](work.ipynb) · [Project report](Report.pdf) · [Per-sentence results](outputs/) · [Prediction script](generator.py)

How well can a model predict what comes after **"she was"**? This project compares six language models trained separately on Jane Austen's *Pride and Prejudice* and James Joyce's *Ulysses*. The n-gram models use Python counters and the neural networks use PyTorch.

The **LSTM** achieved the lowest mean test perplexity on both books. **Linear interpolation** came second on both, beating the feed-forward network despite using only token counts.

## Interactive Streamlit app

Use **Prediction lab** to select a book and model, type a prompt and press Enter. Adjust the number of suggestions, append the leading prediction, or compare all six models on the same prompt. Try **She was** and **I saw zorbaxium** to see how the context changes. Bar lengths are relative to the leading suggestion. Percentages use the full vocabulary.

Open **Project & results** for the experiment design, training settings, mean train and test perplexities, and the downloadable PDF. Scores come from the first line of each file in [outputs/](outputs/). Predictions use the original Python modules and saved CPU checkpoints.

### Run locally

From the repository root, use Python 3.12 in a virtual environment.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed in the terminal. The first run prepares the vocabularies and validation weights. Counts and neural networks are cached as needed. Restart the app after replacing books, checkpoints or score files.

### Streamlit Community Cloud

Select this repository and the branch containing [app.py](app.py). Set the entry point to `app.py` and use Python 3.12. Keep the two books, four checkpoints, output files and [report](Report.pdf) in their existing locations. No API key or external model service is required.

## Try a prediction

The repository includes both books and four trained checkpoints. You can run predictions on a CPU without retraining.

Open a terminal in the repository root, where `generator.py` is located. Use Python 3.10 or newer, preferably in a virtual environment. If your system uses `python3`, substitute it for `python` below.

```bash
python -m pip install torch
python generator.py r "data/Pride and Prejudice - Jane Austen.txt" 3
```

Type `she was` at the prompt and press Enter. Example output from the included LSTM checkpoint:

```text
input sentence: she was
not     0.08503340
a       0.04060154
<unk>   0.03390663
```

The model assigns about 8.5% probability to **not**. Only the three highest-ranked tokens are shown, so their probabilities do not sum to one. The token `<unk>` represents words outside the training vocabulary.

### Choose a model

```text
python generator.py <model_type> <corpus_path> <k>
```

Use either supplied book and a positive integer for `k`, the number of predictions to display. The script predicts one token at a time, including punctuation and the end marker.

| Code | Model | Context |
|:---:|---|---|
| `u` | Laplace unigram | No previous tokens |
| `b` | Laplace bigram | Last token |
| `l` | Laplace trigram | Last two tokens |
| `i` | Linear interpolation | Weighted unigram, bigram and trigram estimates |
| `f` | Feed-forward neural network (FFNN) | Last three tokens |
| `r` | Long short-term memory network (LSTM) | Last three tokens |

For example, compare interpolation and the FFNN on *Ulysses* by entering the same prompt after each command.

```bash
python generator.py i "data/Ulysses - James Joyce.txt" 5
python generator.py f "data/Ulysses - James Joyce.txt" 5
```

## Results

Each value is the arithmetic mean of the sentence perplexities for that split. **Lower is better.** Each sentence receives equal weight, regardless of length. Scoring includes `</s>` and excludes `<s>`.

| Model | Austen train | Austen test | Joyce train | Joyce test |
|---|---:|---:|---:|---:|
| Laplace unigram | 300.85 | 285.04 | 439.43 | 369.27 |
| Laplace bigram | 278.59 | 336.99 | 729.83 | 830.65 |
| Laplace trigram | 888.64 | 1411.85 | 3053.13 | 4483.62 |
| Linear interpolation | 13.92 | 98.72 | 19.14 | 166.16 |
| FFNN | 49.29 | 103.97 | 70.96 | 615.39 |
| LSTM | 65.85 | **84.20** | 97.66 | **153.51** |

- **Longer contexts did not always help.** With add-one smoothing, test perplexity increased from unigram to trigram on both books. Many two-token contexts occurred only once, leaving little evidence for the next token.
- **The training scores tell a different story.** Interpolation had the lowest training perplexity on both books, while the LSTM performed best on unseen sentences.
- **Every model scored worse on Ulysses.** Its vocabulary was larger, and 7.52% of test targets mapped to `<unk>`, compared with 3.17% for Austen. The two books use separate vocabularies, so this comparison reflects both the text and the prediction task.

## Reproduce the results

### Run the notebook

1. Install the notebook kernel with `python -m pip install ipykernel` in the same environment as PyTorch.
2. Open [work.ipynb](work.ipynb) in VS Code with the Jupyter extension or in JupyterLab. Select that Python environment and use the repository root as the working directory.
3. Leave `retrain=False` to load the included checkpoints and select **Run All**. The notebook trains any missing models and rewrites all 24 score files in [outputs/](outputs/).

Set `retrain=True` before running all cells to train both neural models on both books and replace the saved checkpoints. Retraining results can vary across PyTorch versions and hardware.

### Run individual scripts

| Command | What it does |
|---|---|
| `python tokenizer.py` | Prompts for text and prints tokenized sentences. |
| `python ngram.py` | Tunes interpolation weights and regenerates the 16 n-gram score files. |
| `python neural_lm.py` | Trains both networks on both books and overwrites the four root-level `.pt` files. Run the notebook afterward to refresh neural scores. |
| `python generator.py i "data/Ulysses - James Joyce.txt" 3` | Prompts for an unfinished sentence and prints three next-token predictions. |

### Data and model settings

| Corpus | Training sentences | Test sentences | Vocabulary size | Interpolation weights (1-gram, 2-gram, 3-gram) |
|---|---:|---:|---:|---|
| Pride and Prejudice | 6,264 | 1,000 | 3,723 | 0.3, 0.5, 0.2 |
| Ulysses | 25,060 | 1,000 | 13,212 | 0.4, 0.4, 0.2 |

- **Preprocessing:** Extract the novel text, lowercase it, split sentences at `.`, `?` and `!`, separate punctuation, replace numbers with `<NUM>` and add sentence boundaries.
- **Split:** Sample 1,000 test sentences per book with seed 42. Build each vocabulary from training data only. Map tokens appearing fewer than twice in training and unseen test tokens to `<unk>`.
- **Interpolation:** Try six weight combinations on a 10% holdout from the training set. Select the lowest validation perplexity and rebuild counts on the full training set.
- **Neural models:** Both use three input tokens, 32-dimensional embeddings, 64 hidden units, cross-entropy loss, Adam with a learning rate of 0.003, batches of 512 and four epochs. The FFNN concatenates the embeddings and applies ReLU. The LSTM uses the final hidden state.

## Repository guide

| Path | Contents |
|---|---|
| [data/](data/) | Two UTF-8 source texts with their original Project Gutenberg notices |
| [tokenizer.py](tokenizer.py) | Text extraction, tokenization, splitting and vocabulary construction |
| [ngram.py](ngram.py) | Counting, smoothing, interpolation and sentence scoring |
| [neural_lm.py](neural_lm.py) | PyTorch model definitions, training and evaluation helpers |
| [generator.py](generator.py) | Interactive top-k prediction |
| [work.ipynb](work.ipynb) | Complete experiment with saved outputs |
| `pnp_ffnn.pt`, `pnp_lstm.pt`, `ulysses_ffnn.pt`, `ulysses_lstm.pt` | Trained weights and vocabularies. Keep these files beside the scripts. |
| [outputs/](outputs/) | 24 text files covering six models, two books and two splits |
| [Report.pdf](Report.pdf) | Two-page analysis with example predictions and an unseen-word test |

In each [score file](outputs/pnp_lstm_test.txt), the first line gives the mean perplexity. Each remaining line contains a tokenized sentence, a tab and its perplexity. The prefix `pnp` stands for *Pride and Prejudice*.

## Text sources

- Jane Austen, [Pride and Prejudice](https://www.gutenberg.org/ebooks/42671), edited by R. W. Chapman.
- James Joyce, [Ulysses](https://www.gutenberg.org/ebooks/4300).

The included editions retain their Project Gutenberg notices. Use the supplied files to reproduce the recorded splits and match the saved checkpoint vocabularies.
