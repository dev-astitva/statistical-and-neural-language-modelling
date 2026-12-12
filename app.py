"""Run from the project root with python -m streamlit run app.py."""
from html import escape
from pathlib import Path
import streamlit as st
from generator import load_model, predict, prompt_context
from neural_lm import FFNN, LSTM
from tokenizer import read_book, tokenize, tokens, split_data, vocabulary, encode
from ngram import fit_counts, tune, components

ROOT = Path(__file__).resolve().parent
REPO = "https://github.com/dev-astitva/statistical-and-neural-language-modelling"
BOOKS = {
    "pnp": ("Pride and Prejudice", "Jane Austen", "She was"),
    "ulysses": ("Ulysses", "James Joyce", "He said"),
}
# Display name, output filename stem and number of tokens used.
MODELS = {
    "r": ("LSTM", "lstm", 3),
    "f": ("Feed-forward network", "ffnn", 3),
    "i": ("Linear interpolation", "interpolation", 2),
    "u": ("Laplace unigram", "laplace_n1", 0),
    "b": ("Laplace bigram", "laplace_n2", 1),
    "l": ("Laplace trigram", "laplace_n3", 2),
}

st.set_page_config(page_title="Next token | Language modelling", page_icon="📖", layout="wide")
st.html("""
<style>
[data-testid="stMainBlockContainer"]{max-width:1160px;padding:3.6rem 2rem 4rem}
[data-testid="stVerticalBlockBorderWrapper"],[data-testid="stLayoutWrapper"] > div[data-testid="stVerticalBlock"]{border-radius:14px}
[data-testid="stVerticalBlock"]:is(.st-key-entry,.st-key-ranks),.st-key-entry,.st-key-ranks{background:#131E29;border-radius:14px}
[data-testid="stTabs"] [role="tab"] p{font-weight:600;font-size:1rem}
[data-testid="stTabs"] [role="tablist"]{gap:2rem}
[data-testid="stTabs"] [role="tabpanel"]{padding-top:1.15rem}
.eyebrow{font:700 .72rem/1.5 system-ui;letter-spacing:.14em;text-transform:uppercase;color:#69E1C6}
.mast{font:normal clamp(2.3rem,5vw,3.7rem)/1.12 Georgia,serif;letter-spacing:-.04em;margin:.35rem 0 .5rem}
.mast em{color:#69E1C6}
.note{color:#ACBBCB;font-size:.94rem;line-height:1.55}
.rank{display:grid;grid-template-columns:minmax(70px,1fr) 1.6fr 85px;align-items:center;gap:12px;margin:15px 0;font-size:.96rem}
.rank b{overflow-wrap:anywhere}
.rank span{text-align:right;font-variant-numeric:tabular-nums}
.track{height:9px;background:#293B49;border-radius:5px}
.fill{height:100%;background:#458D92;border-radius:5px}
.best .fill{background:#69E1C6}
.quote{font:1.65rem/1.35 Georgia,serif;margin:10px 0 16px;overflow-wrap:anywhere}
.quote strong{color:#69E1C6;background:#163F3D;padding:2px 6px;border-radius:5px}
.chip{display:inline-block;padding:5px 10px;margin:4px 5px 4px 0;background:#153839;color:#88F0D5;border-radius:6px;font-family:monospace}
.scores{overflow-x:auto}
.scores table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;background:#131E29}
.scores td,.scores th{padding:11px 14px;text-align:right;border:0;border-bottom:1px solid #2B3C4B;white-space:nowrap}
.scores th{background:#20303F;font-size:.85rem}
.scores :is(td,th):first-child{text-align:left}
.scores .winner{font-weight:700;color:#88F0D5;background:#163F3D}
@media(max-width:650px){[data-testid="stMainBlockContainer"]{padding:3.5rem 1rem 2rem}.rank{gap:6px}[data-testid="stTabs"] [role="tablist"]{gap:1rem}}
[data-testid="stBaseButton-primary"],[data-testid="stBaseButton-primary"] p{color:#071C1A!important;font-weight:650}
[data-testid="stCaptionContainer"] p{color:#ADBECC}
.st-key-entry,.st-key-ranks{border:1px solid #293B49}
</style>
""")


@st.cache_resource(show_spinner=False)
def corpus(key):
    title, author, _ = BOOKS[key]
    path = ROOT / "data" / f"{title} - {author}.txt"
    train, test = split_data(tokenize(read_book(path)))
    return train, vocabulary(train), len(test)


@st.cache_resource(show_spinner=False)
def counts(key):
    train, vocab, _ = corpus(key)
    return fit_counts(encode(train, vocab))


@st.cache_data(show_spinner=False)
def weights(key):
    scores = tune(corpus(key)[0])
    return min(scores, key=scores.get)


@st.cache_resource(show_spinner=False)
def network(key, kind):
    path = ROOT / f"{key}_{MODELS[kind][1]}.pt"
    return load_model(LSTM if kind == "r" else FFNN, corpus(key)[1], path)


def forecast(key, kind, prompt, k):
    model = network(key, kind) if kind in ("f", "r") else counts(key)
    return predict(kind, prompt, k, corpus(key)[1], model, weights(key) if kind == "i" else None)


@st.cache_data(show_spinner=False)
def results():
    scores = {}
    for key in BOOKS:
        for kind, (_, stem, _) in MODELS.items():
            for split in ("train", "test"):
                path = ROOT / "outputs" / f"{key}_{stem}_{split}.txt"
                with path.open(encoding="utf-8") as f:
                    scores[key, kind, split] = float(f.readline())
    return scores


def chips(words):
    return "".join(f'<span class="chip">{escape(word)}</span>' for word in words)


def explain(key, kind, prompt, word, vocab):
    context = prompt_context(prompt, vocab)
    width = MODELS[kind][2]
    active = tuple(context[3-width:])
    st.subheader("How this prediction works")
    a, b, c = st.columns([1, 1, 1.45], gap="large")
    with a:
        st.html('<div class="eyebrow">01 / Tokenise</div>' + chips(tokens(prompt)))
        st.caption("Lowercase the text, separate punctuation and mark numbers.")
    with b:
        st.html('<div class="eyebrow">02 / Context</div>' + (chips(active) or "All training tokens"))
        st.caption("Missing positions use <s>. Unseen words become <unk>." if width else "A unigram ignores the prompt.")
    with c:
        st.html('<div class="eyebrow">03 / Score</div>')
        if kind in ("f", "r"):
            desc = ("The LSTM updates a 64-value hidden state one token at a time."
                    if kind == "r" else "The FFNN joins the vectors and applies a 64-unit ReLU layer.")
            st.write(f"Each token becomes a 32-value vector. {desc} Softmax assigns probabilities across {len(vocab):,} targets.")
        elif kind == "i":
            ps = components(counts(key), active, word)
            st.write("Combine unigram, bigram and trigram estimates. Unseen histories fall back to shorter ones.")
            st.code(" + ".join(f"{w:.1f} × {p:.5f}" for w, p in zip(weights(key), ps)), language=None, wrap_lines=True)
        else:
            grams, totals = counts(key)[width+1]
            hits, total = grams[active + (word,)], totals[active]
            st.write(f"The top token occurred {hits:,} times in {total:,} matching training positions. Add one count for each possible target.")
            st.code(f"({hits} + 1) / ({total} + {len(vocab)})", language=None)


def set_prompt(value):
    st.session_state.prompt = value


def reset_prompt():
    set_prompt(BOOKS[st.session_state.book][2])


def playground():
    left, right = st.columns([1, 1.2], gap="medium")
    with left, st.container(border=True, key="entry"):
        st.html('<div class="eyebrow">Prediction settings</div>')
        book = st.selectbox("Training text", list(BOOKS), key="book", on_change=reset_prompt,
                            format_func=lambda k: " · ".join(BOOKS[k][:2]))
        model = st.selectbox("Language model", list(MODELS), format_func=lambda k: MODELS[k][0])
        st.session_state.setdefault("prompt", BOOKS[book][2])
        prompt = st.text_input("Start a sentence", key="prompt", max_chars=250,
                               placeholder="Type a few words and press Enter").strip()
        x, y = st.columns(2)
        x.button("Try unseen word", on_click=set_prompt, args=("I saw zorbaxium",), width="stretch")
        y.button("Reset example", on_click=reset_prompt, width="stretch")
        k = st.slider("Suggestions", 1, 10, 5)
    with right, st.container(border=True, key="ranks"):
        st.html('<div class="eyebrow">Next-token probabilities</div>')
        if not tokens(prompt):
            st.info("Enter a word or punctuation mark to see predictions.")
            return
        with st.spinner("Loading the selected model..."):
            vocab = corpus(book)[1]
            top = forecast(book, model, prompt, k)
        word, highest = top[0]
        label = {"</s>": "End of sentence", "<unk>": "Unknown token"}.get(word, word)
        html = f'<div class="quote">{escape(prompt)} <strong>{escape(label)}</strong></div>'
        for j, (token, p) in enumerate(top):
            html += f"""<div class="rank {'best' if not j else ''}"><b>{escape(token)}</b>
              <div class="track"><div class="fill" style="width:{100*p/highest:.4f}%"></div></div>
              <span>{p:.3%}</span></div>"""
        st.html(html)
        st.caption(f"Bars scale to the top result. Other tokens share {max(0, 1-sum(p for _, p in top)):.2%} of the probability.")
        if word in ("<unk>", "</s>", "<NUM>"):
            st.info({"<unk>": "Many rare words share this label. The model cannot name a specific one.",
                     "</s>": "The model expects the sentence to end here.",
                     "<NUM>": "The model expects a number."}[word])
        elif len(prompt) + len(word) + 1 <= 250:
            joined = prompt + ("" if word in ".,!?;:" else " ") + word
            st.button("Append top prediction", type="primary", on_click=set_prompt, args=(joined,), width="stretch")
    explain(book, model, prompt, word, vocab)
    if st.toggle("Compare all six models on this prompt"):
        with st.spinner("Preparing the comparison..."):
            rows = []
            for kind, (name, _, _) in MODELS.items():
                token, p = forecast(book, kind, prompt, 1)[0]
                rows.append({"Model": name, "Top token": token, "Probability": f"{p:.4%}"})
            st.table(rows)
        st.caption("A high probability for one prompt does not establish which model works best across the full test set.")


def study():
    st.subheader("Does more context improve prediction?")
    st.write("The experiment compares frequency counts with learned token representations. Each model learns from one novel at a time, then predicts the next token in 1,000 held-out sentences from that book.")
    scores = results()
    st.markdown("#### Mean sentence perplexity")
    st.caption("Lower is better. Shading marks the lowest test score for each book. Each sentence has equal weight, including its end marker.")
    table = '<div class="scores"><table><thead><tr><th>Model</th>'
    cols = [(book, split) for book in BOOKS for split in ("train", "test")]
    for book, split in cols:
        table += f'<th>{BOOKS[book][1].split()[-1]} · {split}</th>'
    table += "</tr></thead><tbody>"
    for kind in ("u", "b", "l", "i", "f", "r"):
        table += f"<tr><td>{MODELS[kind][0]}</td>"
        for book, split in cols:
            value = scores[book, kind, split]
            best = split == "test" and value == min(scores[book, m, split] for m in MODELS)
            table += f'<td class="{"winner" if best else ""}">{value:,.2f}</td>'
        table += "</tr>"
    st.html(table + "</tbody></table></div>")
    st.write("The LSTM had the lowest test perplexity on both books. Interpolation had the lowest training scores and came second on both tests. The FFNN's much larger train-to-test gap on Ulysses suggests it generalised poorly there.")
    st.markdown("#### From text to test scores")
    a, b = st.columns(2)
    for col, key in zip((a, b), BOOKS):
        title, author, _ = BOOKS[key]
        with col, st.container(border=True):
            st.html(f'<div class="eyebrow">{author}</div><div class="quote">{title}</div>')
            train, vocab, test_size = corpus(key)
            st.write(f"{len(train):,} training sentences · {test_size:,} test sentences · {len(vocab):,} targets")
            st.caption("Interpolation weights (unigram / bigram / trigram): " + " / ".join(map(str, weights(key))))
    st.markdown("""
1. **Prepare each novel.** Remove publication material, split at sentence punctuation and replace numbers with `<NUM>`. Sample the test sentences with seed 42. Build the vocabulary from training data alone, mapping singletons and unseen words to `<unk>`.
2. **Count token sequences.** Compare add-one smoothing for one, two and three tokens. Try six interpolation mixtures on a 10% training holdout, then refit counts on all training sentences. Rare two-token histories make add-one trigram estimates close to uniform.
3. **Train the networks.** Both networks use three previous tokens, 32-dimensional embeddings and 64 hidden units. Train for four epochs using cross-entropy, Adam at 0.003 and batches of 512.
4. **Evaluate.** For each sentence, exponentiate the mean negative log probability of its targets. Average these sentence scores. Ulysses has a larger vocabulary and higher test perplexity under all six models.
""")
    st.markdown("#### Explore the evidence")
    x, y, z = st.columns(3)
    x.download_button("Download report · PDF", (ROOT / "Report.pdf").read_bytes(), "Report.pdf",
                      "application/pdf", type="primary", width="stretch")
    y.link_button("Open notebook", REPO + "/blob/main/work.ipynb", width="stretch")
    z.link_button("View 24 score files", REPO + "/tree/main/outputs", width="stretch")


st.html("""<div class="eyebrow">Language modelling &nbsp; / &nbsp; Austen &amp; Joyce</div>
<div class="mast">What comes <em>next?</em></div>
<div class="note">Explore how six language models complete a sentence, one token at a time.</div>""")
demo, report = st.tabs(["Prediction lab", "Project & results"])
with demo:
    playground()
with report:
    study()
