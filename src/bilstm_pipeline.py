from collections import Counter
import numpy as np

LABEL_MAP = {"Negative": 0, "Neutral": 1, "Positive": 2}
SPECIAL_TOKENS = ["<PAD>", "<UNK>"]


def tokenize_text(text):
    if text is None:
        return []
    return str(text).strip().split()


def build_vocab(train_texts, min_freq=1):
    counter = Counter()
    for text in train_texts:
        counter.update(tokenize_text(text))

    vocab = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
    for tok, freq in counter.items():
        if freq >= min_freq and tok not in vocab:
            vocab[tok] = len(vocab)
    return vocab


def encode_and_pad(texts, vocab, max_len=50):
    pad_id = vocab["<PAD>"]
    unk_id = vocab["<UNK>"]
    sequences = []
    for text in texts:
        tokens = tokenize_text(text)
        ids = [vocab.get(tok, unk_id) for tok in tokens[:max_len]]
        if len(ids) < max_len:
            ids.extend([pad_id] * (max_len - len(ids)))
        sequences.append(ids)
    return np.array(sequences, dtype=np.int64)


def prepare_bilstm_inputs(load_dataset_fn, level, max_len=50, min_freq=1):
    train_df, val_df, test_df = load_dataset_fn(level)
    vocab = build_vocab(train_df["Tweet_text"], min_freq=min_freq)

    X_train = encode_and_pad(train_df["Tweet_text"], vocab, max_len=max_len)
    X_val = encode_and_pad(val_df["Tweet_text"], vocab, max_len=max_len)
    X_test = encode_and_pad(test_df["Tweet_text"], vocab, max_len=max_len)

    y_train = train_df["Sentiment_label"].map(LABEL_MAP).to_numpy(dtype=np.int64)
    y_val = val_df["Sentiment_label"].map(LABEL_MAP).to_numpy(dtype=np.int64)
    y_test = test_df["Sentiment_label"].map(LABEL_MAP).to_numpy(dtype=np.int64)

    return X_train, y_train, X_val, y_val, X_test, y_test, vocab
