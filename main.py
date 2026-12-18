import csv
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import InputExample, SentenceTransformer, datasets, losses
from tqdm import tqdm

from utils import load_json, nltk_tokenize, preprocess_catalog, preprocess_queries


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_training_examples(train_gold_df: pd.DataFrame, catalog: pd.DataFrame):
    id2text = dict(zip(catalog["item_id"], catalog["item_text"]))
    train_examples = []
    for _, row in train_gold_df.iterrows():
        pos_id = row["item_id"]
        if pos_id in id2text:
            pos_doc = id2text[pos_id]
            for review in row["review_list"]:
                train_examples.append(InputExample(texts=[review, pos_doc]))
    print(f"Total training pairs: {len(train_examples)}")
    return train_examples


def train_dense_retriever(
    train_examples,
    device: torch.device,
    model_name: str = "facebook/contriever-msmarco",
    batch_size: int = 256,
    mini_batch_size: int = 64,
    epochs: int = 3,
    warmup_ratio: float = 0.06,
    lr: float = 2e-5,
    max_seq_length: int = 256,
    save_dir: str = "contriever_finetuned_v2",
) -> SentenceTransformer:
    train_loader = datasets.NoDuplicatesDataLoader(train_examples, batch_size=batch_size)

    model = SentenceTransformer(model_name).to(device)
    model.max_seq_length = max_seq_length

    loss_fn = losses.CachedMultipleNegativesRankingLoss(
        model=model,
        mini_batch_size=mini_batch_size,
    )
    warmup_steps = math.ceil(len(train_loader) * epochs * warmup_ratio)

    model.fit(
        train_objectives=[(train_loader, loss_fn)],
        epochs=epochs,
        warmup_steps=warmup_steps,
        optimizer_params={"lr": lr},
        use_amp=True,
        show_progress_bar=True,
    )

    model.save(save_dir)
    return model


def encode_documents_and_queries(
    model: SentenceTransformer,
    catalog: pd.DataFrame,
    test_queries_df: pd.DataFrame,
    root: Path,
):
    item_texts = catalog["item_text"].tolist()
    doc_embs = model.encode(
        item_texts,
        batch_size=128,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    test_q_embs = []
    for reviews in tqdm(test_queries_df["review_list"], desc="Encode reviews"):
        q_emb = model.encode(
            reviews,
            batch_size=128,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        q_emb = q_emb.mean(axis=0)
        q_emb = q_emb / (np.linalg.norm(q_emb) + 1e-12)
        test_q_embs.append(q_emb)

    test_q_embs = np.array(test_q_embs)

    np.save(root / "doc_embs.npy", doc_embs)
    np.save(root / "test_q_embs.npy", test_q_embs)
    return doc_embs, test_q_embs


def build_bm25_inverted_index(item_texts, k1: float = 1.5, b: float = 0.75):
    bm25_tokenized = [
        nltk_tokenize(txt) for txt in tqdm(item_texts, desc="Tokenize for BM25")
    ]
    bm25 = BM25Okapi(bm25_tokenized, k1=k1, b=b)

    inverted_docs = defaultdict(list)
    inverted_scores = defaultdict(list)

    for doc_idx, doc_dict in enumerate(bm25.doc_freqs):
        norm = k1 * (1 - b + b * (bm25.doc_len[doc_idx] / bm25.avgdl))
        for word, freq in doc_dict.items():
            inverted_docs[word].append(doc_idx)
            inverted_scores[word].append(
                bm25.idf[word] * (freq * (k1 + 1)) / (freq + norm)
            )

    inverted_index = {
        word: (
            np.array(inverted_docs[word], dtype=np.int32),
            np.array(inverted_scores[word], dtype=np.float32),
        )
        for word in inverted_docs
    }
    return bm25.corpus_size, inverted_index


def get_bm25_scores(query: str, corpus_size: int, inverted_index: dict) -> np.ndarray:
    qtoks = nltk_tokenize(query)
    scores = np.zeros(corpus_size, dtype=np.float32)
    for qtok in qtoks:
        if qtok in inverted_index:
            doc_idxs, word_scores = inverted_index[qtok]
            scores[doc_idxs] += word_scores
    return scores


def minmax_norm(arr: np.ndarray) -> np.ndarray:
    mn, mx = arr.min(), arr.max()
    if mx - mn < 1e-12:
        return np.zeros_like(arr)
    return (arr - mn) / (mx - mn)


def hybrid_search(
    test_qids,
    test_queries,
    item_ids,
    doc_embs: np.ndarray,
    test_q_embs: np.ndarray,
    corpus_size: int,
    inverted_index: dict,
    mode: str = "weighted",
    alpha: float = 0.9,
    rrf_k: int = 60,
    candidate_k: int = 100,
    top_k: int = 10,
) -> dict:
    prediction = {}

    for qi, (qid, query) in enumerate(
        tqdm(
            zip(test_qids, test_queries),
            total=len(test_qids),
            desc=f"Hybrid ({mode})",
        )
    ):
        bm25_scores = get_bm25_scores(query, corpus_size, inverted_index)
        dr_scores = np.dot(doc_embs, test_q_embs[qi])

        bm25_top = np.argpartition(-bm25_scores, candidate_k - 1)[:candidate_k]
        dr_top = np.argpartition(-dr_scores, candidate_k - 1)[:candidate_k]

        if mode == "weighted":
            cand_idxs = np.union1d(bm25_top, dr_top)

            b_norm = minmax_norm(bm25_scores[cand_idxs])
            d_norm = minmax_norm(dr_scores[cand_idxs])
            final_scores = alpha * d_norm + (1 - alpha) * b_norm

            top_local = np.argsort(-final_scores)[:top_k]
            top_doc_idxs = cand_idxs[top_local]

        elif mode == "rrf":
            bm25_top = bm25_top[np.argsort(-bm25_scores[bm25_top])]
            dr_top = dr_top[np.argsort(-dr_scores[dr_top])]

            rrf_scores = defaultdict(float)
            for rank, idx in enumerate(bm25_top, start=1):
                rrf_scores[idx] += (1 - alpha) / (rrf_k + rank)
            for rank, idx in enumerate(dr_top, start=1):
                rrf_scores[idx] += alpha / (rrf_k + rank)

            sorted_cands = sorted(rrf_scores.items(), key=lambda x: -x[1])[:top_k]
            top_doc_idxs = [idx for idx, _ in sorted_cands]

        else:
            raise ValueError(f"Unsupported hybrid mode: {mode}")

        prediction[qid] = [item_ids[i] for i in top_doc_idxs]

    return prediction


def save_submission(prediction: dict, submission_path: Path, top_k: int = 10) -> None:
    fieldnames = ["query_id"] + [f"item_id_{rank}" for rank in range(1, top_k + 1)]
    with submission_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fieldnames)
        for key, values in prediction.items():
            writer.writerow([key] + values)
    print(f"Saved submission to {submission_path}")


def main() -> None:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root = Path("project_release")
    catalog_path = root / "catalog.json"
    train_gold_path = root / "train_gold.json"
    test_queries_path = root / "test_queries.json"
    submission_path = root / "2022340032_final.csv"

    catalog = preprocess_catalog(pd.DataFrame(load_json(catalog_path)))
    train_gold_df = preprocess_queries(pd.DataFrame(load_json(train_gold_path)))
    test_queries_df = preprocess_queries(pd.DataFrame(load_json(test_queries_path)))

    train_examples = build_training_examples(train_gold_df, catalog)
    model = train_dense_retriever(
        train_examples=train_examples,
        device=device,
        model_name="facebook/contriever-msmarco",
        batch_size=256,
        mini_batch_size=64,
        epochs=3,
        warmup_ratio=0.06,
        lr=2e-5,
        max_seq_length=256,
        save_dir="contriever_finetuned_v2",
    )

    doc_embs, test_q_embs = encode_documents_and_queries(
        model=model,
        catalog=catalog,
        test_queries_df=test_queries_df,
        root=root,
    )

    item_ids = catalog["item_id"].tolist()
    item_texts = catalog["item_text"].tolist()
    corpus_size, inverted_index = build_bm25_inverted_index(
        item_texts=item_texts,
        k1=1.5,
        b=0.75,
    )

    test_query_ids = test_queries_df["query_id"].tolist()
    test_queries = test_queries_df["combined_text"].tolist()

    prediction = hybrid_search(
        test_qids=test_query_ids,
        test_queries=test_queries,
        item_ids=item_ids,
        doc_embs=doc_embs,
        test_q_embs=test_q_embs,
        corpus_size=corpus_size,
        inverted_index=inverted_index,
        mode="weighted",
        alpha=0.9,
        rrf_k=60,
        candidate_k=100,
        top_k=10,
    )

    save_submission(prediction, submission_path, top_k=10)


if __name__ == "__main__":
    main()
