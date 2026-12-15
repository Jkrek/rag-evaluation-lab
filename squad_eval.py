"""Compare retrieval and generative QA on an independent public corpus."""
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import string
import time
from urllib.request import urlopen

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from evaluate import Index

URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
MODEL = "google/flan-t5-small"


def normalize(text):
    plain = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", plain).split())


def sample():
    with urlopen(URL, timeout=90) as response:
        raw = response.read()
    paragraphs = [p for article in json.loads(raw)["data"] for p in article["paragraphs"]]
    rng = random.Random(42)
    docs, cases = {}, []
    for i, p in enumerate(rng.sample(paragraphs, 500)):
        docs[i] = p["context"]
        qa = rng.choice(p["qas"])
        cases.append((i, qa["question"], {normalize(a["text"]) for a in qa["answers"]}))
    return hashlib.sha256(raw).hexdigest(), docs, rng.sample(cases, 100)


if __name__ == "__main__":
    torch.set_num_threads(2)
    digest, docs, cases = sample()
    index = Index(docs)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, use_safetensors=True).eval()
    results = dict(sha256=digest, model=MODEL, revision=model.config._commit_hash,
                   passages=len(docs), questions=len(cases))
    for hybrid in (False, True):
        name = "hybrid" if hybrid else "bm25"
        retrieved = [index.search(q, hybrid, k=2) for _, q, _ in cases]
        hits = [idx in r for (idx, _, _), r in zip(cases, retrieved)]
        em, unsupported, elapsed = [], [], []
        for (idx, q, answers), r in zip(cases, retrieved):
            source = docs[r[0]] if r else ""
            prompt = f"Answer with a short phrase from the passage. Question: {q} Passage: {source}"
            start = time.perf_counter()
            tokens = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            with torch.inference_mode():
                output = model.generate(**tokens, max_new_tokens=24, do_sample=False)
            prediction = normalize(tokenizer.decode(output[0], skip_special_tokens=True))
            elapsed.append(1000 * (time.perf_counter() - start))
            em.append(bool(prediction) and prediction in answers)
            unsupported.append(not prediction or f" {prediction} " not in f" {normalize(source)} ")
        results[name] = dict(recall_at_2=statistics.mean(hits), exact_match=statistics.mean(em),
                             absent_span=statistics.mean(unsupported), median_ms=statistics.median(elapsed))
        print(name, results[name], flush=True)
    print(json.dumps(results))
    Path("results.json").write_text(json.dumps(results, indent=2))
