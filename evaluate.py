"""Offline retrieval benchmark with optional local chat completions."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import mean
import time
from urllib.request import Request, urlopen

# Domain vocabulary is explicit so each retrieval match can be inspected.
CONCEPTS = [
    "photo photos image images", "retention archive", "camera optics lens",
    "wipe clean", "cartons boxes", "damaged broken", "annotation labels",
    "disagreements disputed", "approval approves deploying", "snapshot snapshots",
    "calibration tile", "scoring score", "reference", "accepted audit", "model",
]
STOP = set("a an the of for how what where when should do who we is are go can to and many long often rules".split())
UNKNOWN = "Insufficient evidence."
PROMPT = "Quote only complete relevant sentences from the evidence, one per line. If none, reply: " + UNKNOWN


def terms(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


def vector(tokens):
    return [int(bool(set(tokens).intersection(group.split()))) for group in CONCEPTS]


def cosine(x, y):
    return sum(a*b for a, b in zip(x, y)) / (math.sqrt(sum(x)*sum(y)) or 1)


def ingest(path):
    docs = {}
    for section in re.split(r"^## ", Path(path).read_text().replace("\r", ""), flags=re.M)[1:]:
        name, body = section.strip().split("\n", 1)
        if name in docs or not terms(body):
            raise ValueError(f"Duplicate or empty section: {name}")
        docs[name] = body.strip()
    if not docs:
        raise ValueError("Use one ## id heading per passage")
    return docs


class Index:
    def __init__(self, docs):
        self.docs = docs
        self.counts = {k: Counter(terms(v)) for k, v in docs.items()}
        self.vectors = {k: vector(v) for k, v in self.counts.items()}
        self.avg = mean(sum(c.values()) for c in self.counts.values())
        df = Counter(word for c in self.counts.values() for word in c)
        self.idf = {w: math.log((len(docs)+1)/(freq+.5)) for w, freq in df.items()}

    def search(self, question, hybrid=True, k=2):
        q = terms(question)
        v = vector(q)
        scores = {}
        for key, counts in self.counts.items():
            length = .25 + .75 * sum(counts.values()) / self.avg
            bm = sum(self.idf.get(w, 0) * counts[w] * 2.2 / (counts[w] + 1.2 * length) for w in q)
            scores[key] = bm / (1 + bm)
            if hybrid:
                scores[key] = .55 * scores[key] + .45 * cosine(v, self.vectors[key])
        return [key for key in sorted(scores, key=scores.get, reverse=True) if scores[key] > 0][:k]


def local_chat(model, prompt, question, passages):
    payload = {"model": model, "temperature": 0, "messages": [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps({"evidence": passages, "question": question})}]}
    req = Request("http://127.0.0.1:11434/v1/chat/completions",
                  data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=90) as response:
        data = json.load(response)
    usage = data.get("usage", {})
    return data["choices"][0]["message"]["content"].strip(), usage


def grade(answer, passages, gold):
    # Exact quotation contract. Paraphrases fail closed.
    lines = {s.strip() for s in answer.splitlines() if s.strip() and s.strip() != UNKNOWN}
    unsupported = sorted(lines.difference(passages))
    correct = lines == set(gold) if gold else answer.strip() == UNKNOWN
    return correct, unsupported


def run(index, cases, hybrid=True, model=None, prompt=PROMPT, rates=None):
    rows = []
    for question, ids in cases:
        start = time.perf_counter()
        hits = index.search(question, hybrid)
        evidence = [index.docs[key] for key in hits]
        usage = {}
        if model:
            answer, usage = local_chat(model, prompt, question, evidence)
        else:
            answer = evidence[0] if evidence else UNKNOWN
        ms = (time.perf_counter() - start) * 1000
        correct, flags = grade(answer, evidence, [index.docs[key] for key in ids])
        cost = 0 if not model else None
        if model and rates and {"prompt_tokens", "completion_tokens"} <= usage.keys():
            cost = (rates[0]*usage["prompt_tokens"] + rates[1]*usage["completion_tokens"]) / 1e6
        overlap = len(set(hits).intersection(ids))
        rows.append(dict(question=question, expected=ids, retrieved=hits, answer=answer,
                         precision=overlap/2, recall=overlap/len(ids) if ids else None,
                         correct=correct, unsupported=flags, ms=ms, usage=usage, usd=cost))
    return dict(model=model or "extract-first", hybrid=hybrid,
                prompt_sha256=sha256(prompt.encode()).hexdigest() if model else None,
                precision_at_2=mean(r["precision"] for r in rows if r["expected"]),
                recall_at_2=mean(r["recall"] for r in rows if r["expected"]),
                exact=mean(r["correct"] for r in rows),
                unsupported=sum(bool(r["unsupported"]) for r in rows),
                p95_ms=sorted(r["ms"] for r in rows)[math.ceil(.95*len(rows))-1],
                usd=sum(r["usd"] for r in rows) if all(r["usd"] is not None for r in rows) else None,
                rows=rows)


def regressions(old, new):
    previous = {r["question"]: r for r in old["rows"]}
    if set(previous) != {r["question"] for r in new["rows"]}:
        raise ValueError("Case sets differ")
    failures = []
    for row in new["rows"]:
        base = previous[row["question"]]
        if base["expected"] != row["expected"]:
            raise ValueError("Expected sources changed")
        if (base["correct"] and not row["correct"] or row["unsupported"] and not base["unsupported"]
                or (row["recall"] or 0) < (base["recall"] or 0)):
            failures.append(row["question"])
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", default="manual.md")
    parser.add_argument("--cases", default="cases.json")
    parser.add_argument("--keyword", action="store_true")
    parser.add_argument("--model")
    parser.add_argument("--prompt", type=Path)
    parser.add_argument("--rates", type=float, nargs=2, metavar=("INPUT", "OUTPUT"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.prompt and not args.model:
        parser.error("A custom prompt needs --model")
    if args.out and args.compare and args.out.resolve() == args.compare.resolve():
        parser.error("Keep the baseline separate")
    report = run(Index(ingest(args.docs)), json.loads(Path(args.cases).read_text()),
                 not args.keyword, args.model, args.prompt.read_text() if args.prompt else PROMPT, args.rates)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    if args.compare:
        failed = regressions(json.loads(args.compare.read_text()), report)
        if failed:
            raise SystemExit("Regressions: " + str(failed))
