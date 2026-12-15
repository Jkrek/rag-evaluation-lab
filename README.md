# RAG evaluation lab

**Did the retriever miss the evidence, or did the generator leave it out?** This small regression suite separates retrieval, quoted support and answer completeness. Run it offline with Python 3.11+ or connect a local chat model.

![Trace retrieval and answer completeness on two questions](demo.gif)

## Does the vocabulary transfer?

On [100 SQuAD questions over 500 passages](https://github.com/Jkrek/rag-evaluation-lab/actions/runs/49469170725), both BM25 and hybrid search reached **87% recall@2**. With the top passage, FLAN-T5 Small matched a reference answer exactly on **50%** of questions for each system. The packaging glossary helped on its own examples but offered no aggregate gain here. The experiment uses the same generator and queries for both retrievers. [Run data and model revision](benchmarks/squad.json)

## Two-minute demo

```bash
python -m unittest -v
python evaluate.py --keyword --out baseline.json
python evaluate.py --compare baseline.json --out candidate.json
```

Open the candidate report and search for **model snapshots**. The two-source question retrieves the image retention and snapshot rules. The default answerer quotes only the first. Its quote is supported, yet the answer is incomplete.

| Search | Precision@2 | Recall@2 | Exact answer | Flagged answers |
|---|---:|---:|---:|---:|
| BM25 | 40.0% | 73.3% | 11/16 | 0 |
| BM25 + concept vectors | 53.3% | 100% | 15/16 | 0 |

These are offline fixture results. [Ten fictional passages](manual.md) and [16 questions](cases.json) include four paraphrases, a two-source question and a question with no evidence. The vocabulary was written for this fixture. The scores measure regression behavior on known examples, not generalization.

```mermaid
flowchart TD
  A[Markdown passages] --> B[BM25 and concept index]
  C[Question and expected IDs] --> B
  B --> D[Top two passages]
  D --> E[Retrieval metrics]
  D --> F[First passage or local LLM]
  F --> G[Quote support and completeness]
  E --> H[JSON report]
  G --> H
  H --> I[Compare against baseline]
```

## Compare prompts or models

Start a local OpenAI-compatible chat server on port 11434 with a model already installed. Replace the model name below with the local identifier. No hosted API key is needed.

```bash
python evaluate.py --model llama3.2 --out before.json
echo 'Copy all relevant passages verbatim, one per line. If none, reply: Insufficient evidence.' > prompt.txt
python evaluate.py --model llama3.2 --prompt prompt.txt --compare before.json --out after.json
```

The adapter sends the question and retrieved text to localhost. The report records model name, prompt hash, usage and wall time. Optional `--rates INPUT OUTPUT` takes dollars per million tokens. Missing prices or model usage produce a null estimate. Offline extraction incurs zero API cost. Reports contain answers and questions, so keep private runs out of version control.

## Scoring and trade-offs

- Add passages under unique `## id` headings and supply JSON pairs of question and expected ID list via `--docs` and `--cases`. Use an empty list for abstention.
- Hybrid search combines 55% normalized BM25 with 45% cosine similarity over explicit binary concepts. This makes synonym matches auditable but requires domain vocabulary maintenance.
- Retrieval averages cover the 15 answerable questions. Precision divides by two even if fewer results return. Recall divides by expected source count.
- The answer contract requires one verbatim passage per line. Unsupported lines are flagged, including valid paraphrases. Exact correctness additionally requires every expected passage and no extra ones. This is a conservative hallucination check for extractive tasks.
- CI runs offline tests, compares both strategies and saves both reports. A newly wrong answer, newly unsupported answer or loss of recall fails comparison. The local model adapter is mocked in CI. For deployment, use a larger held-out corpus, repeat stochastic trials and validate the grader against human annotations.

## Independent QA benchmark

Run `pip install torch==2.7.0 -r requirements-eval.txt` then `python squad_eval.py`. The first run downloads [SQuAD v1.1 development data](https://rajpurkar.github.io/SQuAD-explorer/) (Rajpurkar et al.) and [FLAN-T5 Small](https://huggingface.co/google/flan-t5-small). Each retriever searches 500 randomly sampled passages for the same 100 questions (seed 42). The generator sees only the top passage, truncated to fit 512 tokens including the prompt.

The report separates top-two passage recall, normalized exact answer match and the share of predictions absent from the context. Absence is a diagnostic, not proof of hallucination. The packaging vocabulary stays frozen. This checks transfer to a different domain, with no guarantee that the public questions were unseen during model training.
