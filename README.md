# rag-recall-check

Independent demo, not affiliated with Nortal.

A small Python script that measures how well a keyword retriever (BM25) finds the right document for a question. It prints Recall@k and MRR, split by question type, and lists the questions where the right document never showed up.

I wrote it after reading a job ad for a forward deployed engineer role. That kind of work means putting a search-backed assistant in front of a business team, and the first question is usually "does it find the right policy?". This checks that on a labelled set before anyone argues about it.

## Run it

Python 3.9+, no dependencies.

```
python -m recallcheck              # plain BM25
python -m recallcheck --stem       # with a crude suffix stemmer
python -m recallcheck -k 1 --json  # stricter cutoff, machine-readable output
```

Your own data: pass `--corpus` and `--queries`. Both are JSON Lines. A corpus line is `{"id": "doc-1", "text": "..."}`. A query line is `{"id": "q1", "kind": "keyword", "query": "...", "gold": ["doc-1"]}`. `kind` is a free label used for the split.

## Sample output

The data in `data/` is made up for this demo: 18 short policy snippets (finance, legal, communications, content, sales, IT) and 14 questions. It is example data, not anything from a real company.

```
queries=14  Recall@3=0.50  MRR=0.50
  keyword     Recall@3=1.00
  paraphrase  Recall@3=0.12
zero-recall queries: q7, q8, q9, q10, q11, q13, q14
```

With `--stem`, paraphrase Recall@3 goes from 0.12 to 0.38. The six keyword questions are found either way.

So on this set, BM25 handles questions that reuse the document's words and fails on questions that rephrase them. A stemmer helps a little. Closing the rest of the gap needs something that matches meaning, such as embeddings or a query rewrite step, and this demo does not include one.

## What was tested

- 12 automated tests, run offline with pytest and in GitHub Actions: tokenizer, BM25 ranking, Recall@k and MRR arithmetic, error on unknown gold ids, consistency of the sample data, the keyword and paraphrase numbers above, and the command line `--json` output.
- Run on my Mac and in CI on Python 3.12.

## What was not tested

- Real documents. The sample corpus is tiny and invented, so the numbers show the method, not how any production system would score.
- Embedding or hybrid retrieval. Not implemented.
- Large corpora and speed. BM25 here is a plain Python loop over every document.
- Languages other than English. The stemmer and stopword list are English only.
- Statistical significance. With 14 questions, one question moves Recall by about 7 points.

MIT license for the code. No data from any company is included.
