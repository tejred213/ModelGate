# Curator: dataset hygiene

## Elevator pitch

> Curator is a dataset hygiene tool. It removes exact and near duplicates, finds and redacts
> emails, phone numbers and names, and catches test examples that leaked into training data.
> It then makes a reproducible, label-stratified train/val/test split and writes a manifest
> recording exactly how many of each problem it found.

## The problem

Duplicates silently overweight some examples. PII in training data is a liability. The most
damaging problem is a copy of a benchmark example in the training set, which inflates every
score measured on that benchmark. These problems are easy to introduce and invisible in a
loss curve. Curator makes each one a counted number in a versioned manifest, so "the data is
clean" becomes a claim you can check and diff.

## Commands

```bash
python examples/sample_data.py

# A directory of JSONL files (test.jsonl is a frozen benchmark -> pinned to the test split).
modelgate curate examples/data/raw --out dataset.json --ratios 0.9,0.1,0 \
    --expect examples/data/raw/ground_truth.json
```

| Flag | Default | Meaning |
|---|---|---|
| `--text-field / --label-field / --id-field` | `text / label / id` | record schema |
| `--ratios` | `0.8,0.1,0.1` | train,val,test split of *unpinned* records |
| `--seed` | `0` | split seed |
| `--near-threshold` | `0.8` | char-5-shingle Jaccard threshold for near-duplicates |
| `--ngram / --containment` | `8 / 0.5` | leakage: share of a held-out example's word 8-grams found in one record |
| `--no-redact` | redact on | count PII but leave the text untouched |
| `--no-stratify` | stratify on | random rather than label-stratified splits |
| `--strata-field` | none | also report this field's distribution |
| `--eval-set PATH` | none | external benchmark JSONL that must not appear in train/val (repeatable) |
| `--expect FILE` | none | JSON of expected counts; exit 1 on mismatch (a regression test for your data pipeline) |

Pinned splits: files named `train / val / valid / validation / dev / test / eval .jsonl`, or
records that carry a `split` field, keep their split. Everything else is split by seed.

## Sample output

`examples/sample_data.py` injects 14 exact duplicates, 9 near duplicates, 14 PII items
(6 emails, 5 phones, 3 names) and 8 copies of frozen-test examples into the training pool
(5 exact, 3 embedded in a longer review). Curator's report matches that ground truth exactly:

```text
Curator - 1331 raw records from examples/data/raw (reviews.jsonl: 1131, test.jsonl: 200 pinned->test)
check             found  removed  detail
----------------  -----  -------  -------------------------------------------------------------
exact duplicates  14     14       identical after normalisation
near duplicates   9      9        char-5-shingle Jaccard >= 0.8
pii               14     0        6 emails, 5 phones, 3 names in 14 records (redacted)
leakage           8      8        held-out examples copied into lower splits (exact 5, ngram 3)
records: 1331 -> 1300
splits: train 989 | val 111 | test 200  (seed 0, stratified by label)
labels: neg 0.269 | pos 0.731

expected          want  got  status
----------------  ----  ---  ------
exact_duplicates  14    14   ok
near_duplicates   9     9    ok
pii.emails        6     6    ok
pii.phones        5     5    ok
pii.names         3     3    ok
leakage           8     8    ok
all expected counts match
```

## How it works

The pipeline order is fixed:

1. **Dedupe within each group.** The unpinned pool and each pinned split are deduplicated
   separately, so a copy of a *test* example inside the training pool is reported as leakage
   rather than as a duplicate. *Exact*: identical text after NFKC, lowercasing, punctuation
   stripping and whitespace collapsing. *Near*: char-5-shingle Jaccard ≥ 0.8 against an
   earlier kept record. Near-duplicate search is **exact**, not MinHash: an all-pairs
   similarity join with prefix filtering (tokens ordered rarest-first, so only pairs that
   share a rare shingle are verified). In every case the first occurrence is kept.
2. **PII.** Regexes catch emails and NANP phone numbers (`(415) 555-0132`, `415.555.0132`,
   `+1 415 555 0132`, ...). Names are caught by a first-name gazetteer followed by a
   capitalised surname, which deliberately excludes ambiguous names such as May, June, Will
   and Mark. Matches become `[EMAIL]`, `[PHONE]` and `[NAME]`. Emails are matched first, so
   digits inside an address are never counted as a phone number.
3. **Split.** Each record's position comes from `sha256(seed, id)`, so its split does not
   depend on file order. Per-label cumulative rounding makes the counts add up exactly.
4. **Leakage.** The split hierarchy is external eval sets > test > val > train. A record in a
   lower split is removed if it is an exact normalised copy of a held-out example, or if it
   contains ≥ 50% of that example's word 8-grams. The held-out example is kept and the copy the
   model would train on is removed.

## Outputs

- `dataset.json` (`DatasetManifest`): source files and their hashes, split counts,
  `checks.dedupe` / `checks.pii` / `checks.leakage` with counts and example ids, label
  distribution (overall and per split), seed and parameters.
- `records.jsonl`: the cleaned records with every original field kept and `split` added.

`checks.leakage.eval_examples_in_train` counts held-out examples found in *any* less held-out
split, which includes val examples copied into train.

## Limitations

- PII detection is precise rather than exhaustive. It does not cover addresses, non-NANP phone
  formats, or names outside the gazetteer. Treat it as a tripwire, not a compliance
  guarantee.
- Near-duplicate detection is lexical. Paraphrases with low shingle overlap are not caught.
- The similarity join is exact but still quadratic on highly repetitive corpora. It is fine
  at the target scale (≤ ~100k short records).
