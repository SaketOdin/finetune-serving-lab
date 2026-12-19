# Data card: `data/tickets`

## Summary

Synthetic English customer-support tickets for a fictional consumer-electronics and
subscriptions retailer, each labelled with 7 structured fields (schema:
[`ftl/schema.py`](../ftl/schema.py)). Generated deterministically by
[`ftl/data/templated.py`](../ftl/data/templated.py) - no API key, no personal data.

Rebuild / verify: `python -m ftl.data.build` / `python -m ftl.data.build --check` (CI runs the
check, and a unit test asserts the committed files equal a fresh build).

All numbers below are copied from the generated [`data/tickets/stats.json`](../data/tickets/stats.json).

## Composition

| Split | Rows | Templates | Notes |
|---|---|---|---|
| train | 359 | 18 | 3 templates per category |
| val | 120 | 6 | 1 held-out template per category |
| test | 115 | 6 | 1 *different* held-out template per category |

Generator settings: seed 13, 20 rows per template, 30 templates (5 per category), defect rate
8%.

Label distribution (test): categories 20 each except returns 15 (natural duplicates removed);
priority urgent 34 / low 32 / high 27 / medium 22; refund requested in 18 of 115.
Mean ticket length ~130 characters.

## Pipeline

1. **Generate** - templates filled with fictional names (20 first x 18 last), 15 fictional
   products, `ORD-######` ids, emails on reserved example domains (`example.com/.org/.net`,
   `mail.test`), a priority cue (8 phrasings, including none = `medium`) and a refund cue
   (including the negation "I don't want a refund, just a fix" = `false`).
2. **Inject defects** (8% of rows) so cleaning is exercised: exact duplicates, upper-cased /
   re-spaced copies, HTML entities, NBSP/tab noise, empty rows, invalid labels.
3. **Clean** ([`ftl/data/clean.py`](../ftl/data/clean.py)) - NFKC + HTML unescape + whitespace
   normalisation; length bounds (20-2000 chars); pydantic label validation; **grounding check**
   (every non-null string label must be a verbatim substring of the text - this is what drops
   hallucinated labels from LLM-generated data, and here drops the upper-cased copies); dedup on
   a case/whitespace/punctuation-insensitive key.
4. **Split** by held-out template (default) or randomly.

Cleaning on the shipped build: 642 raw rows -> 594 kept; dropped 27 duplicates, 8 invalid
labels, 7 ungrounded labels, 6 too short.

## Leakage

* Dedup runs *before* splitting.
* Test and val use templates that never appear in train, so the model must generalise to new
  phrasings, not recall memorised sentences. (A random split - `--split-strategy random` -
  shares templates across splits and will overstate quality.)
* Names, products and emails are drawn from shared pools, so the same *entity* can appear in
  train and test inside different sentences; this is intended (entities are copied, not
  memorised) but means the test does not measure generalisation to unseen product names.

## Known limitations (read before quoting results)

* **Synthetic and regular.** 30 templates is far less varied than real tickets. A regex +
  keyword baseline scores 100% exact match on this test set (66.7% on val) (see README "Results"), so this dataset mainly
  proves the pipeline end to end; it is not evidence that an LLM is needed for this exact data.
  More diverse data: `python -m ftl.data.build --claude-batches N` adds Claude-written tickets
  through the same cleaning/grounding pipeline.
* **Split quirks from template hold-out.** The val templates happen to contain no order IDs
  (val `order_id` null rate 100%) and the test templates rarely contain emails (null rate
  83%); per-field val metrics for those fields are therefore uninformative.
* English only; no typos/slang beyond what templates contain; no multi-issue tickets.
* Priority labels follow simple cue phrases, which real customers don't.

## Intended use

Teaching/benchmarking the fine-tune -> serve -> evaluate loop for structured extraction. Not
for training production support systems without real (anonymised) data.

## Privacy and licensing

All people, products and order IDs are fictional; email domains are reserved for
documentation (RFC 2606 / RFC 6761). Released under the repository's MIT licence.
