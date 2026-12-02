# Smart tag

Small service to recommend tags to daily todo items, including tasks, events, reminders, records.

Well designed interface, easy swap to different methods (content filtering, collaborative
filtering, ml methods, deep learning methods, generative methods).

## Application situation

Joy creates a new task: title: "Finish 10-601 HW2 programming part", date and time:
"2026-12-2 19:00 (tonight)".
Model recommends tags such as "homework", "school", "ddl-soon", ...

## Quality

Relevance and variety.

---

## Quick start

```bash
uv sync                                   # create .venv with runtime + dev deps
uv run pytest -q                          # tests
uv run smart-tag bench                    # benchmark all methods -> results/temporal.md
uv run smart-tag train --method hybrid --out models/hybrid.joblib
uv run smart-tag recommend "Finish 10-601 HW2 programming part" \
    --model models/hybrid.joblib --start 2026-12-02T19:00 --now 2026-12-02T10:00
uv run smart-tag serve --model hybrid=models/hybrid.joblib   # http://127.0.0.1:8000/docs
```

Optional extras: `uv sync --extra embed` (sentence-transformers, for `embed-knn`) and
`uv sync --extra llm` (Anthropic SDK, for `llm`).

## Layout

```
src/smart_tag/
  schema.py            Item, Context, TagSuggestion, normalize_tag
  features.py          text cleaning, time/context features, TF-IDF builder, tag similarity
  recommenders/
    base.py            Recommender ABC + registry (register / create / available)
    baselines.py       popular, user-popular
    rules.py           rules (keyword lexicon + time rules; zero training data)
    content.py         tfidf-knn (content filtering)
    collaborative.py   user-knn (collaborative filtering), context-lift (time patterns)
    learned.py         linear (one-vs-rest logistic regression), mlp (neural net)
    generative.py      embed-knn (sentence embeddings), llm (Claude, retrieval-grounded)
    ensemble.py        hybrid (score / rank fusion), mmr (diversity re-ranking)
  data/                synthetic generator, JSONL io
  benchmark/           splits, metrics, runner, markdown/json report
  service/app.py       FastAPI app
  model_io.py          save / load fitted models
  cli.py               smart-tag command
tests/
results/               committed benchmark reports
```

## The interface

Everything speaks one small contract:

```python
class Recommender(ABC):
    def fit(self, items: Sequence[Item]) -> Self: ...
    def score(self, item: Item, ctx: Context) -> dict[str, float]: ...  # candidates -> score
    def update(self, item: Item) -> None: ...                           # optional online learning
    def recommend(self, item, k=5, ctx=None) -> list[TagSuggestion]:    # shared, don't override
        ...  # drops tags already on the item / excluded / outside ctx.candidates, sorts, top-k
```

* **Item** — `user_id, kind (task|event|record|reminder), title, notes, location,
  created_at, start (due/start/fire time), end, tags`. Only `title` is required.
* **Context** — request-time info that is not part of the item: `now` (needed for
  "ddl-soon"-style tags), `exclude`, `candidates`.
* Methods are created by name: `smart_tag.create("tfidf-knn", k=20)`. Adding a method is
  one class with `@register("name")`; it then works in the benchmark, CLI and service.
* Composition is just more recommenders: `create("hybrid", components={"linear": 1,
  "tfidf-knn": 0.5})`, `create("mmr", base="hybrid", lam=0.7)`.

```python
from smart_tag import Item, Context, create
from smart_tag.data import generate

rec = create("hybrid").fit(generate())
rec.recommend(Item(title="Finish 10-601 HW2 programming part", user_id="u001",
                   start="2026-12-02T19:00"), k=5, ctx=Context(now="2026-12-02T10:00"))
```

### HTTP API

| endpoint | purpose |
|---|---|
| `POST /v1/recommend` | `{item, k, model?, now?, exclude?, explain?}` → `{tags: [{tag, score, source}], model, latency_ms, explanation?}` |
| `POST /v1/recommend/batch` | many items at once |
| `POST /v1/feedback` | `{item (final tags), suggested}` → accepted / rejected / added; updates every loaded model online; tags a user dismisses 3× (never accepted) are muted for that user |
| `GET /v1/stats` | online acceptance rate (≈precision), coverage of final tags (≈recall), any-accepted rate (≈hit rate) per model |
| `GET /v1/models`, `GET /health` | introspection |

Serve several models at once (`--model a=... --model b=...`) and pick one per request
with `model` to A/B test methods in the app; `/v1/stats` then compares them on real usage.

## Methods

| name | family | idea |
|---|---|---|
| `popular` | baseline | global tag frequency |
| `user-popular` | baseline | the user's own tag frequency (per kind), smoothed |
| `rules` | knowledge-based | regex lexicon + "ddl-soon"/"weekend" rules; no training data → cold-start fallback |
| `user-knn` | collaborative filtering | tag distributions of users similar to you |
| `context-lift` | pattern mining | lift of tags given urgency / daypart / weekend / kind / duration (per user) |
| `tfidf-knn` | content filtering | vote tags of the most similar past items; same-user neighbours weigh more |
| `linear` | ML | one-vs-rest logistic regression on TF-IDF + context + user prior |
| `mlp` | deep learning | TF-IDF→SVD + context → hidden layer → sigmoid per tag |
| `embed-knn` | pretrained embeddings | kNN over sentence-transformer vectors (+ optional zero-shot label similarity) |
| `llm` | generative | Claude, prompted with the user's vocabulary and the nearest past items as examples |
| `hybrid` | ensemble | weighted fusion of the above (scores or reciprocal ranks) |
| `mmr` | re-ranking | Maximal Marginal Relevance for variety; penalises near-synonyms ("hw" vs "homework") |

## Benchmark

`smart-tag bench [--data items.jsonl] [--methods a,b] [--config suite.json]
[--splits temporal,random,cold-user] [--sample N]`

**Splits**
* `temporal` (default, the realistic one) — for each user, the latest 20% of items are test.
* `random` — random 20% of items.
* `cold-user` — 20% of users held out entirely: how well do we serve a brand-new user?

**Metrics** (gold = the tags the user actually put on the item; existing tags are removed
from the query)
* relevance: nDCG@5 (headline, with bootstrap 95% CI), P@1, F1@3, R@5, Hit@3, MRR
* variety: diversity@5 = 1 − mean pairwise tag similarity, where similarity is the cosine of
  co-occurrence profiles (so synonyms count as redundant); catalog coverage
* cost: fit time, p50/p95 latency per item
* "unreachable gold tags" = share of test tags never seen in training — a ceiling no
  method that only reuses known tags can pass.

### Data

The user's app data isn't in this repo, so the benchmark defaults to a **synthetic
generator** (`smart_tag.data.synthetic`) that models the hard parts of real tagging:
34 intents with shared vocabulary, users mixing 1–3 personas, **personal tag aliases**
("hw" vs "homework"), tags derived from the text (course number, project, person),
**time-dependent tags** ("asap" when due < 48h, "weekend"), missing tags and noise.

To benchmark on real data, export items to JSONL (one `Item` per line, see
`smart_tag/data/io.py`) and run `smart-tag bench --data export.jsonl`.

### Results (synthetic, 40 users, ~5k items)

nDCG@5 (headline) per split; diversity@5 on the temporal split. The full tables (95% CIs,
P@1/F1@3/R@5/Hit@3/MRR, coverage, latency, per-kind breakdown) are in
[`results/temporal_random_cold-user.md`](results/temporal_random_cold-user.md).

| method | temporal | random | cold-user | diversity@5 | fit s | p50 ms |
|---|---|---|---|---|---|---|
| popular | 0.188 | 0.192 | 0.168 | 0.82 | 0.0 | 0.04 |
| user-popular | 0.622 | 0.642 | 0.168 | 0.76 | 0.0 | 0.05 |
| rules | 0.515 | 0.523 | 0.495 | 0.79 | 0.0 | 0.03 |
| user-knn | 0.627 | 0.638 | 0.258 | 0.75 | 0.0 | 0.04 |
| context-lift | 0.545 | 0.539 | 0.307 | 0.74 | 0.0 | 0.23 |
| tfidf-knn | 0.836 | 0.849 | 0.709 | 0.64 | 0.2 | 2.9 |
| tfidf-knn (no personalisation) | 0.770 | 0.779 | 0.709 | 0.65 | 0.2 | 3.1 |
| **linear** | **0.919** | **0.933** | 0.695 | 0.75 | 5.4 | 1.0 |
| linear (no user features) | 0.779 | 0.785 | 0.706 | 0.67 | 4.7 | 1.0 |
| mlp | 0.916 | 0.924 | **0.730** | 0.68 | 5.3 | 2.3 |
| hybrid | 0.908 | 0.923 | 0.693 | 0.71 | 5.2 | 4.6 |
| hybrid (rrf) | 0.911 | 0.920 | 0.705 | 0.68 | 5.5 | 4.4 |
| hybrid + mmr | 0.901 | 0.914 | 0.665 | **0.87** | 5.6 | 4.2 |

`embed-knn` and `llm` are implemented and unit-tested (the LLM with a fake client) but
were not benchmarked here: this environment cannot download Hugging Face models and has
no Anthropic credentials. Run them with
`uv sync --extra llm && smart-tag bench --methods linear,llm --sample 200`
(every `llm` prediction is a paid API call, so use `--sample`).

**What the numbers say**

* **Personalisation is the biggest lever.** Adding per-user signals takes linear from
  0.78 → 0.92 and tfidf-knn from 0.77 → 0.84: users name things differently ("hw" vs
  "homework") and only per-user history reveals that.
* **A linear model is the best single method** for users with history; the MLP is
  statistically tied (CIs overlap) and slightly better for brand-new users.
* **Hybrid fusion did not beat linear** here, and a weight sweep on a validation split
  carved from the training data agreed (linear alone was best). The default `hybrid` is
  kept because it is more robust to components failing and can explain itself
  (`explain: true`), but `linear` is the recommended production default for now.
* **Variety costs little.** MMR raises diversity@5 from 0.71 → 0.87 for −0.007 nDCG@5,
  and removes near-synonym lists like `homework, hw, assignment`. Worth turning on
  for the UI.
* **Cold start** is where everything drops (best 0.73). `rules` needs no data at all and
  still gets 0.50, a reasonable fallback for the first few items of a new user.

**Caveats.** Synthetic data is easier than real data (templated titles), and the
`rules` lexicon and the generator were written by the same person, so `rules` is
flattered. Use these numbers to compare methods with each other; they are not an
estimate of real-world accuracy. Re-run on exported app data before choosing a default.
