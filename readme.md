# Smart tag

Small library to recommend tags to daily todo items, including tasks, events, reminders, records.

Well designed interface, easy swap to different methods (content filtering, collaborative
filtering, ml methods, deep learning methods, generative methods).

## Application situation

Joy creates a new task: title: "Finish 10-601 HW2 programming part", date and time:
"2026-12-2 19:00 (tonight)".
Model recommends tags such as "homework", "school", "ddl-soon", ...

## Quality

Relevance and variety.

---

## Use it from procday

Add it as a dependency (core deps: numpy, scipy, scikit-learn, pydantic, joblib):

```bash
uv add "smart-tag @ git+https://github.com/manager-he/smart-tag@structure"   # or: uv add ../smart-tag
```

```python
from datetime import datetime
from smart_tag import Item, Tagger

# once, offline: train on exported history and save
tagger = Tagger.train(history_items, method="mmr", base="linear")   # linear + variety
tagger.save("models/tagger.joblib")

# in the app
tagger = Tagger.load("models/tagger.joblib")
item = Item(user_id="joy", kind="task", title="Finish 10-601 HW2 programming part",
            start=datetime(2026, 12, 2, 19))
suggestions = tagger.suggest(item, k=5, now=datetime.now())   # [TagSuggestion(tag, score, source)]

# when the user saves the item with their final tags
tagger.feedback(item.model_copy(update={"tags": ["hw", "10-601"]}),
                suggested=[s.tag for s in suggestions])
tagger.save("models/tagger.joblib")   # keeps what it learned + feedback stats
```

`Tagger` is thread-safe. `feedback()` updates the model with the final tags (methods
that support online updates: knn, popularity, context-lift, hybrid parts), mutes tags a
user has dismissed 3 times and never accepted, and records live quality in
`tagger.stats` (`acceptance_rate` ≈ precision, `coverage_of_final` ≈ recall,
`any_accepted_rate` ≈ hit rate). Models that don't learn online (linear, mlp) should
be retrained periodically, e.g. nightly with `Tagger.train`.

Only load model files you created yourself: they are pickles.

## Development

```bash
uv sync                                   # .venv with runtime + dev deps (incl. the CLI)
uv run pytest -q
uv run smart-tag bench --splits temporal,random,cold-user   # -> results/*.md, *.json
uv run smart-tag train --method linear --out models/linear.joblib
uv run smart-tag recommend "Finish 10-601 HW2 programming part" \
    --model models/linear.joblib --start 2026-12-02T19:00 --now 2026-12-02T10:00
```

Optional extras: `cli` (typer, for the `smart-tag` command), `embed`
(sentence-transformers, for `embed-knn`) and `llm` (Anthropic SDK, for `llm`).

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
  data/                synthetic generator, MS-LaTTE loader, JSONL io
  benchmark/           splits, metrics, runner, markdown/json report
  tagger.py            Tagger: load / suggest / feedback / save (what the app uses)
  model_io.py          save / load fitted models
  cli.py               smart-tag command
tests/
benchmarks/            method suites (JSON) for smart-tag bench --config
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
  one class with `@register("name")`; it then works in the benchmark, CLI and `Tagger`.
* Composition is just more recommenders: `create("hybrid", components={"linear": 1,
  "tfidf-knn": 0.5})`, `create("mmr", base="hybrid", lam=0.7)`.

```python
from smart_tag import Item, Context, create
from smart_tag.data import generate

rec = create("hybrid").fit(generate())
rec.recommend(Item(title="Finish 10-601 HW2 programming part", user_id="u001",
                   start="2026-12-02T19:00"), k=5, ctx=Context(now="2026-12-02T10:00"))
```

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

Two datasets, which complement each other:

| | real text | users / personal vocab | timestamps / due times | size |
|---|---|---|---|---|
| **MS-LaTTE** (real) | ✅ | ❌ | ❌ | 8,255 tagged tasks, 84 tags |
| **synthetic** (generated) | templated | ✅ | ✅ | ~5k items, 40 users |

**MS-LaTTE** — [Microsoft's dataset](https://github.com/microsoft/MS-LaTTE) of 10,101
real, anonymised to-do tasks (CDLA-Permissive-2.0; cite Jauhar et al. 2021,
arXiv:2111.06902). It has no tags as such; `smart_tag.data.mslatte` derives four tag
*families* from its annotations:

* `list` — the list title mapped to 19 categories (`homework` → school,
  `camping packing list` → camping + packing); generic lists ("default list", "to do",
  weekday names, …) give no tag.
* `location` — at-home / at-work / out, when a majority of annotators agree on exactly one.
* `place` — 56 public place types (grocery, bank, pharmacy, …), majority vote.
* `time` — weekday / weekend and part of day, only when one value clearly wins (most tasks
  are "weekday" for somebody, which would be a free, meaningless hit).

Tasks with no derived tag are dropped. No users or timestamps → only the `random` split.

```bash
git clone --depth 1 https://github.com/microsoft/MS-LaTTE ../ms-latte
uv run smart-tag import-mslatte ../ms-latte/MS-LaTTE.json --out data/mslatte_all.jsonl
uv run smart-tag bench --data data/mslatte_all.jsonl --config benchmarks/mslatte.json \
    --splits random --out results/mslatte_all
# one family only: --families list   (or location / place / time)
```

**Synthetic** — `smart_tag.data.synthetic` generates what MS-LaTTE lacks: 34 intents with
shared vocabulary, users mixing 1–3 personas, **personal tag aliases** ("hw" vs
"homework"), tags derived from the text (course number, project, person),
**time-dependent tags** ("asap" when due < 48h, "weekend"), missing tags and noise.

To benchmark on procday data, export items to JSONL (one `Item` per line, see
`smart_tag/data/io.py`) and run `smart-tag bench --data export.jsonl`.

### Results: MS-LaTTE (real tasks, random 80/20 split)

nDCG@5 (95% CIs and all other metrics in `results/mslatte_*/random.md`):

| method | all tags | list | location | place | time |
|---|---|---|---|---|---|
| popular | 0.512 | 0.677 | 0.807 | 0.290 | 0.749 |
| rules | 0.006 | 0.039 | 0.000 | 0.000 | 0.000 |
| tfidf-knn | 0.670 | 0.757 | 0.891 | **0.728** | 0.806 |
| linear | 0.673 | **0.762** | 0.899 | 0.695 | 0.809 |
| mlp | 0.663 | 0.730 | 0.885 | 0.712 | 0.799 |
| hybrid (linear + mlp + knn) | **0.682** | **0.762** | **0.900** | **0.728** | **0.814** |
| mmr over linear | 0.655 | 0.735 | 0.899 | 0.697 | 0.807 |

* On real text, the **hybrid is best**, by a small margin over linear. On synthetic data
  it wasn't; real data is noisier, so averaging models helps.
* **Place** is where content matters most (0.29 → 0.73); kNN does best there because
  the place types are many and rare, and kNN copies tags from look-alike tasks.
* **Location and time** have only 3 and 6 labels, so popularity alone already scores
  0.75–0.81; models add about +0.06–0.09.
* **rules scores ~0**: its lexicon was written for the synthetic vocabulary, which
  confirms that its synthetic score was flattered. Lexicons don't transfer; learned
  methods do.
* `mmr` lowers nDCG@5 more here (−0.02 to −0.03) than on synthetic data.
  Use it only if the UI really needs variety.
* Not run: `embed-knn` (couldn't download a model in this environment), which is
  the most promising next step for short real titles, and `llm` (paid API).

### Results: synthetic (40 users, ~5k items)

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
  (`Hybrid.explain()`), but `linear` was the best single method here. On real MS-LaTTE text the hybrid
  wins (see above), so neither result alone settles the default.
* **Variety costs little.** MMR raises diversity@5 from 0.71 → 0.87 for −0.007 nDCG@5,
  and removes near-synonym lists like `homework, hw, assignment`. Worth turning on
  for the UI.
* **Cold start** is where everything drops (best 0.73). `rules` needs no data at all and
  still gets 0.50, a reasonable fallback for the first few items of a new user.

**Caveats.** Synthetic data is easier than real data (templated titles), and the
`rules` lexicon and the generator were written by the same person, so `rules` is
flattered. Use these numbers to compare methods with each other; they are not an
estimate of real-world accuracy. Re-run on exported app data before choosing a default.
