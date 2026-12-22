# Optional query complexity classifier

Set `ROUTER_USE_TRAINED=true` in the environment before starting GRAFT. Optionally set
`ROUTER_MODEL_PATH` to a custom JSON export. Leave the path unset for the bundled model.
The default is false. Loading is lazy, with successes and failures cached per path.
Restart after changing the artifact. Invalid files or parameters produce a warning
and use the existing rules. Explicit comparisons fail instead.

The model only chooses a tier. Both paths use the same depth override, module order,
intent checks and complex-query fallback. Confidence is the winning softmax probability
rounded to three decimals. It is uncalibrated and differs from rule confidence based
on distance to a threshold.

## Reproduce from the repository root

Use Python 3.11. The measured run used scikit-learn 1.9.1. Training is offline once
dependencies are installed. Runtime inference uses Python alone for the model math.

```powershell
python -m pip install -r requirements.txt
python -m pip install -e ".[router-training,dev]" "scikit-learn==1.9.1"
python -m scripts.train_router --validate
python -m scripts.train_router
python -m benchmark.router_evaluation
python scripts/index_sample_corpus.py
python -m benchmark.router_comparison
python -m benchmark.router_comparison --setup depth_always_0
python -m pytest tests/ --cov --cov-report=term-missing
ruff check .
ruff format --check .
mypy .
$env:ROUTER_USE_TRAINED="true"
python -m uvicorn api.main:app
```

Indexing needs the tokenizer vocabulary and MiniLM weights. Confirm the reported
provider is `sentence-transformers`. Run comparisons against a clean sample collection.
For the measured offline run, cache weights first and set `HF_HUB_OFFLINE=1` and
`OMP_NUM_THREADS=2`. The optional `--judge` uses the existing configured judge.
Results go to `.graft/router-evaluation.json` and `.graft/comparison-<setup>.json`.
The evaluation file includes each incorrect question, group, domain, label, prediction,
confidence, direction, classifier and a feature-based hypothesis for inspection.

## Labels and provenance

All complexity annotations and new questions are AI-authored, without human review.
The synthetic scenarios assume plausible documents. They have no retrieval ground
truth. Only the original benchmark measures answers against indexed evidence.

| Partition | Simple | Moderate | Complex | Records | Groups |
|---|---:|---:|---:|---:|---:|
| Training originals | 209 | 208 | 208 | 625 | 625 |
| Training including variants | 218 | 216 | 213 | 647 | 625 |
| Frozen test | 50 | 50 | 50 | 150 | 150 |

`data/router/train.jsonl` contains 603 synthetic originals, 20 queries from
`data/sample_docs/benchmark.jsonl`, five seeds from `benchmark/datasets.py` and 19 new
benchmark rewrites. The two TLS status questions, the TCP publication-year pair and
the architecture comparison pair share their respective groups. The 44 bank rows
therefore represent 22 groups. The source field tracks provenance even when a seed
or an existing benchmark question is itself a paraphrase.

Training record counts are research 93, computing 83, business 74, policy 70,
engineering 67, general 67, history 65, health 64 and manuals 64. The test file
has 15 questions per domain including 15 in the unseen arts domain. Frozen before
model selection, its canonical SHA-256 is
`f1eb4ee4f125faa02cc1bc8ded6d0551a56820021040d99dcb91e279ab23c81a`.

Simple means a lookup, including a printed total or a value identified by an RFC
number. Moderate means one calculation, comparison or limited synthesis. Complex
requires dependent steps, reconciliation or substantial evidence integration.
For example, subtracting two supplied BLEU values is moderate, while checking
discrepant experimental reports and explaining agreement requires multiple sources.
The TLS status pair assumes resolving requirements across versions. These judgments
can change with document structure. Labels do not come from heuristic predictions.

## Model and validation

`router/features.py` fixes the versioned order of 14 features. Character and word
counts, clause boundaries, coordinated requests and distinct operation categories
capture structure. Other indicators cover digits, arithmetic, comparison, multi-hop
and conflict intent, dependencies, lookup, synthesis and multiple sources. The
negation window and legacy patterns are shared. Task counts are approximations.
Repeated calculations can form two tasks within one operation category.

Fit StandardScaler and multinomial logistic regression with L2 regularization,
C=1 and seed 42. The near-balanced class distribution needs no class weighting.
No hyperparameter search was used. The JSON in `router/artifacts/complexity_v1.json`
stores versions, ordered names, labels, means, scales, coefficient rows, intercepts,
training metadata and a canonical dataset digest. The separate comparison export
in `.graft/router-comparison.json` excludes every bank family. Do not use the
deployment export for benchmark scores.

Five stratified group folds refit preprocessing and the classifier on each training
partition. Small uses only available bank families within each fold. All models
predict the same withheld rows. Selection uses cross-validation macro F1.
The learning curve at 25%, 50% and 100% of training groups gave macro F1 of
0.774, 0.780 and 0.810. This is one seeded curve, without uncertainty bounds.

| Variant | CV accuracy | CV macro F1 | Group accuracy | Consistent families | Test accuracy | Test macro F1 | Seen / arts accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rules | .356 | .293 | .358 | 8/19 | .287 | .216 | .289 / .267 |
| Small | .478 | .454 | .472 | 11/19 | .420 | .385 | .415 / .467 |
| Expanded | .810 | .810 | .816 | 10/19 | .820 | .819 | .815 / .867 |

Consistency requires every variant to receive the same prediction, even if wrong.
Test groups are singletons, so group accuracy equals accuracy and consistency is
undefined. Each matrix below uses rows for actual and columns for predicted tiers,
ordered simple, moderate, complex. P/R/F1 triples follow the same order.

| Model | Matrix rows | Per-class P/R/F1 | Under / over | Mean classifier ms |
|---|---|---|---|---:|
| Rules | 38,12,0 / 50,0,0 / 25,20,5 | .336/.760/.466 · 0/0/0 · 1/.100/.182 | .633 / .080 | .025 |
| Small | 41,8,1 / 40,9,1 / 36,1,13 | .350/.820/.491 · .500/.180/.265 · .867/.260/.400 | .513 / .067 | .054 |
| Expanded | 40,8,2 / 14,35,1 / 0,2,48 | .741/.800/.769 · .778/.700/.737 · .941/.960/.950 | .107 / .073 | .053 |

Expanded won on CV macro F1 but missed 27 test questions. Fourteen moderate
requests fell to simple, including implicit arithmetic such as translating an
invoice into yen. Two long single lookups rose to complex. Two complex planning
or inference requests fell to moderate. Shortcuts involving length, imperative
verbs and recurring synthetic phrasing remain plausible. A linear model cannot
directly represent all dependencies, and the same authoring process shaped both
splits. The held-out arts slice has only 15 cases. Keep use experimental pending
independent human labels and more natural paraphrase families.

## Paired retrieval benchmark

All nine sample PDFs were indexed with all-MiniLM-L6-v2. The runner verified
the labelled chunk IDs before using the same collection, top five retrieval,
specialists and default synthesis for both classifiers. Three warmed passes over
20 originals alternated execution order. The 60 observations per arm represent
20 questions. Training and JSON loading are outside the timer. The comparison
model used only 603 synthetic groups. No semantic judge was requested. The
uncached DeBERTa model triggered the existing contradiction heuristic.

| Setup | Router | Answer F1 | End-to-end ms | Routing ms | Modules | P@5 |
|---|---|---:|---:|---:|---:|---:|
| GRAFT | Rules | .1871 | 24.031 | .090 | 2.30 | .12 |
| GRAFT | Trained | .1903 | 22.910 | .143 | 2.00 | .13 |
| Depth 0 | Rules | .1791 | 23.006 | .087 | 2.30 | .14 |
| Depth 0 | Trained | .1791 | 22.069 | .145 | 2.00 | .14 |

JSON load took 0.136 ms for GRAFT and 0.130 ms for the ablation. Only the
TLS reconciliation question changed answer F1, and only the ConvS2S architecture
lookup changed P@5. Six questions used one fewer specialist, including an
average calculation where suppressing numeric reasoning may be undesirable.
Forcing leaf retrieval erased both quality differences. Timing is local and
sensitive to caching. These results do not establish a production speedup.
