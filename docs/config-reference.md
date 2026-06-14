# Configuration Reference

All options are set in a TOML file (default: `configs/game.toml`) passed to the game via `--config`.

---

## `[game]` section

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `seed` | int | _(none)_ | RNG seed for reproducible board layout. Omit for a random game. |
| `verbose` | bool | `false` | Print turn-by-turn clues and guesses to stdout. |

---

## `[red]` and `[blue]` sections

Both teams share the same set of keys. Each section configures that team's spymaster and operative agents.

### General

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `agent` | string | `"dumb"` | Agent type. Supported values: `"word2vec"`, `"dumb"`. |

### Word2Vec agent options

Only relevant when `agent = "word2vec"`.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `model_path` | string | _(required)_ | Path to a saved `.kv` file, or a gensim downloader model name (e.g. `"word2vec-google-news-300"`). Downloaded automatically on first run and cached locally. |
| `candidate_word_list` | string | `"data/words.txt"` | Path to the newline-separated list of candidate clue words. Words not in the model vocabulary are filtered out at startup. |
| `center_method` | string | `"mean"` | How to compute the cluster centroid. `"mean"`: simple average. `"weighted_mean"`: inverse-distance weighted average (reduces influence of outliers). |
| `similarity_metric` | string | `"cosine"` | Similarity measure between vectors. `"cosine"`: cosine similarity (scale-invariant). `"euclidean"`: negative Euclidean distance. |
| `use_faiss` | bool | `false` | Use a FAISS index for fast approximate nearest-neighbour search when retrieving top-k candidate clues. Requires `faiss` to be installed. |
| `top_k_candidates` | int | `100` | Number of candidate clue words to score per cluster/subset iteration. Higher values increase recall at the cost of speed. |
| `max_clue_words` | int | _(none)_ | Truncate the candidate word list to the first N entries after loading. Useful for faster iteration during development. |
| `max_clue_count` | int | _(none)_ | Cap the count returned by the spymaster. If the computed count exceeds this value it is clipped. |

### Extended cluster strategy

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `use_extended_clusters` | bool | `false` | Enable the extended cluster strategy. Before falling back to smaller clue counts, the spymaster tries adding non-team board words (decoys) to the cluster centroid. This can reveal clue words that are unreachable from the pure team centroid. The decoys are never guessed: since the cluster covers all remaining team words, the game ends after those n guesses before the operative reaches any decoy at position n+1. |
| `max_decoy_words` | int | `3` | Maximum number of non-team board words to add to the cluster (k iterates from 1 to this value). Higher values explore more combinations but are slower. Only relevant when `use_extended_clusters = true`. |

#### How the extended cluster strategy works

1. The spymaster first attempts to find a clue covering **all** remaining team words normally.
2. If no valid clue is found and `use_extended_clusters = true`, for k = 1..`max_decoy_words`:
   - Every combination of (all team words + k non-team board words) is tried as a cluster.
   - The combined centroid is computed and used to retrieve new candidate clues.
   - A candidate is accepted only if, when all board words are ranked by individual similarity to the clue, the team words occupy positions 1..n and the decoys occupy positions n+1..n+k (no decoy sneaks into the top-n).
   - The returned count is `n + k`, giving the operative enough guesses to clear all team words.
3. If extended clusters also fail, the spymaster falls back to the normal decreasing-n behaviour (n-1, n-2, ..., 1).

---

## Example `configs/game.toml`

```toml
[game]
# seed = 42
verbose = false

[red]
agent = "word2vec"
model_path = "word2vec-google-news-300"
center_method = "mean"
similarity_metric = "cosine"
use_faiss = false
top_k_candidates = 100
max_clue_count = 4
# max_clue_words = 10000
# use_extended_clusters = false
# max_decoy_words = 3

[blue]
agent = "word2vec"
model_path = "word2vec-google-news-300"
center_method = "mean"
similarity_metric = "cosine"
use_faiss = false
top_k_candidates = 100
max_clue_count = 4
# max_clue_words = 10000
# use_extended_clusters = false
# max_decoy_words = 3
```
