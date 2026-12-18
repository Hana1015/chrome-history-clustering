# chrome-history-clustering

Embed your Chrome and YouTube history with [EmbeddingGemma](https://ai.google.dev/gemma/docs/embeddinggemma), cluster it, and explore the result as a UMAP map.

## Pipeline

1. Import Chrome history (TSV export) and YouTube watch history (Google Takeout), aggregate by URL, and drop non-article pages.
2. Fetch page text with [trafilatura](https://github.com/adbar/trafilatura); X posts via the syndication API; YouTube via title and channel, optionally with subtitles. Fetching is resumable.
3. Embed with EmbeddingGemma-2 ONNX (q4, CPU): 768-dim, L2-normalized.
4. Cluster: PCA (768 to 50) -> kNN graph (k=20) -> SNN pruning -> Leiden, plus UMAP for display.
5. Label clusters by decoding cluster centroids back into the model vocabulary.

## Requirements

- Python >= 3.12, [uv](https://docs.astral.sh/uv/)
- CPU only

```sh
uv sync
```

## Input

### Chrome history (required)

Export your full history as TSV and save it as `data/history_raw.tsv`.

1. Install the [History Trends Unlimited](https://chromewebstore.google.com/detail/history-trends-unlimited/pnmchffiealhkdloeffcdnbgkdlmmpfc) Chrome extension.
2. Open the extension, go to the export/download page, and export the entire history as TSV.
3. Save the file as `data/history_raw.tsv` in the repository root.

The parser expects the extension's TSV layout: tab-separated, at least 8 columns per row, with the URL in column 1, the visit datetime in column 5, and the page title in column 8. Rows are aggregated per normalized URL (fragment dropped); non-http(s) URLs are skipped. If you export from another tool, convert it to this layout first.

### YouTube history (optional)

1. Go to [Google Takeout](https://takeout.google.com/), deselect everything, then select only "YouTube and YouTube Music".
2. Under its options, keep the history data (`watch-history.html`) and playlists.
3. Create the export, download the archive, and unpack it into `data/takeout/` so that `watch-history.html` is somewhere under that directory.
4. Run `scripts/parse_takeout.py` after `select_targets.py`; it merges watched and playlist videos into `data/targets.jsonl`, skipping videos already present.

### Model (required)

Download [onnx-community/embeddinggemma-2-ONNX](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX) into `model2/`, so that these files exist:

- `model2/onnx/model_q4.onnx`
- `model2/tokenizer.json`

```sh
uvx --from huggingface-hub hf download onnx-community/embeddinggemma-2-ONNX --local-dir model2
```

### Exclusions

Add your own university, company, and login-required domains to the exclusion list in `scripts/select_targets.py` before fetching, so private pages are never requested or embedded.

## Usage

```sh
uv run python scripts/parse_history.py    # TSV -> data/urls.jsonl
uv run python scripts/select_targets.py   # -> data/targets.jsonl
uv run python scripts/fetch_texts.py      # fetch text (resumable)
uv run python scripts/embed_texts.py      # embed (resumable)
uv run python scripts/cluster.py          # PCA -> kNN/SNN -> Leiden + UMAP
```

Optional extras: YouTube subtitle integration (`scripts/fetch_subtitles_ytdlp.py`, `scripts/run_subs_pipeline.sh`), centroid decoding (`scripts/invert_vocab.py`, `scripts/contrast_decode.py`), marker words (`scripts/markers_vocab.py`), and SAE experiments (`uv sync --extra sae`). The `cluster_*` / `labels_*` / `apply_*_labels.py` scripts are experimental variants.
