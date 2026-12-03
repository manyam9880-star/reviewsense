# ReviewSense – AI-Powered Fake News Detection (Streamlit Frontend)

A dark, glass-style AI dashboard for the ReviewSense project. It uses the **four trained models in
`ReviewSense_Artifacts/`** (RNN, LSTM, GRU, BiRNN) through the original `reviewsense_backend.py`.
Nothing is retrained, and no prediction or metric is invented: every number comes from the models,
the saved evaluation files or the app's own SQLite history.

## Pages

| Page | What it does |
|------|--------------|
| **Overview** | KPI cards, model comparison chart, best-model snapshot, recent analyses, 7-day activity, "Analyze News Now" |
| **AI News Analyzer** | Paste an article, choose a model (or the best model), get REAL/FAKE, confidence and probabilities, compare all 4 models |
| **Model Intelligence** | Accuracy, precision, recall, F1, ROC-AUC, PR-AUC charts and table, per-model deep dive, confusion matrices, ROC/PR curves, training curves |
| **Analysis History** | SQLite history with search, REAL/FAKE and model filters, date sorting, full details, delete, clear-all with confirmation, CSV export |
| **Dataset Explorer** | ISOT statistics, class distribution, cleaning funnel, split, data quality, length percentiles, EDA figures, insights |
| **How It Works** | Workflow diagram, real preprocessing steps, live preprocessing/tokenization demo, architecture, the four models |
| **About Project** | Problem, objectives, methodology, dataset, models, technologies, features, limitations, future work |

## Project structure

```
ReviewSense/
├── app.py                      # Streamlit entry point (sidebar navigation + page routing)
├── reviewsense_backend.py      # copy of the backend module from the artifacts (unchanged)
├── requirements.txt
├── README.md
├── .streamlit/config.toml      # dark theme and server settings
├── assets/
│   ├── logo.png
│   ├── make_logo.py            # regenerates logo.png
│   └── style.css               # custom glassmorphism theme
├── core/
│   ├── config.py               # paths, constants, model descriptions
│   ├── services.py             # backend integration, caching, predictions
│   ├── database.py             # SQLite history
│   ├── ui.py                   # reusable HTML components
│   └── charts.py               # Plotly charts
├── views/                      # one module per page
├── database/reviewsense.db     # created automatically on first start
└── ReviewSense_Artifacts/      # your original artifacts (models, preprocessing, results)
```

## Option A – Run in Google Colab (recommended)

1. Open `ReviewSense_Frontend.ipynb` in Google Colab (a CPU runtime is enough).
2. **Runtime → Run all**.
3. When asked, upload `ReviewSense_Artifacts.zip` (or put it in `/content` first).
4. The last setup cell prints a public **`https://….trycloudflare.com`** link. Open it.
   The first page load takes about 20–60 seconds while the four models load.

## Option B – Run on your computer

```bash
# 1. Unzip the project (it already contains ReviewSense_Artifacts/)
cd ReviewSense

# 2. Create a virtual environment (Python 3.10 – 3.13)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install the dependencies
pip install -r requirements.txt

# 4. Start the app
streamlit run app.py
```

If you only have the original `ReviewSense_Artifacts.zip`, extract it **inside** the `ReviewSense/`
folder so that the path `ReviewSense/ReviewSense_Artifacts/models/lstm_model.keras` exists.
Do not rename the folders inside it.

## Configuration (optional environment variables)

| Variable | Default | Purpose |
|----------|---------|---------|
| `REVIEWSENSE_ARTIFACTS_DIR` | `./ReviewSense_Artifacts` | Location of the artifacts |
| `REVIEWSENSE_DB_PATH` | `./database/reviewsense.db` | SQLite history file |
| `REVIEWSENSE_TIMEZONE` | server time zone | Time zone for displayed times, e.g. `Asia/Kolkata` |

## How a prediction is made

1. The article goes to `reviewsense_backend.predict_news()`.
2. `preprocess_text()` applies exactly the training cleaning (stopword list saved in `preprocessing_config.json`).
3. The saved Keras tokenizer converts words to IDs; sequences are padded to 300 (pre-padding, post-truncation).
4. The chosen `.keras` model outputs P(FAKE). The label is FAKE when P(FAKE) ≥ 0.5; P(REAL) = 1 − P(FAKE).

The tokenizer and models are loaded once per server process (`st.cache_resource` plus the backend's own
cache). Each successful analysis is stored in SQLite (UTC time, article text up to 20,000 characters,
label, confidence, both probabilities and the model). "Compare all 4 models" results are shown but not stored.

> ReviewSense gives a model-based classification of writing style. It is not a fact-checking service.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| "Some backend artifacts are missing" | Extract the ZIP so that `ReviewSense_Artifacts/models/`, `preprocessing/` and `results/` sit next to `app.py`. |
| `ValueError` / error while loading a `.keras` model | Use the same versions as training: `tensorflow==2.21.0`, `keras>=3.13.2`. |
| `ModuleNotFoundError: keras.src.legacy…` when loading the tokenizer | Install Keras 3 (`pip install "keras>=3.13.2"`). |
| Icons appear as words (e.g. "home") | The browser could not load Google Fonts; check the internet connection and reload. |
| First page load is slow | Normal: TensorFlow and four models are loading. Later pages are fast. |
| Colab link stops working | The Colab runtime stopped or disconnected. Re-run the launch cells to get a new link. |
| History disappeared in Colab | Colab files are temporary. Use the notebook's "Save history to Google Drive" option or download the project ZIP. |
| Port 8501 already in use (local) | `streamlit run app.py --server.port 8502` |
