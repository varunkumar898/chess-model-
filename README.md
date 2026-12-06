# Hybrid Neural + Stockfish Chess Engine

A chess AI project combining a neural policy network (trained on 2200+ rated human games) with shallow Stockfish verification, targeting **2100–2300 Elo** with a configurable strength dial. Designed to run end-to-end on free **Google Colab** and **Kaggle** GPUs with Google Drive persistence and auto-resume.

---

## Repository Structure

```
chess-model/
├── data/
│   ├── raw/            # Streamed .pgn.zst / .pgn source archives (gitignored)
│   ├── processed/      # Sharded training/val/test tensors (500k positions/shard)
│   └── opponent/       # Downloaded opponent games & prep report
├── src/
│   ├── config.yaml     # Central configuration (paths, model, training, Stockfish)
│   ├── encoding.py     # Board tensor (8x8x18) & UCI move vocabulary encoding
│   ├── data_pipeline.py# Streaming .pgn.zst parser, filters, game-level split, sharding
│   ├── model.py        # Configurable Transformer / ResNet policy network (10M/25M/50M)
│   ├── train.py        # Mixed-precision training, grad accum, Drive checkpointing
│   ├── evaluate.py     # Elo estimation vs random mover & Stockfish UCI_LimitStrength
│   ├── engine.py       # Top-K policy + shallow Stockfish verification & strength dial
│   ├── opponent_analysis.py # Chess.com / Lichess game fetcher & weakness report
│   └── lichess_bot.py  # Lichess BOT API runner with per-move PGN logging
├── notebooks/
│   ├── colab_train.ipynb   # Google Colab end-to-end pipeline
│   └── kaggle_train.ipynb  # Kaggle GPU end-to-end pipeline
├── checkpoints/        # Model & optimizer checkpoints (synced to Drive)
├── logs/               # Training metrics, Elo progression plots, match PGNs
├── tests/              # Unit tests for encoding & data pipeline
├── requirements.txt
└── README.md
```

---

## Quickstart (Google Colab)

1. Open `notebooks/colab_train.ipynb` in Google Colab and select a **GPU runtime** (`T4` or `L4`).
2. Add any secrets (e.g., `LICHESS_API_TOKEN`) in Colab's **Secrets** sidebar (`userdata.get('LICHESS_API_TOKEN')`).
3. Run the **Phase 1: Setup** cell:

```python
# 1. Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# 2. Clone or pull repo
!git clone https://github.com/varunkumar898/chess-model-.git /content/chess-model || (cd /content/chess-model && git pull)
%cd /content/chess-model

# 3. Install Python dependencies & Stockfish
!pip install -q -r requirements.txt
!apt-get update -qq && apt-get install -y -qq stockfish

# 4. Load secrets safely (never hardcode API keys)
import os
from google.colab import userdata
try:
    os.environ["LICHESS_API_TOKEN"] = userdata.get("LICHESS_API_TOKEN") or ""
except Exception:
    print("LICHESS_API_TOKEN secret not set yet (only needed for Phase 7).")

# 5. Verify GPU & Stockfish
import torch, shutil
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
print("Stockfish binary:", shutil.which("stockfish") or "/usr/games/stockfish")
```

---

## Pipeline Phases & Run Order

| Phase | Description | Expected Runtime | Status |
|---|---|---|---|
| **1. Setup** | Repo structure, `config.yaml`, `requirements.txt`, Colab/Kaggle setup | ~2 min | Done |
| **2. Data Pipeline** | `encoding.py`, `data_pipeline.py`, unit tests, 1M tiny set -> 25M set | ~5 min (1M) / ~2h (25M) CPU | Done |
| **3. Baselines** | `evaluate.py` vs random & Stockfish (1400–2200 Elo) | ~5–10 min CPU | Done |
| **4. Policy Model** | `model.py` (10M/25M/50M) & `train.py` with auto-resume | ~2–4h (10M) on T4 GPU | Done |
| **5. Hybrid Search** | `engine.py` (Top-K + Stockfish verification + strength dial) | ~15 min calibration | Done |
| **6. Opponent Prep** | `opponent_analysis.py` & opening-book bias | ~3 min CPU | Done |
| **7. Match Setup** | `lichess_bot.py` (BOT account) + PGN logging + `demo_ui.py` | Live match | Done |

---

## Troubleshooting

- **Colab disconnects during training**: Re-run the setup cell and `train.py` — it automatically resumes from the latest checkpoint in Google Drive (`/content/drive/MyDrive/chess-ai/checkpoints`).
- **Stockfish not found**: On Ubuntu/Colab, `apt-get install stockfish` places the binary at `/usr/games/stockfish`. Set `stockfish.path` in `src/config.yaml` if your binary is elsewhere.
- **Out of memory (OOM) on T4 (16 GB)**: Lower `training.batch_size` (e.g., from `256` to `128`) and increase `training.grad_accum_steps` (e.g., from `4` to `8`) in `src/config.yaml` to preserve the effective batch size.
