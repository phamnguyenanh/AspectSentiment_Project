# Vietnamese ABSA with PhoBERT and Multi-Task Learning

This project implements a full Aspect-Based Sentiment Analysis (ABSA) pipeline for Vietnamese restaurant reviews using PhoBERT and multi-task learning. It includes preprocessing, automatic annotation with LLMs, training, evaluation, and analysis notebooks.

## Project Structure

- `config/` configuration files
- `data/` raw, processed, and annotated datasets
- `src/` modular Python package
- `notebooks/` analysis and visualization notebooks
- `tests/` smoke tests
- `.env` environment variables
- `requirements.txt` Python dependencies

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Set the Python path (Windows PowerShell):

```powershell
$env:PYTHONPATH = "src"
```

Linux/macOS:

```bash
export PYTHONPATH=src
```

Optional: set `HF_TOKEN` to speed up HuggingFace downloads.

## Dataset

- Vietnamese restaurant reviews (~22,000 samples)
- Labels from ratings: 0 = negative, 1 = positive
- Balancing rule: negative samples are kept; positive samples are downsampled to match
- After cleaning and balancing, the final size can be slightly smaller than 10,980 depending on invalid comments removed

## Configuration

All parameters are controlled in `config/config.yaml`:

- Project: name, random seed, mode (`local` or `kaggle`)
- Dataset: raw/processed/annotated paths and split ratio
- Annotation: model priority, per-model batch size and sleep time, chunk size/overlap
- Model: `vinai/phobert-base`, max length 256
- Training: epochs, batch size, learning rate, optimizer, warmup

## Preprocessing Pipeline

Implemented in `src/absa/utils/text.py`.

Steps:

1. Remove invalid comments (None, length < 3, only emojis, only punctuation)
2. Remove ASCII emoticons (`:))`, `:(`, `T_T`, `-_-`, etc.)
3. Convert Unicode emojis to special tokens (for example `😍 -> <EMOJI_SMILE>`)
4. Normalize Vietnamese slang (`ko -> không`, `đc -> được`, ...)
5. Reduce repeated characters (`ngonnnn -> ngon`)
6. Normalize whitespace
7. Preserve Vietnamese diacritics

## Long Comment Handling

PhoBERT max length is 256 tokens. Comments are chunked with:

- `chunk_size = 256`
- `overlap = 30`

Chunking is applied in `src/absa/data/dataset.py`.

## ABSA Label Schema

Aspects:

- `food`
- `price`
- `service`
- `ambience`
- `overall`

Sentiment labels:

- `pos`, `neu`, `neg`, `none` (none = aspect not mentioned)

## Automatic Annotation

Annotation is implemented in `src/absa/annotation/annotate.py` with:

- Strict batch sizing per model
- Per-model sleep time for rate control
- JSON-only output validation
- Model priority fallback
- Two parallel workers (API_KEY_1 and API_KEY_2)
- Resume capability via existing JSONL output

### Environment Variables

Add these to `.env`:

```
API_KEY_1=your_key_here
API_KEY_2=your_key_here
OPENAI_BASE_URL=https://api.groq.com/openai/v1
```

Run annotation:

```bash
python -m absa.annotation.annotate --config config/config.yaml
```

## Model Architecture

Multi-task model in `src/absa/models/multitask.py`:

```
PhoBERT Encoder
      |
shared representation
      |
Aspect Detection Head (5 binary outputs)
Sentiment Head (3-class output per aspect)
```

Loss:

- Aspect loss: `BCEWithLogitsLoss`
- Sentiment loss: `CrossEntropyLoss` (masked when aspect is not mentioned)
- Total loss = `0.5 * AspectLoss + 1.0 * SentimentLoss`

## Training

Run training:

```bash
python -m absa.training.train --config config/config.yaml
```

Local mode uses a small subset for debugging; Kaggle mode uses the full dataset.

Checkpoint is saved to:

- `checkpoints/phobert_absa.pt`

## Evaluation

Evaluate a trained model:

```bash
python -m absa.training.evaluate --config config/config.yaml --model checkpoints/phobert_absa.pt
```

Metrics:

- Aspect detection: precision, recall, F1
- Sentiment: accuracy, macro F1, micro F1
- Main reported metric: Macro F1

## Notebooks

Run locally:

- `01_data_exploration.ipynb`: rating distribution, comment length, raw examples
- `02_preprocessing_pipeline.ipynb`: raw vs normalized text, length distributions
- `03_annotation_analysis.ipynb`: aspect and sentiment distributions, heatmap
- `05_model_evaluation.ipynb`: metrics, confusion matrix, aspect F1

Train on Kaggle:

- `04_model_training.ipynb`: local vs Kaggle training

## Smoke Test

Run the smoke test to verify key modules:

```bash
python tests/smoke_test.py
```
