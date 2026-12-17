# Multimodal Offensive Content & Sentiment Classification (Capstone)

A multimodal deep-learning system that classifies short videos by combining **text, video, and audio** signals.

## Architecture
- **Video:** VideoMAE (`MCG-NJU/videomae-base`)
- **Audio:** Whisper encoder (`openai/whisper-small`)
- **Text / fusion backbone:** GPT-2 with gated-attention fusion of projected audio/video sequences (Conv1d or LSTM projection options)
- **Heads (multi-task):** offensive (2 classes), offensiveness level (3), sentiment (3), each with cross-entropy loss
- Training/validation loop reports per-task accuracy, weighted F1, and classification reports.

```mermaid
flowchart LR
  V[Video frames] --> VM[VideoMAE]
  A[Audio] --> WH[Whisper encoder]
  T[Transcript text] --> G[GPT-2]
  VM --> F[Gated-attention fusion]
  WH --> F
  F --> G
  G --> H1[Offensive]
  G --> H2[Offensiveness level]
  G --> H3[Sentiment]
```

## Data format (data not included)
Raw videos/audios and labeled text are **not published** (identifiable people / offensive content). Expected CSV schema:
`video_no, sentence_no, split_video_no, text, start_time, end_time, offensive, offensiveness level, sentiment, video_path, audio_path` (one-hot variants used for training).
Place data under `final_data/` locally; paths in `train.py` expect `final_data/classification_final_data/final_processed_data_one_hot.csv`.

## Status / honest notes
- Final dataset size and final accuracy/F1: **TBD** — to be added from the capstone report before claiming results.
- Model checkpoints and tokenizer files (`ckpts/`) are not included.
- `convert_video_to_audio.ipynb` shows the video→audio preprocessing step.

## Tech
PyTorch, Hugging Face Transformers, VideoMAE, Whisper, GPT-2, scikit-learn, Pandas.
