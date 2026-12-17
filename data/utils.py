# utils.py
import av
import numpy as np
import os
from transformers import AutoImageProcessor, CLIPProcessor, AutoFeatureExtractor, WhisperFeatureExtractor
import cv2
import random
import torch

np.random.seed(0)

max_length = 50000
max_len = 64

audio_processor = WhisperFeatureExtractor.from_pretrained("openai/whisper-small")
video_processor = AutoImageProcessor.from_pretrained("MCG-NJU/videomae-base")
image_processor = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224")

def get_actual_seg_len(container):
    length = 0
    for i, frame in enumerate(container.decode(video=0)):
        length += 1
    return length


def read_video_pyav(container, indices, clip_len, seg_len):
    frames = []
    if seg_len > clip_len:
        container.seek(0)
        start_index = indices[0]
        end_index = indices[-1]
        for i, frame in enumerate(container.decode(video=0)):
            if i > end_index:
                break
            if i >= start_index and i in indices:
                frames.append(frame)
    else:
        for i, frame in enumerate(container.decode(video=0)):
            frames.append(frame)

    return np.stack([x.to_ndarray(format="rgb24") for x in frames])


def sample_frame_indices(clip_len, seg_len):
    if seg_len > clip_len:
        start_idx = random.randint(0, seg_len - clip_len)
        end_idx = start_idx + clip_len
        indices = np.linspace(start_idx, end_idx, num=clip_len)
    else:
        indices = np.linspace(0, seg_len, num=seg_len)

    indices = np.clip(indices, 0, seg_len - 1).astype(np.int64)
    return indices


def return_video_tensor(file_path, clip_len=16):
    try:
        container = av.open(file_path)
        seg_len = get_actual_seg_len(container)
        indices = sample_frame_indices(clip_len=clip_len, seg_len=seg_len)
        video = read_video_pyav(container=container, indices=indices, clip_len=clip_len, seg_len=seg_len)
        video_frames = video_processor(list(video), return_tensors="pt")
        return video_frames["pixel_values"].squeeze(dim=0).cpu()
    except Exception as e:
        print(f"Error processing video file {file_path}: {e}")
        return torch.zeros((clip_len, 3, 224, 224))


def return_image_tensor(file_path):
    image = cv2.imread(file_path)
    image_features = image_processor(image, return_tensors="pt")
    return image_features["pixel_values"].squeeze(dim=0).cpu()


def return_audio_tensor(file_path):
    try:
        # Try to load npy file
        input_audio = np.load(file_path)

        # Ensure it's a 1D float array
        if input_audio.ndim != 1:
            print(f"Warning: Audio at {file_path} has shape {input_audio.shape}, expected (N,). Using silent audio.")
            input_audio = np.zeros(16000, dtype=np.float32)

        # Empty check
        if input_audio.size == 0:
            print(f"Warning: Empty audio file {file_path}. Using silent audio.")
            input_audio = np.zeros(16000, dtype=np.float32)

        # Convert dtype if needed
        input_audio = input_audio.astype(np.float32)

        # Process with whisper extractor
        input_audio = audio_processor(input_audio, sampling_rate=16000, return_tensors="pt")
        input_features = input_audio["input_features"]

        return input_features.squeeze(0).cpu()

    except Exception as e:
        print(f"CRITICAL ERROR loading audio {file_path}: {e}. Using silent audio.")
        dummy_audio = np.zeros(16000, dtype=np.float32)
        dummy_processed = audio_processor(dummy_audio, sampling_rate=16000, return_tensors="pt")
        return dummy_processed["input_features"].squeeze(0).cpu()

# ✅ FIXED: now returns "input_ids", "attention_mask", and "token_type_ids"
def prepare_batch(batch, tokenizer):
    dialogue = batch["dialogue"]

    tokenized_text = tokenizer(
        dialogue,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=max_len - 3,
        add_special_tokens=False
    )

    token_type_ids = torch.ones_like(tokenized_text["input_ids"])

    new_batch = {
        'offensive': batch['offensive'],
        'offensive_level': batch['offensive_level'],
        'sentiment': batch['sentiment'],
        'video': batch['video'],
        'audio': batch['audio'],
        'input_ids': tokenized_text["input_ids"].squeeze(0),
        'attention_mask': tokenized_text["attention_mask"].squeeze(0),
        'token_type_ids': token_type_ids.squeeze(0),
    }

    return new_batch
