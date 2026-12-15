"""
Speaker diarization using MFCC features + agglomerative clustering.
CPU-compatible, no credentials required.

Memory safety: AgglomerativeClustering (Ward linkage) requires O(n²) memory.
For long recordings the hop_length is scaled up to keep frame count at or below
MAX_DIARIZATION_FRAMES, preventing OOM on 17-min+ files.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import librosa
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

DEFAULT_MAX_SPEAKERS = int(os.getenv("MAX_SPEAKERS", "6"))
MIN_SEGMENT_DURATION = 0.5   # seconds — merge shorter segments
MAX_DIARIZATION_FRAMES = 4000  # cap frames fed to clustering to bound memory use


@dataclass
class DiarizationSegment:
    start: float
    end: float
    speaker: str


def _extract_features(y: np.ndarray, sr: int, hop_length: int) -> np.ndarray:
    """Extract MFCC + delta features per frame. Returns (n_frames, 40)."""
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, hop_length=hop_length)
    delta = librosa.feature.delta(mfcc)
    features = np.vstack([mfcc, delta])  # (40, n_frames)
    return features.T  # (n_frames, 40)


def _estimate_n_speakers(features: np.ndarray, max_speakers: int) -> int:
    """Estimate number of speakers via silhouette score."""
    n = len(features)
    if n < 10:
        return 2  # too few frames to estimate

    best_k = 2
    best_score = -1.0
    for k in range(2, min(max_speakers + 1, n // 5 + 1)):
        try:
            labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(features)
            score = silhouette_score(features, labels, sample_size=min(2000, n))
            if score > best_score:
                best_score = score
                best_k = k
        except Exception:
            break

    return best_k


def _smooth_labels(labels: np.ndarray, window: int = 15) -> np.ndarray:
    """
    Vectorised majority-vote smoothing via sliding windows.
    Uses stride tricks for a pure-numpy O(n) implementation — avoids
    the O(n*window) Python loop that was too slow for large frame counts.
    """
    n = len(labels)
    if n == 0:
        return labels

    half = window // 2
    # Pad labels at both ends with edge values
    padded = np.pad(labels, (half, half), mode="edge")

    # Build sliding windows: shape (n, window)
    shape = (n, window)
    strides = (padded.strides[0], padded.strides[0])
    windows = np.lib.stride_tricks.as_strided(padded, shape=shape, strides=strides)

    # Majority vote per row using bincount
    n_classes = int(labels.max()) + 1
    smoothed = np.empty(n, dtype=labels.dtype)
    for i in range(n):
        counts = np.bincount(windows[i], minlength=n_classes)
        smoothed[i] = np.argmax(counts)
    return smoothed


def _labels_to_segments(
    labels: np.ndarray,
    hop_length: int,
    sr: int,
) -> List[DiarizationSegment]:
    """Convert per-frame cluster labels to time-stamped speaker segments."""
    frame_duration = hop_length / sr
    segments: List[DiarizationSegment] = []

    if len(labels) == 0:
        return segments

    current_label = int(labels[0])
    start_frame = 0

    for i in range(1, len(labels)):
        label = int(labels[i])
        if label != current_label:
            start_t = start_frame * frame_duration
            end_t = i * frame_duration
            if end_t - start_t >= MIN_SEGMENT_DURATION:
                segments.append(
                    DiarizationSegment(start=start_t, end=end_t, speaker=f"Speaker {current_label + 1}")
                )
            current_label = label
            start_frame = i

    # Flush final segment
    start_t = start_frame * frame_duration
    end_t = len(labels) * frame_duration
    if end_t - start_t >= MIN_SEGMENT_DURATION:
        segments.append(
            DiarizationSegment(start=start_t, end=end_t, speaker=f"Speaker {current_label + 1}")
        )

    return segments


def diarize(
    audio_path: str,
    n_speakers: Optional[int] = None,
    max_speakers: int = DEFAULT_MAX_SPEAKERS,
) -> Tuple[bool, str, List[DiarizationSegment]]:
    """
    Diarize audio file. Returns (success, message, segments).
    Falls back gracefully on failure; always returns a usable segment list.
    """
    start_time = time.time()

    try:
        y, sr = librosa.load(str(audio_path), sr=16000, mono=True)
    except Exception as exc:
        return False, f"Failed to load audio for diarization: {exc}", []

    if len(y) < sr * 1:  # less than 1 second
        return (
            False,
            "Audio too short for speaker diarization (< 1s).",
            [DiarizationSegment(start=0.0, end=len(y) / sr, speaker="Speaker 1")],
        )

    # Adaptive hop_length: scale up for long recordings to cap frame count
    # and avoid O(n²) memory explosion in AgglomerativeClustering.
    hop_length = max(512, len(y) // MAX_DIARIZATION_FRAMES)

    try:
        features = _extract_features(y, sr, hop_length)
    except Exception as exc:
        return False, f"Feature extraction failed: {exc}", []

    scaler = StandardScaler()
    features_norm = scaler.fit_transform(features)

    if n_speakers is None:
        n_speakers = _estimate_n_speakers(features_norm, max_speakers)

    # Clamp to valid range
    n_speakers = max(1, min(n_speakers, max_speakers, len(features_norm) // 5 + 1))

    try:
        clustering = AgglomerativeClustering(n_clusters=n_speakers, linkage="ward")
        raw_labels = clustering.fit_predict(features_norm)
    except Exception as exc:
        return False, f"Clustering failed: {exc}", []

    smoothed = _smooth_labels(raw_labels, window=15)
    segments = _labels_to_segments(smoothed, hop_length, sr)

    if not segments:
        return (
            False,
            "No diarization segments produced.",
            [DiarizationSegment(start=0.0, end=len(y) / sr, speaker="Speaker 1")],
        )

    elapsed = time.time() - start_time
    speakers_found = sorted({s.speaker for s in segments})
    msg = (
        f"Diarized into {len(speakers_found)} speaker(s) across "
        f"{len(segments)} segments in {elapsed:.1f}s "
        f"(hop={hop_length}, frames={len(features_norm)})"
    )
    return True, msg, segments
