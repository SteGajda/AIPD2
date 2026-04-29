import wave
import numpy as np
from models import AudioData


def decode_pcm_bytes(raw_bytes: bytes, sample_width: int) -> np.ndarray:
    if sample_width == 1:
        data_u8 = np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float64)
        return (data_u8 - 128.0) / 128.0

    if sample_width == 2:
        data_i16 = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float64)
        return data_i16 / 32768.0

    if sample_width == 3:
        raw = np.frombuffer(raw_bytes, dtype=np.uint8)
        raw = raw.reshape(-1, 3)

        values = (
            raw[:, 0].astype(np.int32)
            | (raw[:, 1].astype(np.int32) << 8)
            | (raw[:, 2].astype(np.int32) << 16)
        )

        sign_mask = 1 << 23
        values = np.where(values & sign_mask, values - (1 << 24), values)
        return values.astype(np.float64) / (2 ** 23)

    if sample_width == 4:
        data_i32 = np.frombuffer(raw_bytes, dtype=np.int32).astype(np.float64)
        return data_i32 / (2 ** 31)

    raise ValueError(f"Nieobsługiwana szerokość próbki: {sample_width} bajtów")


def load_wav(file_path: str) -> AudioData:
    with wave.open(file_path, "rb") as wav_file:
        num_channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        num_frames = wav_file.getnframes()
        raw_bytes = wav_file.readframes(num_frames)

    signal = decode_pcm_bytes(raw_bytes, sample_width)

    if num_channels > 1:
        signal = signal.reshape(-1, num_channels)
        signal = np.mean(signal, axis=1)

    max_abs = np.max(np.abs(signal)) if signal.size > 0 else 0.0
    if max_abs > 0.0:
        signal = signal / max_abs

    duration_sec = len(signal) / sample_rate if sample_rate > 0 else 0.0

    return AudioData(
        file_path=file_path,
        signal=signal.astype(np.float64),
        sample_rate=sample_rate,
        duration_sec=duration_sec,
        num_channels=num_channels,
        sample_width_bytes=sample_width,
    )