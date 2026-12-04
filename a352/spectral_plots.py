import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import spectrogram


DEFAULT_WINDOW_SECONDS = 8.0
AXES = ("X", "Y", "Z")


@dataclass(frozen=True)
class WindowSpectra:
    frequency_hz: np.ndarray
    time_seconds: np.ndarray
    window_seconds: float
    density: np.ndarray  # axis × frequency × time, in g²/Hz


def positive_seconds(value: str) -> float:
    seconds = float(value)
    if not np.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("window length must be finite and positive")
    return seconds


def recording_duration_seconds(raw) -> float:
    return float(np.sum(raw.x.shape[1] / raw.packet_fs_hz))


def compute_window_spectra(raw, window_seconds: float) -> WindowSpectra:
    # NPZ v1 stores rates by block. Use one effective rate that preserves
    # the sum of those blocks' durations.
    duration = recording_duration_seconds(raw)
    sample_rate = raw.x.size / duration
    sample_count = round(min(window_seconds, duration) * sample_rate)
    if sample_count < 4:
        raise ValueError("the spectrum window must contain at least four samples")

    samples = np.stack((raw.x.ravel(), raw.y.ravel(), raw.z.ravel()))
    frequency, time, density = spectrogram(
        samples,
        fs=sample_rate,
        window="hann",
        nperseg=sample_count,
        noverlap=sample_count // 2,
        detrend="constant",
        scaling="density",
    )
    return WindowSpectra(frequency, time, sample_count / sample_rate, density)


def frequency_band_mask(frequency_hz: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    low, high = band
    if not np.isfinite([low, high]).all() or not 0 <= low < high:
        raise ValueError("frequency band must satisfy 0 <= LOW < HIGH")
    mask = (frequency_hz >= low) & (frequency_hz <= high)
    if not mask.any():
        raise ValueError(
            f"no spectral bins within {low:g}–{high:g} Hz; use a wider band "
            "or a longer recording or window"
        )
    return mask


def frequency_bin_edges(frequency_hz: np.ndarray, step_hz: float) -> np.ndarray:
    return np.r_[frequency_hz - step_hz / 2, frequency_hz[-1] + step_hz / 2]


def save_spectral_heatmaps(
    output: Path,
    title: str,
    frequency_edges: np.ndarray,
    row_edges: np.ndarray,
    density: np.ndarray,
    band: tuple[float, float],
    *,
    y_label: str,
    row_labels: list[str] | None = None,
) -> None:
    height = 8 if row_labels is None else max(5, 2 + 0.28 * len(row_labels))
    fig, panels = plt.subplots(
        3, 1, figsize=(10, height), sharex=True, sharey=True, layout="constrained"
    )
    try:
        fig.suptitle(title)
        for panel, name, values in zip(panels, AXES, density, strict=True):
            db = 10 * np.log10(np.maximum(values, np.finfo(float).tiny))
            top = float(np.max(db))
            bottom = min(top - 1, max(top - 60, float(np.percentile(db, 2))))
            image = panel.pcolormesh(
                frequency_edges, row_edges, db,
                cmap="turbo", shading="flat", vmin=bottom, vmax=top,
            )
            panel.set_title(name, loc="left")
            panel.set_ylabel(y_label)
            fig.colorbar(image, ax=panel, label="dB re 1 g²/Hz", extend="min")
        if row_labels is not None:
            panels[0].set_yticks(row_edges[:-1] + 0.5, row_labels)
        panels[-1].set_xlim(max(band[0], frequency_edges[0]), min(band[1], frequency_edges[-1]))
        panels[-1].set_xlabel("Frequency (Hz)")
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)


def save_time_spectrogram(
    raw,
    output: Path,
    window_seconds: float,
    band: tuple[float, float],
) -> None:
    spectra = compute_window_spectra(raw, window_seconds)
    mask = frequency_band_mask(spectra.frequency_hz, band)
    frequencies = frequency_bin_edges(spectra.frequency_hz[mask], spectra.frequency_hz[1])
    times = spectra.time_seconds
    row_edges = np.r_[0, (times[:-1] + times[1:]) / 2, times[-1] + spectra.window_seconds / 2]
    save_spectral_heatmaps(
        output, f"Time spectrogram · {spectra.window_seconds:.3g} s Hann window\n{raw.created_at}",
        frequencies, row_edges, spectra.density[:, mask, :].transpose(0, 2, 1),
        band, y_label="Time (s)",
    )
