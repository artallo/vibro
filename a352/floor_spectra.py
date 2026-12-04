import argparse
from pathlib import Path

import numpy as np

if __package__:
    from . import spectral_plots
    from .main import RawMeasurement, load_raw_measurement
else:
    import spectral_plots
    from main import RawMeasurement, load_raw_measurement


def floor_file(value: str) -> tuple[str, Path]:
    label, separator, path = value.partition("=")
    if not separator or not label.strip() or not path.strip():
        raise argparse.ArgumentTypeError("expected FLOOR=FILE.npz")
    return label.strip(), Path(path)


def average_floor_spectra(
    measurements: list[RawMeasurement],
    window_seconds: float,
    band: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, float]:
    effective_window = min(
        window_seconds, *(spectral_plots.recording_duration_seconds(raw) for raw in measurements)
    )
    spectra = [
        spectral_plots.compute_window_spectra(raw, effective_window)
        for raw in measurements
    ]
    # Actual rates can differ between archives even at the same requested ODR.
    # Align in linear density units within the frequencies covered by all floors.
    step = max(item.frequency_hz[1] for item in spectra)
    common_high = min(item.frequency_hz[-1] for item in spectra)
    grid = step * np.arange(int(common_high / step) + 1)
    frequency = grid[spectral_plots.frequency_band_mask(grid, band)]

    floor_spectra = [
        np.stack([
            np.interp(frequency, item.frequency_hz, axis_density)
            for axis_density in item.density.mean(axis=-1)
        ])
        for item in spectra
    ]
    edges = spectral_plots.frequency_bin_edges(frequency, step)
    return edges, np.stack(floor_spectra, axis=1), effective_window


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot one mean acceleration spectrum per floor")
    parser.add_argument(
        "--floor", action="append", type=floor_file, required=True,
        metavar="FLOOR=FILE.npz",
        help="recording for a floor; repeat from bottom to top",
    )
    parser.add_argument(
        "--window", type=spectral_plots.positive_seconds,
        default=spectral_plots.DEFAULT_WINDOW_SECONDS,
        metavar="SECONDS",
        help="Hann window length in seconds (default: 8)",
    )
    parser.add_argument(
        "--band", type=float, nargs=2, default=(0.2, 15.0),
        metavar=("LOW", "HIGH"), help="frequency interval in Hz (default: 0.2 15)",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("floor_spectra.png"),
        help="output PNG path (default: floor_spectra.png)",
    )
    args = parser.parse_args(arguments)

    labels = [label for label, _ in args.floor]
    if len(set(labels)) != len(labels):
        parser.error("each floor label must be unique")
    if args.output.suffix.lower() != ".png":
        parser.error("--output must end in .png")

    measurements = []
    for label, path in args.floor:
        try:
            measurements.append(load_raw_measurement(path))
        except (OSError, KeyError, ValueError) as error:
            parser.error(f"floor {label} ({path}): {error}")

    band = tuple(args.band)
    try:
        edges, density, window = average_floor_spectra(measurements, args.window, band)
        spectral_plots.save_spectral_heatmaps(
            args.output, f"Spectra by floor · {window:g} s Hann window",
            edges, np.arange(len(labels) + 1), density, band,
            y_label="Floor", row_labels=labels,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Saved floor spectra: {args.output}")


if __name__ == "__main__":
    main()
