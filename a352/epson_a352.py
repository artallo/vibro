"""UART acquisition for Epson M-A352AD10."""

import struct
import sys
import time
from contextlib import contextmanager

import numpy as np
from scipy.signal import firwin, lfilter


# SMPL_CTRL rate code and a compatible FILTER_CTRL selection (Table 5.4 and §7.11).
NATIVE_SETTINGS = {
    50: (0x06, 0x06),
    100: (0x05, 0x07),
    200: (0x04, 0x08),
    500: (0x03, 0x09),
    1000: (0x02, 0x0A),
}
DECIMATED_RATES_HZ = {62.5, 125, 250}
SUPPORTED_RATES_HZ = set(NATIVE_SETTINGS) | DECIMATED_RATES_HZ
SAMPLES_PER_PACKET = 1024
G_PER_LSB = 2.0 ** -24

WINDOW = 0x7E
MODE = 0x03
UART_CTRL = 0x08  # window 1
BAUD_CODES = {115200: 0x03, 230400: 0x02, 460800: 0x01}
FRAME = struct.Struct(">BHiiiiHHB")
CHECKSUM_WORDS = struct.Struct(">10H")


class A352Error(RuntimeError):
    pass


def native_rate_hz(output_rate_hz: float) -> int:
    if output_rate_hz in DECIMATED_RATES_HZ:
        return 500
    if output_rate_hz in NATIVE_SETTINGS:
        return int(output_rate_hz)
    raise A352Error(f"Unsupported A352 output rate: {output_rate_hz:g} Hz")


class A352Reader:
    def __init__(self, port, output_rate_hz: float, stream_baud: int | None = None):
        self.port = port
        self.output_rate_hz = output_rate_hz
        self.rate_hz = native_rate_hz(output_rate_hz)
        self.stream_baud = port.baudrate if stream_baud is None else stream_baud
        if self.stream_baud not in BAUD_CODES or port.baudrate not in BAUD_CODES:
            raise A352Error("A352 UART supports 115200, 230400 and 460800 baud")
        required_baud = self.rate_hz * FRAME.size * 10  # 8N1
        if required_baud >= self.stream_baud:
            raise A352Error(
                f"A352 at {self.rate_hz} Hz needs at least {required_baud} bit/s "
                f"with {FRAME.size}-byte frames. Select a stream baud higher "
                f"than {self.stream_baud}."
            )
        self.decimation = int(self.rate_hz / output_rate_hz)
        self.counter_step = 4000 // self.rate_hz  # 250 us per counter tick
        self.last_count = None
        self.samples_read = 0
        self.filter_taps = None
        self.filter_state = None
        if self.decimation > 1:
            self.filter_taps = firwin(
                48 * self.decimation + 1,
                0.8 / self.decimation,
                window=("kaiser", 8.6),
            )

    def _write(self, address: int, value: int):
        self.port.write(bytes((address | 0x80, value, 0x0D)))
        self.port.flush()
        time.sleep(0.002)

    def _read(self, address: int) -> int:
        self.port.write(bytes((address, 0x00, 0x0D)))
        reply = self.port.read(4)
        if len(reply) != 4 or reply[0] != address or reply[-1] != 0x0D:
            raise A352Error(
                f"Invalid A352 register 0x{address:02X} reply: {reply.hex(' ') or 'timeout'}"
            )
        time.sleep(0.002)
        return int.from_bytes(reply[1:3], "big")

    def _wait_filter(self):
        deadline = time.monotonic() + 1
        while self._read(0x06) & 0x20:
            if time.monotonic() >= deadline:
                raise A352Error("A352 FIR filter setup timed out")
            time.sleep(0.01)

    def _set_baudrate(self, baud: int):
        code = BAUD_CODES[baud]
        self._write(UART_CTRL + 1, code)
        # UART_CTRL takes effect on the sensor as soon as the command ends.
        self.port.baudrate = baud
        actual_code = (self._read(UART_CTRL) >> 8) & 0x03
        if actual_code != code:
            raise A352Error(f"A352 did not accept {baud} baud")

    def _enter_configuration(self):
        self._write(WINDOW, 0)
        self._write(MODE, 2)
        time.sleep(0.05)
        self.port.reset_input_buffer()
        mode = (self._read(0x02) >> 10) & 3
        if mode != 1:
            raise A352Error("A352 did not enter configuration mode")

    @contextmanager
    def recording(self):
        # A previous application or a saved AUTO_START setting may be streaming.
        time.sleep(0.06)
        was_streaming = bool(self.port.in_waiting)
        previous_window = 0
        resume_sampling = was_streaming
        sampling_started = False
        original_baud = self.port.baudrate
        baud_change_attempted = False
        changes = []
        try:
            if was_streaming:
                self._enter_configuration()
            else:
                previous_window = self._read(WINDOW) & 0xFF
                self._write(WINDOW, 0)
                resume_sampling = (self._read(0x02) & 0x0C00) == 0
                if resume_sampling:
                    self._enter_configuration()
            if self._read(0x04) & 0x00E0:
                raise A352Error("A352 reported a hardware diagnostic error")

            self._write(WINDOW, 1)
            if self._read(0x6A) != 0x3341:
                raise A352Error("Unexpected product ID on the A352 serial port")
            if self._read(0x0A) & 0x0400:
                raise A352Error("A352 is still initializing")

            rate_code, fir_code = NATIVE_SETTINGS[self.rate_hz]
            # (byte address, writable bits, bits to update, new value)
            # Include FLAG, TEMP, XYZ, COUNT, CHECKSUM (datasheet table 6.14).
            for address, writable, mask, value in (
                (0x00, 0xF4, 0xE0, 0x00),  # SIG_CTRL: acceleration on all axes
                (0x02, 0x66, 0x40, 0x00),  # MSC_CTRL: internal trigger
                (0x05, 0x0F, 0x0F, rate_code),
                (0x06, 0x0F, 0x0F, fir_code),
                (0x08, 0x03, 0x01, 0x01),  # UART_CTRL: Auto Sampling
                (0x0C, 0x03, 0x03, 0x03),
                (0x0D, 0xC7, 0xC7, 0xC7),
                (0x1C, 0x03, 0x01, 0x00),  # Disable long-period filtering
            ):
                word = self._read(address & ~1)
                old = (word >> (8 * (address & 1))) & writable
                new = (old & ~mask) | value
                if old != new:
                    changes.append((address, old))
                    self._write(address, new)
                    actual = self._read(address & ~1) >> (8 * (address & 1))
                    if actual & writable != new:
                        raise A352Error(f"A352 did not accept register 0x{address:02X}")
            self._wait_filter()
            if self.stream_baud != original_baud:
                baud_change_attempted = True
                self._set_baudrate(self.stream_baud)
            self._write(WINDOW, 0)
            self.port.reset_input_buffer()
            self.last_count = None
            self.samples_read = 0
            sampling_started = True
            self._write(MODE, 1)

            # Auto Sampling starts after the internal FIR transient. Prime the
            # software FIR as well, so its zero history cannot enter the NPZ.
            if self.filter_taps is not None:
                history_length = len(self.filter_taps) - 1
                self.filter_state = np.zeros((history_length, 3))
                self._filter(self._read_samples(history_length))
            yield self.read_packet
        finally:
            acquisition_error = sys.exception()
            try:
                self._restore_configuration(
                    sampling_started, changes, previous_window, resume_sampling,
                    original_baud if baud_change_attempted else None,
                )
            except Exception as cleanup_error:
                if acquisition_error is None:
                    raise
                raise A352Error(
                    f"{acquisition_error}\nA352 settings restore failed: {cleanup_error}"
                ) from acquisition_error

    def _restore_configuration(
        self, sampling_started, changes, previous_window, resume_sampling, original_baud
    ):
        if sampling_started:
            self._enter_configuration()
        if changes or original_baud is not None:
            self._write(WINDOW, 1)
            if original_baud is not None:
                self._set_baudrate(original_baud)
            for address, old in reversed(changes):
                self._write(address, old)
            self._wait_filter()
        if resume_sampling:
            self._write(WINDOW, 0)
            self._write(MODE, 1)
        self._write(WINDOW, previous_window)

    def _stream_error(self, message: str) -> A352Error:
        return A352Error(
            f"{message} (baud={self.port.baudrate}, "
            f"validated hardware samples={self.samples_read}, last COUNT={self.last_count})"
        )

    def _read_samples(self, sample_count: int) -> np.ndarray:
        data = np.empty((sample_count, 3), dtype=np.int32)
        batch_size = self.rate_hz // 10
        for start in range(0, sample_count, batch_size):
            count = min(batch_size, sample_count - start)
            batch = self.port.read(count * FRAME.size)
            if len(batch) != count * FRAME.size:
                raise self._stream_error(
                    f"A352 UART timeout: received {len(batch)} of "
                    f"{count * FRAME.size} bytes"
                )
            for index in range(count):
                offset = index * FRAME.size
                marker, flags, _, x, y, z, counter, checksum, end = FRAME.unpack_from(
                    batch, offset
                )
                if marker != 0x80 or end != 0x0D:
                    frame_bytes = batch[offset:offset + 2 * FRAME.size]
                    raise self._stream_error(
                        f"Lost A352 UART packet framing (expected 80 ... 0d, "
                        f"got {marker:02x} ... {end:02x}). Received bytes {frame_bytes.hex(' ')}"
                    )
                if sum(CHECKSUM_WORDS.unpack_from(batch, offset + 1)) & 0xFFFF != checksum:
                    raise self._stream_error("Invalid A352 UART checksum")
                if flags & 0x1F or 0x64000000 in (x, y, z):
                    raise A352Error(f"A352 reported a measurement error (flags 0x{flags:04X})")
                if self.last_count is not None:
                    counter_step = (counter - self.last_count) & 0xFFFF
                    if counter_step != self.counter_step:
                        raise self._stream_error(
                            f"A352 sample discontinuity: counter advanced {counter_step} "
                            f"ticks, expected {self.counter_step}"
                        )
                self.last_count = counter
                self.samples_read += 1
                data[start + index] = (x, y, z)
        return data.astype(np.float64) * G_PER_LSB

    def _filter(self, samples: np.ndarray) -> np.ndarray:
        filtered, self.filter_state = lfilter(
            self.filter_taps, [1.0], samples, axis=0, zi=self.filter_state
        )
        return filtered

    def read_packet(self):
        samples = self._read_samples(SAMPLES_PER_PACKET * self.decimation)
        if self.decimation > 1:
            samples = self._filter(samples)[::self.decimation]
        x, y, z = samples.T
        return self.output_rate_hz, x, y, z
