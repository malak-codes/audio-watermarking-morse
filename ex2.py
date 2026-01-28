from morse3 import Morse as m
from scipy.io.wavfile import write
from librosa.display import specshow
import numpy as np
import librosa
import matplotlib.pyplot as plt


from librosa.display import specshow
from scipy.io.wavfile import write


class WaterMark:
    def __init__(self, audio_file_path, good_watermark, watermark, sr=55000):
        self.watermark = watermark
        self.loaded_audio = None
        self.sr = sr
        self.path = audio_file_path
        self.good_watermark = good_watermark
        if self.good_watermark:
            self.freqs = [25000, 27000]  # Alternating frequencies for "good" watermark
        else:
            self.freqs = [500, 300]  # Alternating frequencies for "bad" watermark
        self.morse_code = m(watermark).stringToMorse()  # Convert watermark to Morse code
        self.audio_with_watermark_float = None
        self.audio_with_watermark_int = None

    def create_morse_code_wave(self):
        duration_per_symbol = 0.1  # Duration of each symbol in seconds
        silence_duration = 0.05  # Silence between symbols in seconds

        t_symbol = np.linspace(0, duration_per_symbol, int(self.sr * duration_per_symbol), endpoint=False)
        t_silence = np.zeros(int(self.sr * silence_duration))

        morse_to_amplitude = {
            ".": 1.0,  # High amplitude for dots
            "-": 0.5,  # Medium amplitude for dashes
            " ": 0.0  # No signal for spaces
        }

        self.modulated_wave = np.array([])
        freq_index = 0  # To alternate frequencies

        for symbol in self.morse_code:
            amplitude = morse_to_amplitude[symbol]
            carrier_wave = amplitude * np.sin(2 * np.pi * self.freqs[freq_index] * t_symbol)
            self.modulated_wave = np.append(self.modulated_wave, carrier_wave)
            self.modulated_wave = np.append(self.modulated_wave, t_silence)

            if symbol.strip():  # Only toggle frequency for non-space characters
                freq_index = (freq_index + 1) % 2  # Alternate between two frequencies

    def add_watermark(self):
        # Load the original audio
        audio, sr = librosa.load(self.path, sr=self.sr)

        # Repeat watermark until it matches the length of the audio
        modulated_wave_length = len(self.modulated_wave)
        repeats = (len(audio) // modulated_wave_length) + 1
        repeated_wave = np.tile(self.modulated_wave, repeats)[:len(audio)]

        # Embed the watermark
        self.audio_with_watermark_float = audio + repeated_wave

        print(f"Audio length: {len(audio)} samples")
        print(f"Watermark length (repeated): {len(repeated_wave)} samples")

    def save_file(self):
        # Normalize and save
        if self.good_watermark:
            type = "good"
        else:
            type = "bad"
        max_val = np.max(np.abs(self.audio_with_watermark_float))
        if max_val == 0:
            print("Error: No audio signal (all zeros).")
        else:
            self.audio_with_watermark_int = (
                self.audio_with_watermark_float / max_val * 32767
            ).astype(np.int16)

        write(f"{self.watermark}_{type}_watermarked_audio.wav", self.sr, self.audio_with_watermark_int)

    def show_spectrogram(self):
        # Compute the STFT and plot the spectrogram
        spectrogram = librosa.amplitude_to_db(np.abs(librosa.stft(self.audio_with_watermark_float, n_fft=8192)),
                                              ref=np.max)

        # Plot the spectrogram
        plt.figure(figsize=(12, 6))
        specshow(spectrogram, sr=self.sr, x_axis='time', y_axis='linear')  # Use 'linear' to show full frequency range
        plt.ylim(0, self.sr / 2)  # Set y-axis to display the full frequency range (from 0 Hz to Nyquist frequency)
        plt.title("Wide Frequency Range Spectrogram")
        plt.colorbar(format="%+2.0f dB")
        plt.show()


# TASK 1
# BAD WATERMARK
watermarked_badly = WaterMark("task1.wav", False, "Malak")
watermarked_badly.create_morse_code_wave()
watermarked_badly.add_watermark()
watermarked_badly.show_spectrogram()
watermarked_badly.save_file()

# GOOD WATERMARK
watermarked_well = WaterMark("task1.wav", True, "Malak")
watermarked_well.create_morse_code_wave()
watermarked_well.add_watermark()
watermarked_well.show_spectrogram()
watermarked_well.save_file()

#  TASK 1.2
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import librosa
import librosa.display
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import find_peaks

def compute_and_plot_high_pass_spectrogram_with_precise_peaks(
    audio_paths, cutoff_frequency=16000, hop_length=512, smoothing_window=5):
    for audio_path in audio_paths:
        # Load the audio file
        audio_time_series, sr = librosa.load(audio_path, sr=55000)
        max_frequencies = []

        # Compute STFT
        stft = librosa.stft(audio_time_series, hop_length=hop_length)
        stft_db = librosa.amplitude_to_db(np.abs(stft), ref=np.max)
        stft_db_clean = median_filter(stft_db, size=14)
        # Get the frequency bins
        freqs = librosa.fft_frequencies(sr=sr)

        # Find indices corresponding to frequencies ≥ 16,000 Hz
        high_freq_indices = np.where(freqs >= cutoff_frequency)[0]

        # Filter the spectrogram to include only frequencies ≥ 16,000 Hz
        high_pass_stft = stft_db_clean[high_freq_indices, :]
        freqs_above_cutoff = freqs[high_freq_indices]
        smoothed_frequencies_above = uniform_filter1d(freqs_above_cutoff, size=smoothing_window)
        # Plot the spectrogram
        plt.figure(figsize=(10, 4))
        librosa.display.specshow(
            stft_db[high_freq_indices, :],
            sr=sr,
            x_axis='time',
            y_axis='linear',
            cmap='coolwarm',
            y_coords=freqs_above_cutoff
        )
        plt.colorbar(format='%+2.0f dB')
        plt.title(f"High-Pass Filtered Spectrogram of {audio_path} (≥ {cutoff_frequency} Hz)")
        plt.xlabel('Time (s)')
        plt.ylabel('Frequency (Hz)')
        plt.tight_layout()
        plt.show()

        cutoff_index = np.where(freqs > 19000)[0][0]

        # Iterate over time bins
        for time_bin in range(stft_db_clean.shape[1]):
            db_values = stft_db_clean[cutoff_index:, time_bin]
            freqs_above_cutoff = freqs[cutoff_index:]
            if db_values.size > 0:
                max_index = np.argmax(db_values)
                max_frequency = freqs_above_cutoff[max_index]
                max_frequencies.append(max_frequency)

        # Smooth the signal
        smoothed_frequencies = uniform_filter1d(max_frequencies, size=smoothing_window)

        # Convert time bins to seconds
        times = librosa.frames_to_time(np.arange(len(max_frequencies)), sr=sr, hop_length=hop_length)

        # Find peaks with precision control
        peaks, _ = find_peaks(
            smoothed_frequencies,
            height=19000,  # Minimum frequency for a peak
            distance=int(sr / hop_length / 2)  # Minimum distance between peaks
        )

        # Calculate intervals between peaks
        peak_times = times[peaks]
        intervals = np.diff(peak_times)
        avg_peak_value = np.mean(smoothed_frequencies[peaks])
        print(avg_peak_value)


        # Compute average interval and frequency
        avg_interval = np.mean(intervals)
        frequency = 1 / avg_interval
        print(f"Avg Intervals Between Peaks for {audio_path}: {avg_interval:.6f} s")
        print(f"Frequency is {frequency:.6f} Hz")

        # Compute phase using the first peak
        if len(peak_times) > 0:
            first_peak_time = peak_times[0]
            phase = -2 * np.pi * frequency * first_peak_time
        else:
            first_peak_time = None
            phase = None

        # Compute amplitude and vertical offset
        amplitude = (avg_peak_value - cutoff_frequency) / 2
        vertical_offset = cutoff_frequency + amplitude

        # Print all parameters
        print(f"Audio: {audio_path}")
        print(f"Amplitude (A): {amplitude:.6f} Hz")
        print(f"Frequency (f): {frequency:.6f} Hz")
        if phase is not None:
            print(f"Phase (φ): {phase:.6f} radians")
        else:
            print("Phase (φ): Could not be determined (no peaks detected)")
        print(f"Vertical Offset (C): {vertical_offset:.6f} Hz")
        print("-" * 50)

    return intervals
# List of audio files
audio_files_2 = [
    '0_watermarked.wav', '1_watermarked.wav', '2_watermarked.wav', '3_watermarked.wav',
    '4_watermarked.wav', '5_watermarked.wav', '6_watermarked.wav', '7_watermarked.wav',
    '8_watermarked.wav']
compute_and_plot_high_pass_spectrogram_with_precise_peaks(audio_files_2)


# # TASK 3

def analyze_audio_speedup(file1, file2):

    audio1, sr1 = librosa.load(file1, sr=None)
    audio2, sr2 = librosa.load(file2, sr=None)

    n_fft = 2048
    hop_length = 512
    stft1 = librosa.stft(audio1, n_fft=n_fft, hop_length=hop_length)
    stft2 = librosa.stft(audio2, n_fft=n_fft, hop_length=hop_length)

    stft1_db = librosa.amplitude_to_db(np.abs(stft1), ref=np.max)
    stft2_db = librosa.amplitude_to_db(np.abs(stft2), ref=np.max)

    plt.figure(figsize=(14, 6))
    plt.subplot(2, 1, 1)
    librosa.display.specshow(stft1_db, sr=sr1, hop_length=hop_length, x_axis='time', y_axis='hz', cmap='coolwarm')
    plt.title("Spectrogram of File 1")
    plt.colorbar(format='%+2.0f dB')

    plt.subplot(2, 1, 2)
    librosa.display.specshow(stft2_db, sr=sr2, hop_length=hop_length, x_axis='time', y_axis='hz', cmap='coolwarm')
    plt.title("Spectrogram of File 2")
    plt.colorbar(format='%+2.0f dB')
    plt.tight_layout()
    plt.show()

    # Analyze dominant frequencies
    freqs1 = librosa.fft_frequencies(sr=sr1, n_fft=n_fft)
    freqs2 = librosa.fft_frequencies(sr=sr2, n_fft=n_fft)

    dominant_freq1 = np.argmax(np.mean(np.abs(stft1), axis=1))
    dominant_freq2 = np.argmax(np.mean(np.abs(stft2), axis=1))

    print(f"Dominant Frequency in File 1: {freqs1[dominant_freq1]:.2f} Hz")
    print(f"Dominant Frequency in File 2: {freqs2[dominant_freq2]:.2f} Hz")

    # Calculate speedup ratio
    speedup_ratio = freqs2[dominant_freq2] / freqs1[dominant_freq1]
    print(f"Estimated Speedup Ratio (x): {speedup_ratio:.2f}")

    # Determine methods
    if np.isclose(speedup_ratio, 1, atol=0.1):
        print("File 2 is likely time-domain sped up.")
        print("File 1 is likely frequency-domain sped up.")
    else:
        print("File 2 is likely frequency-domain sped up.")
        print("File 1 is likely time-domain sped up.")


audio_files_3 = [r"Task 3\task3_watermarked_method1.wav", r"Task 3\task3_watermarked_method2.wav" ]
analyze_audio_speedup(audio_files_3[0],audio_files_3[1])


