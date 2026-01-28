# Audio Watermarking: Morse Code Modulation & Spectrogram Analysis

This repository contains an implementation of **Audio Watermarking** using Morse code modulation. The project explores how to embed hidden information into audio signals by modulating carrier waves at specific frequencies.

## Project Overview

The core objective of this project is to implement a `WaterMark` system that can encode a text string into Morse code and embed it into an existing audio file. The project distinguishes between "good" watermarks (embedded at high frequencies, less audible) and "bad" watermarks (embedded at lower frequencies, more audible).

### Key Features

- **Morse Code Modulation**: Converts text into Morse code and generates a corresponding wave signal using frequency-shift keying (FSK).
- **Audio Embedding**: Tiles the modulated watermark signal across the entire duration of the target audio file.
- **Spectrogram Visualization**: Uses `librosa` to generate and display wide-range spectrograms, allowing for the visual detection of the embedded watermark.
- **Normalization & Export**: Handles audio normalization and exports the watermarked result as a 16-bit PCM WAV file.

## Repository Structure

| File | Description |
| :--- | :--- |
| `ex2.py` | The main implementation script containing the `WaterMark` class and task execution logic. |
| `README.md` | Documentation providing an overview of the project and its components. |
| `LICENSE` | MIT License for the project. |

## Requirements

The project requires the following Python libraries:
- `numpy`
- `scipy`
- `librosa`
- `matplotlib`

You can install the dependencies using:
```bash
pip install numpy scipy librosa matplotlib
```

## Usage

To run the audio watermarking:
```bash
python ex2.py
```
The script will load the target audio, embed the watermark, save the resulting file, and display the spectrogram.

## License

This project is licensed under the **MIT License**. See the `LICENSE` file for details.

## Authors
- Malak Laham
