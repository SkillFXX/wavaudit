# WavAudit

A lightweight Python CLI tool to compare a lossless audio file (WAV, FLAC) against its lossy counterpart (MP3, OGG) and detect fake or transcoded lossless files.

## Features

- **Spectral Analysis**: Compares average energy across frequency bands and detects brickwall high-frequency cutoffs.
- **Sample-Accurate Null Test**: Aligns both tracks via FFT cross-correlation and measures the residual signal (SNR and dBFS).
- **Dynamics Check**: Inspects peak levels, RMS, crest factor, and lossy encoding overshoots (> 0 dBFS).
- **Automated Verdict**: Summarizes forensic indicators into a clear authenticity status.
- **Export Options**: Save reports as plain text or JSON.

## Installation

Requires Python 3.8+.

```bash
git clone [https://github.com/your-username/WavAudit.git](https://github.com/your-username/WavAudit.git)
cd WavAudit
pip install -r requirements.txt
```

## Usage

```bash
python wavaudit.py <lossless_file> <lossy_file>
```

## Examples

```bash
# Basic analysis
python wavaudit.py track.wav track.mp3

# Export text and JSON reports
python wavaudit.py track.wav track.mp3 -o report.txt --json report.json
```