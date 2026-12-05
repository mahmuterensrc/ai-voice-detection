# Deep Learning-Based AI Voice Detection

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)
![TorchAudio](https://img.shields.io/badge/TorchAudio-Mel%20Spectrograms-orange)

An end-to-end **AI-generated speech (deepfake audio) detection** project featuring a custom multi-engine synthetic voice dataset (**Shadow Dataset**) and a PyTorch classification pipeline comparing a custom 2D CNN (`DetectorCustom`) against fine-tuned **ResNet-18** transfer learning.

---

## Key Highlights

* **Multi-Engine Synthetic Dataset (`notebooks/data_production.ipynb`):** Built a balanced real vs. synthetic speech dataset anchored on **LibriSpeech (`dev-clean`)** transcripts, generating synthetic counterparts across diverse TTS architectures (**F5-TTS**, **Google Cloud TTS**, **OpenVoice**, **Suno Bark**, **XTTS**) plus unseen out-of-distribution test samples (including **ChatGPT**, **Gemini**, and **NaturalReaders**).
* **Leakage-Free Data Pipeline:** Standardized all audio to **16 kHz, 16-bit PCM Mono** and enforced strict speaker/transcript separation between training, validation, and unseen test sets to prevent data leakage.
* **Acoustic Robustness ("Merciless" Augmentation):** Applied on-the-fly waveform distortions (random low-pass biquad filtering between 3–8 kHz, Gaussian noise injection, random gain scaling) combined with **SpecAugment** (frequency & time masking) on 128-bin Mel-spectrograms so models learn genuine synthesis artifacts rather than recording-channel shortcuts.
* **Model Comparison (`notebooks/train_and_evaluate.ipynb`):** Evaluated a lightweight 3-block custom 2D CNN (`DetectorCustom`) against a fine-tuned pre-trained **ResNet-18** with `AdamW`, `ReduceLROnPlateau`, and early stopping.

---

## Experimental Results

Evaluated on an unseen test set with zero transcript or speaker overlap:

| Model | Overall Test Accuracy | Human Speech | F5-TTS | Google Cloud TTS |
| :--- | :---: | :---: | :---: | :---: |
| **ResNet-18 (Transfer Learning)** | **94.09%** | **98.00%** | **100.00%** | **100.00%** |
| **DetectorCustom (3-Block CNN)** | ~85.2% *(val)* | — | — | — |

---

## Repository Structure

```text
ai-voice-detection/
├── notebooks/
│   ├── data_production.ipynb      # Multi-TTS synthetic audio generation & dataset packaging
│   └── train_and_evaluate.ipynb   # Mel-spectrogram pipeline, augmentations, CNN & ResNet-18 training
├── requirements.txt
└── README.md
```

---

## Usage

1. Clone the repository and install dependencies:
   ```bash
   git clone [https://github.com/mahmuterensrc/ai-voice-detection.git](https://github.com/mahmuterensrc/ai-voice-detection.git)
   cd ai-voice-detection
   pip install -r requirements.txt
   ```
2. **Dataset Generation:** Open `notebooks/data_production.ipynb` in Google Colab (GPU recommended). Provide your own Google Cloud TTS credentials JSON path if regenerating the Google TTS partition.
3. **Training & Evaluation:** Open `notebooks/train_and_evaluate.ipynb`, point `DATA_DIR` to your prepared `Shadow_Dataset` directory (`train/real`, `train/ai`, `val/real`, `val/ai`), and run the training loop.