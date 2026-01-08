# Hybrid ANC: Deep Learning & RL Based Active Noise Control

**Author:** Tarık Erdoğan  
**Status:** Term 1 Completed (Simulation & Real-Time PC Demo)  
**Target Platform:** STM32H7 (Embedded)

## 📌 Project Overview
This project implements a lightweight **Hybrid Active Noise Cancellation (ANC)** system designed for embedded devices. It combines a **Supervised Convolutional Neural Network (Tiny-U-Net)** for spectral masking with a **Reinforcement Learning (PPO) Agent** that dynamically adjusts noise suppression aggressiveness based on environmental conditions.

The goal is to provide **high-quality noise reduction** (removing motor hum, traffic noise) while preserving **speech naturalness**, all within the strict latency (<15ms) and memory (<1MB) constraints of microcontrollers.

## 🚀 Key Features
*   **Hybrid Architecture:**
    *   **Tiny-U-Net:** A custom Depthwise Separable CNN (only ~71k params) that predicts noise masks in the STFT domain.
    *   **PPO Agent:** A Reinforcement Learning "Brain" that observes noise statistics and controls the CNN's output gain for 3 frequency bands (Low, Mid, High).
*   **Real-Time Optimized:**
    *   Uses 16ms windows with 50% overlap.
    *   Current PC Python Demo runs in **7.4ms** per frame (well within real-time limits).
*   **Embedded-Ready:** Designed specifically for **STM32H7** (ARM Cortex-M7), using integer-friendly operations and low memory footprint.

## 🛠️ Installation & Usage
1.  **Install Dependencies:**
    ```bash
    pip install torch numpy pyaudio torchaudio matplotlib
    ```
2.  **Run Real-Time Demo (PC):**
    ```bash
    python demo_stream.py
    ```
    *   *Controls:* Press 't' to toggle Denoising, 'm' for Manual/Auto mode.

## 📊 Results (Term 1)
| Metric | Baseline (Noisy) | **Hybrid ANC (Ours)** | Improvement |
| :--- | :--- | :--- | :--- |
| **SNR** | 6.10 dB | **10.60 dB** | **+4.5 dB** |
| **STOI** | 0.84 | **0.89** | **+0.05** |
| **PESQ** | 1.25 | **1.79** | **+0.54** |

> **Note:** The system outperforms classical RLS algorithms in speech naturalness and adapts better to non-stationary noise than static deep learning models.

## 📂 Project Structure
*   `models/`: Contains `model.py` (Tiny-U-Net) and `ppo_agent.py`.
*   `scripts/`: Utils for dataset loading (`dataset.py`) and metrics (`metrics.py`).
*   `thesis/`: Full LaTeX documentation and reports.
*   `checkpoints/`: Pre-trained model weights.
