<div align="center">
  <h1> Bot Detector 🤖 </h1>

  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge" />
  <img src="https://img.shields.io/badge/uv-FFD43B?style=for-the-badge" />
  <img src="https://img.shields.io/badge/numpy-013343?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Pandas-101042?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Scikit--Learn-438538?style=for-the-badge" />
  <img src="https://img.shields.io/badge/PyQt-41CD52?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Utility-Machine%20Learning-F7031E?style=for-the-badge" />
</div>

## 📌 Overview

**Bot Detector** is a machine learning-powered desktop application designed for the analysis and classification of Twitter accounts into human and bot categories. It features a sleek Rosé Pine UI and provides real-time probabilistic classification based on account metrics and profile flags.

## 🎯 Objectives

- **Dataset Support:**
  - [**Twitter Human Bots**](https://huggingface.co/datasets/airt-ml/twitter-human-bots)
- **Accurate Classification**: Predict whether a Twitter account is human-operated or automated.
- **Feature Engineering**: Utilize custom metrics like "popularity" to assess account influence.
- **Premium UX**: Deliver a high-performance, responsive GUI using PyQt.

## 🛠 Features

- **ML Classification**: Advanced classification based on followers, activity, and account age.
- **Metrics**: Dynamic gauge bars for probabilistic outputs (Bot vs. Human).
- **Real-Time Analysis**: Instantaneous classification feedback upon metric submission.

## 🎨 Color Palette Reference (RosePine Theme)

| Palette           | Background                                              | Surface                                                 | Muted                                                   | Text                                                    |
| :---------------- | :------------------------------------------------------ | :------------------------------------------------------ | :------------------------------------------------------ | :------------------------------------------------------ |
| **RosePine Moon** | ![#191724](https://img.shields.io/badge/-191724-191724) | ![#1f1d2e](https://img.shields.io/badge/-1f1d2e-1f1d2e) | ![#6e6a86](https://img.shields.io/badge/-6e6a86-6e6a86) | ![#e0def4](https://img.shields.io/badge/-e0def4-e0def4) |
| **RosePine Day**  | ![#faf4ed](https://img.shields.io/badge/-faf4ed-faf4ed) | ![#fffaf3](https://img.shields.io/badge/-fffaf3-fffaf3) | ![#9893a5](https://img.shields.io/badge/-9893a5-9893a5) | ![#575279](https://img.shields.io/badge/-575279-575279) |

## 📂 Project Structure

```text
.
├── assets/                     # UI assets
├── models/                     # Model artifacts
├── results/                    # Performance plots, UI screenshots and demo video
├── dataset.csv                 # Raw Twitter dataset for training/testing
├── main.py                     # Main desktop application logic and PyQt UI
├── model.py                    # Feature engineering and Random Forest model training logic
├── pyproject.toml              # Project configuration and uv dependencies
├── README.md                   # Project documentation
└── uv.lock                     # Pinned dependency lockfile
```

Where the project was initialized using `uv init` command

## 🚀 Working

1. **Data Loading**  
   Load and preprocess Twitter account datasets.

2. **Feature Engineering [`model.py`](model.py)**  
   Calculate popularity, tweet rate, and follower-to-friend ratio.

3. **Model Training [`model.py`](model.py)**  
   Train a Random Forest classifier using the most relevant features selected via Mutual Information.

4. **Web Interface [`main.py`](main.py)**  
   PyQt desktop application for real-time bot classification.

## ⚙️ Installation & Usage

[![Git](https://img.shields.io/badge/Git-F05032?style=plastic)](https://git-scm.com/downloads)
[![Project](https://img.shields.io/badge/Project-Repository-blue?style=plastic)](https://github.com/akshatjasrotia85/bot-detector)

#### 1 Clone the repository

```bash
git clone https://github.com/akshatjasrotia85/bot-detector.git
cd bot-detector
```

#### 2 Sync environment dependencies

[![Uv](https://img.shields.io/badge/Uv-000000?style=plastic)](https://docs.astral.sh/uv/getting-started/installation/)
[![PyQt](https://img.shields.io/badge/PyQt-41CD52?style=plastic)](https://pypi.org/project/PyQt5/)
[![numpy](https://img.shields.io/badge/numpy-blue?style=plastic)](https://pypi.org/project/numpy/)
[![pandas](https://img.shields.io/badge/pandas-darkblue?style=plastic)](https://pypi.org/project/pandas/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-orange?style=plastic)](https://pypi.org/project/scikit-learn/)

```bash
uv sync # creates .venv with all dependencies for extra packages use uv add <package_name>
```

### 🚀 Running the Application

```bash
# Windows
uv run main.py

# Linux/macOS
sudo .venv/bin/python main.py
```

> If not work first run **uv run model.py** then the above command.

## 📽️ Visuals & Results

### 🏠 App Interface

<p align="center">
  <img src="results/ui_dark.png" width="45%" />
  <img src="results/ui_light.png" width="45%" />
</p>

<p align="center">
  <img src="results/values_dark.png" width="45%" />
  <img src="results/values_light.png" width="45%" />
</p>

### 📊 Results

<p align="center">
  <img src="results/result1_dark.png" width="45%" />
  <img src="results/result1_light.png" width="45%" />
</p>

<p align="center">
  <img src="results/result2_dark.png" width="45%" />
  <img src="results/result2_light.png" width="45%" />
</p>

### 🎬 Demo Video

[results/video.mp4](results/video.mp4)

## 🔮 Future Improvements

> Connect directly to Twitter API for automatic metric extraction.

## 👤 Author

[![Email](https://img.shields.io/badge/Email-D14836?style=plastic)](mailto:akshatjasrotia85@gmail.com)
[![YouTube](https://img.shields.io/badge/YouTube-FF0000?style=plastic)](https://youtube.com/@akshatjasrotia85)
[![Instagram](https://img.shields.io/badge/Instagram-E4405F?style=plastic)](https://instagram.com/akshatjasrotia85)
[![X](https://img.shields.io/badge/X-000000?style=plastic)](https://x.com/akshatj85)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=plastic)](https://linkedin.com/in/akshat-jasrotia-6b4445418)
[![Unstop](https://img.shields.io/badge/Unstop-1C4980?style=plastic)](https://unstop.com/u/skenatwz97640)
[![LeetCode](https://img.shields.io/badge/LeetCode-FFA116?style=plastic)](https://leetcode.com/u/akshatjasrotia85/)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=plastic)](https://github.com/akshatjasrotia85)
[![Docker](https://img.shields.io/badge/Docker-2496ED?style=plastic)](https://hub.docker.com/u/akshatj85)
[![Portfolio](https://img.shields.io/badge/Portfolio-FF6B35?style=plastic)](https://akshatjasrotia85.github.io/akshatjasrotia85/)
