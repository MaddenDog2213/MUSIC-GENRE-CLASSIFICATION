# 🎵 Music Genre Classification Using Machine Learning

## Overview
This project uses machine learning to classify music into eight different genres by analyzing numerical features extracted from MP3 audio files.

Using the **FMA-small dataset**, Python, and audio processing libraries, I built a pipeline that transforms audio into numerical data, extracts meaningful audio features, and trains machine learning models to predict music genres.

My best-performing model was a **Support Vector Machine (SVM)**, achieving **52.85% test accuracy**.

## Dataset
- **Dataset:** [Free Music Archive (FMA-small)](https://github.com/mdeff/fma)
- **Total tracks:** 8,000
- **Successfully processed:** 7,994
- **Genres:** 8

The eight genres are:
- Electronic
- Experimental
- Folk
- Hip-Hop
- Instrumental
- International
- Pop
- Rock

## Features Extracted
I used Librosa to extract 55 numerical features from each audio track:

| Feature | Description |
|---|---|
| Tempo | Estimated beats per minute (BPM) |
| RMS | Measures audio signal energy |
| Spectral Centroid | Represents spectral brightness |
| MFCCs | Describe characteristics of the sound's spectral envelope |
| Chroma | Represents energy across 12 musical pitch classes |

Both the mean and standard deviation were calculated for several features to capture average characteristics and variation throughout each track.

## Technologies Used
- **Python** – Main programming language
- **Librosa** – Audio processing and feature extraction
- **Pandas** – Data organization and analysis
- **NumPy** – Numerical calculations
- **Matplotlib / Seaborn** – Data visualization
- **Scikit-learn** – Machine learning and model evaluation
- **Jupyter Notebook** – Development and experimentation

## Machine Learning Models
I experimented with multiple classification algorithms:

- Random Forest
- Extra Trees
- Support Vector Machine (SVM)

I also used:
- StandardScaler for feature scaling
- GridSearchCV for hyperparameter tuning
- Five-fold cross-validation for model evaluation
- Confusion matrices and classification reports to analyze predictions
- Permutation importance to investigate influential features

## Results

| Model | Test Accuracy |
|---|---:|
| Random Forest (28 features) | 46.15% |
| Random Forest (55 features) | 48.17% |
| Extra Trees (tuned) | 51.03% |
| **SVM (tuned)** | **52.85%** |

The SVM model performed best on the test dataset.

One challenge was classifying Pop music, which had the lowest recall. This highlighted how difficult it can be to distinguish between genres with overlapping audio characteristics.

## Project Structure

```text
Music-Analysis/
├── notebooks/
│   └── 01_dataset_exploration.ipynb
├── results/
│   ├── music_features.csv
│   └── music_features_v2.csv
└── README.md
```

## Running the Project

1. Clone this repository:
   ```bash
   git clone <your-repository-url>
   ```

2. Download the FMA-small dataset and metadata from the [FMA repository](https://github.com/mdeff/fma).

3. Install the required libraries:
   ```bash
   pip install numpy pandas librosa matplotlib seaborn scikit-learn jupyter
   ```

4. Open Jupyter Notebook:
   ```bash
   jupyter notebook
   ```

5. Open the project notebook and run the cells to explore the dataset and analyze the extracted features.

*Note: Update dataset paths in the notebook to match your local setup. The audio dataset is not included in this repository.*

## What I Learned

Through this project, I gained hands-on experience with:

- Audio signal processing and feature extraction
- Exploratory data analysis and visualization
- Machine learning classification algorithms
- Support Vector Machines and decision trees
- Hyperparameter tuning and cross-validation
- Model evaluation and error analysis
- Python data science libraries

## Future Improvements
- Improve classification accuracy, especially for difficult genres like Pop.
- Experiment with additional audio features.
- Explore deep learning approaches.
- Build a more interactive music classification interface.

---

**Author:** Nolan Hummel

*Created as a personal machine learning and data science portfolio project.*
