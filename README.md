# Basil-Health-EEG-Research-Assignment

# EEG Signal Analysis: Baseline Features and Recurrence-Based Features

## 1. Project Overview

This project investigates whether recurrence-based and recurrence network features provide additional information about EEG brain states beyond baseline EEG features.

The analysis uses forehead EEG recordings from the PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB), focusing on the eyes-open and eyes-closed baseline conditions.

## 2. Dataset

- **Dataset:** PhysioNet EEG Motor Movement/Imagery Database (EEGMMIDB)
- **Subjects:** 21–50 (30 participants)
- **Runs:** Run 1 (Eyes Open) and Run 2 (Eyes Closed)
- **Channels:** Fp1 and Fp2
- **Sampling frequency:** 160 Hz
- **Window length:** 6 seconds (960 samples)

The dataset can be accessed from [PhysioNet EEGMMIDB](https://physionet.org/content/eegmmidb/1.0.0/).

## 3. Project Structure

```text
Basil-Health-EEG-Research-Assignment/
│
├── main.py
├── config.py
├── audit.py
├── windows_all.py
├── baseline_features.py
├── recurrence_features.py
├── requirements.txt
├── README.md
├── DECISIONS.md
├── PREDICTIONS.md
|── Report.pdf
├── Embedding Dimension calculation/
│   ├── FNN code
│   └── FNN image
│
├── Results/
│   ├──Recurrence plots
│   ├── audit.csv
|   ├── baseline_features.csv
│   ├── filtered EEG images.png
|   ├── processing_log.csv
│   ├── windows_metadata.csv
|   
└── 
```

## 4. Requirements

- Python 3.12
- MNE
- NumPy
- SciPy
- Pandas
- Matplotlib

## 5. Installation

Clone the repository:

```bash
git clone https://github.com/Sruthisl94/Basil-Health-EEG-Research-Assignment
cd Basil-Health-EEG-Research-Assignment
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## 6. Running the Pipeline

Run the following command from the project directory:

```bash
python main.py
```

The main script executes the analysis stages in sequence:

1. Data download and quality assessment.
2. EEG preprocessing and windowing.
3. Conventional baseline feature extraction.
4. Recurrence quantification analysis (RQA).
5. Recurrence network (RN) feature extraction.

The required embedding dimensions for Fp1 and Fp2 are predefined in `config.py`, based on a separate false nearest neighbours (FNN) analysis.

## 7. Outputs

The pipeline generates the following outputs:

* Data quality assessment results.
* Preprocessed EEG windows and metadata.
*  Band-power and Hjorth features.
* RQA and RN feature tables.

Representative recurrence plots were generated for the eyes-open and eyes-closed conditions using the same subject and EEG channel. The plots were constructed from individual 6-second EEG windows using time-delay embedding and a 5% target recurrence rate. These visualisations provide a qualitative comparison of the temporal recurrence patterns under the two conditions. The recurrence plots are provided in the Results/recurrence_plots/ directory of the GitHub repository.
The Results/ directory contains the analysis outputs generated during this study, including relevant figures, baseline and recurrence based feature details.
The pipeline also generates intermediate data and feature files in data/windowed/ when executed. These files are not included in the repository and are generated locally during pipeline execution.

## 8. Documentation

- `DECISIONS.md`: Methodological choices and parameter settings.
- `PREDICTIONS.md`: Initial predictions made before evaluating the results.
- `Report.pdf`: Summary of the work completed and findings.

## 9. Reproducibility

The analysis is organised into separate Python scripts and executed through a single entry point (`main.py`). The parameters used in the analysis are maintained in `config.py`.
