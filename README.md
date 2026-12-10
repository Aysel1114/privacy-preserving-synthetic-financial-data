# Privacy-Preserving Synthetic Financial Data Generation

A project focused on generating synthetic financial data while preserving data utility and reducing privacy risks, with an emphasis on privacy-aware data sharing and data protection requirements.

## Live Demo

**[Open Streamlit App](https://privacy-preserving-synthetic-financial-data-fwufxqmq89vetvq4dk.streamlit.app/)**

## Project Overview

This project explores synthetic financial data generation as an approach to enabling data analysis and sharing while minimizing the exposure of sensitive information.

The project applies and compares two synthetic data generation approaches:

- **CTGAN (Conditional Tabular GAN):** A deep learning-based approach for generating synthetic tabular data.
- **Gaussian Copula:** A statistical approach for modeling dependencies between variables and generating synthetic data.

The generated datasets are evaluated in terms of data utility, similarity to real data, and potential privacy risks.

## Methodology

The project workflow includes:

1. Financial dataset preparation and preprocessing.
2. Synthetic data generation using CTGAN and Gaussian Copula.
3. Evaluation of synthetic data quality and statistical similarity.
4. Privacy risk assessment using:
   - Data Consistency and Relationships (DCR) analysis.
   - Exact-match analysis.
   - Membership Inference evaluation.
5. Comparative analysis of the generation methods.

## Evaluation

The evaluation focuses on two main aspects:

**Data Utility**
- Statistical similarity between real and synthetic datasets.
- Preservation of data distributions and relationships.
- Comparative evaluation of CTGAN and Gaussian Copula.

**Privacy Assessment**
- Distance-based privacy analysis (DCR).
- Exact-match detection.
- Membership Inference analysis to investigate potential disclosure risks.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- SDV (Synthetic Data Vault)
- CTGAN
- Gaussian Copula
- Streamlit
- Matplotlib / Seaborn

## Repository Structure

```text
├── app.py
├── requirements.txt
├── README.md
└── data/
    ├── train.csv
    ├── synthetic_ctgan_pay_numeric_cond.csv
    ├── synthetic_gc_pay_numeric.csv
    ├── final_comparison.csv
    └── membership_inference.csv
```

## Run Locally

Clone the repository:

```bash
git clone https://github.com/Aysel1114/privacy-preserving-synthetic-financial-data.git
cd privacy-preserving-synthetic-financial-data
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## Team 3

- Ismayil
- Aysel
- Ali
- Ravana

## Project Title

**Generating Synthetic Financial Data Compliant with Privacy Laws**
