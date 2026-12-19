# FRED TUYISHIME — UNSUPERVISED MACHINE LEARNING

**Discover Patterns. Understand Behaviour. Make Data-Driven Decisions.**

This repository contains one Streamlit application that presents two unsupervised machine learning practicals:

1. **Project 1:** Customer Segmentation Using Unsupervised Learning — Isoko Supermarket
2. **Project 2:** Segmenting Financial Inclusion Behaviour in Rwanda Using Unsupervised Learning

The website is an academic and technical portfolio. Lecturers, students and other visitors can inspect the original methods, review the reported results, and test both clustering models from one public link.

## Important notes

- Both project datasets are simulated training files.
- Project 2 uses a **SIMULATED / SYNTHETIC** survey-style dataset. Results are not official Rwanda national statistics and are not actual population estimates.
- Original trained `.joblib` files were not present in the submitted folders. The pipelines in `scripts/train_models.py` were retrained from the original notebooks and checked against the saved notebook cluster labels. After retraining, both label sets matched the notebooks exactly.

## Application structure

```text
app.py
requirements.txt
README.md
runtime.txt
.streamlit/config.toml
models/
  isoko_pipeline.joblib
  financial_pipeline.joblib
  training_summary.json
data/
  isoko_customers.csv
  financial.csv
  isoko_labeled.csv
  financial_labeled.csv
utils/
  isoko_processing.py
  financial_processing.py
  prediction.py
  visualization.py
pages/
  home.py
  isoko.py
  financial_inclusion.py
  comparison.py
  methodology.py
  about.py
scripts/
  train_models.py
```

Each project has its own preprocessing objects, scaler, K-Means model and PCA transformation.

## Run locally

```bash
pip install -r requirements.txt
python scripts/train_models.py
streamlit run app.py
```

Then open the local URL shown in the terminal.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub: [https://github.com/TuyFred/Fred-unsupervised-learning](https://github.com/TuyFred/Fred-unsupervised-learning)
2. Sign in at [https://share.streamlit.io](https://share.streamlit.io) with the GitHub account that owns the repository.
3. Click **Create app**.
4. Choose **Yup, I have an app**.
5. Set:
   - Repository: `TuyFred/Fred-unsupervised-learning`
   - Branch: `main`
   - Main file path: `app.py`
6. Open **Advanced settings** and select a supported Python version. Python 3.12 is a suitable choice.
7. Click **Deploy**.
8. Wait for the build to finish, then open the public `https://<app-name>.streamlit.app` URL.
9. Test Home, both project dashboards, one-record assignment, CSV upload, downloads, comparison, methodology and About.

No passwords or private credentials are required.

## Testing checklist

- Confirm both model files load.
- Confirm Project 1 assigns known customers to the original notebook clusters.
- Confirm Project 2 assigns known respondents to the original notebook clusters.
- Upload the sample CSV files and download the segmentation results.
- Submit incomplete forms and confirm that the app rejects them.
- Review dashboards on desktop and a narrow/mobile width.

## Local testing completed before publication

The retrained pipelines were compared with the original notebook outputs:

- Isoko original file: 300/300 cluster labels matched the notebook. Customer `C239` was assigned to Cluster 1.
- Financial original file: 1,500/1,500 cluster labels matched the notebook. Respondent `SYN00001` was assigned to Cluster 2.
- Incomplete individual forms were rejected for both projects.
- The local Streamlit app loaded Home, both project dashboards, comparison, methodology and About.
- Browser checks confirmed one-record assignment for both projects and a usable mobile layout with the sidebar navigation.

A public Streamlit Community Cloud URL is available only after the GitHub repository is connected and the app is deployed.

## Original academic sources

- `ISOKO_CUSTOMER_SEGMENTATION/notebooks/Question_1_Customer_Segmentation.ipynb`
- `financial intelligence-unispervised/notebooks/Question2.ipynb`
- `reports/Question2_Report.docx`

The Streamlit app displays the original reported metrics. It does not invent new cluster names or new model scores.
