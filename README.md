# FRED TUYISHIME — UNSUPERVISED MACHINE LEARNING

Streamlit testing site for two unsupervised learning projects.

1. **Project 1:** Isoko Customer Segmentation
2. **Project 2:** Financial Inclusion Behaviour in Rwanda

## Main file

Use **`app.py`**.

## How to test

1. Open the app.
2. Choose a project card.
3. Change a record and click **Test this record**.
4. Use **Back** to choose the other project.
5. Upload a CSV to test many records.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub: [https://github.com/TuyFred/Fred-unsupervised-learning](https://github.com/TuyFred/Fred-unsupervised-learning)
2. Sign in at [https://share.streamlit.io](https://share.streamlit.io)
3. Create an app with repository `TuyFred/Fred-unsupervised-learning`, branch `main`, and main file `app.py`.

## Notes

- Both datasets are simulated training files.
- Project 2 uses a simulated / synthetic survey-style dataset.
- Saved pipelines match the original notebook cluster labels.
