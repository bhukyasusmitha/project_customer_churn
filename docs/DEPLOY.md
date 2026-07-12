# Deploying the dashboard

The app is a standard Streamlit app and deploys to Streamlit Community Cloud for
free, with nothing to configure.

## Streamlit Community Cloud

1. Push this repo to GitHub (public is fine).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click "New app" and select:
   - Repository: this repo
   - Branch: `main`
   - Main file path: `app/streamlit_app.py`
4. Under "Advanced settings", pick Python 3.11 (the pinned versions also work on
   3.9 through 3.12).
5. Deploy. The first build installs `requirements.txt` (the lean runtime set),
   which takes a couple of minutes. The app then opens on the bundled sample
   customer list.

## Running the same thing locally

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements-dev.txt
streamlit run app/streamlit_app.py
```

## Notes

- Everything the deployed app needs (the trained model, preprocessor, and a base
  dataset for the SHAP background) is committed, so the build is self-contained.
- `requirements.txt` is intentionally the lean runtime set. The heavier training
  and notebook tools live in `requirements-dev.txt` and are not installed on the
  deployed app.
