# Smart AC Advisor

A Streamlit application that recommends an air-conditioning mode using synthetic room data and several machine-learning and rule-based techniques.

**Live app:** https://midothedrag-dotcom-smart-ac-advisor-index-bximjn.streamlit.app/

**Source code:** https://github.com/midothedrag-dotcom/smart-ac-advisor

## Features

- K-nearest neighbors prediction
- Softmax regression with gradient descent
- Bayesian updates for the user's "too hot" belief
- Rule-based final mode selection
- Model probability charts and nearest-neighbor evidence
- Test accuracy and confusion matrix

## Recommended modes

- Off
- Eco (26C)
- Cool (24C)
- Strong (22C)

## Run locally

```powershell
python -m pip install -r requirements.txt
python -m streamlit run index.py
```

Open the local URL shown by Streamlit, usually http://localhost:8501.

## Run the tests

```powershell
python index.py
```

The test suite reports pass/fail results and model accuracy.

## Deploy on Streamlit Community Cloud

1. Push the project to GitHub.
2. Open Streamlit Community Cloud.
3. Select the repository and set:
   - Branch: `master`
   - Main file path: `index.py`
4. Deploy.

## Project files

- `index.py` - application code, synthetic data, tests, and Streamlit interface
- `requirements.txt` - Python dependencies
- `.streamlit/config.toml` - Streamlit server configuration
