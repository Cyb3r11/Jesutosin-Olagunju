# Deploy the pneumonia classification demo

The Streamlit entry point is `Build/web_app.py`. The trained model is expected at
`Build/svm_model.pkl`.

## 1. Add the trained model with Git LFS

The model file is approximately 68.3 MiB. Track it with Git LFS rather than
committing it as an ordinary Git blob.

Install Git LFS, then from the repository root run:

```bash
git lfs install
git lfs track "Build/svm_model.pkl"
```

The repository includes a `.gitattributes` rule for this path. Copy your own
trusted `svm_model.pkl` into the `Build` folder, then commit and push the
model and the LFS attributes to this feature branch.

Do not load pickle files from unknown sources. Pickle deserialization can
execute code; only use the model artifact you trained or otherwise trust.

## 2. Run locally

Use Python 3.12 in a virtual environment:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run Build/web_app.py
```

## 3. Deploy with Streamlit Community Cloud

1. Push the branch after adding the model through Git LFS.
2. In Streamlit Community Cloud, create an app from this repository.
3. Select branch `feature/streamlit-web-app`.
4. Set the main file path to `Build/web_app.py`.
5. Deploy and test with a permitted sample image.

## Important

This is an educational research prototype, not a clinically validated
diagnostic system. Do not upload identifiable patient records or use its
outputs to make clinical decisions. The current app keeps prediction history
in the active session only; it does not provide durable patient-record storage.
