# Public App Deployment

This project is ready for Streamlit Community Cloud.

## Direct Deployment Steps

1. Create a GitHub repository and upload this folder.
2. Open https://share.streamlit.io/
3. Choose `Create app`.
4. Select the repository and branch.
5. Set main file path to:

```text
dashboard/app.py
```

6. Click `Deploy`.

Streamlit will install `requirements.txt` and produce a public URL that can be opened in Chrome.

## Local Link

After running `run_app.bat`, open:

```text
http://localhost:8501
```

This local link works on your computer. A public internet link requires the Streamlit/GitHub deployment above.

