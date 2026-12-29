# Loss Landscape & Gradient Optimization Comparison Engine

An interactive Streamlit implementation of the activity report.

## Features
- Rosenbrock, Beale and Rastrigin benchmark functions
- SGD, Momentum, RMSprop and Adam
- Shared initial point for optimizer comparisons
- 3D loss landscape, contour trajectories and convergence plot
- Final loss and parameter comparison table

## Run locally (Windows)
1. Install Python 3.10 or newer from https://www.python.org/downloads/
2. During installation, select **Add Python to PATH**.
3. Extract the ZIP file.
4. Open the extracted `loss_landscape_engine` folder.
5. Click the folder address bar, type `cmd`, and press Enter.
6. Run:

```bash
py -m venv .venv
.venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The app should open in your browser at `http://localhost:8501`.
To stop it, return to Command Prompt and press `Ctrl + C`.

## Publish on GitHub and Streamlit Community Cloud
1. Create a GitHub account at https://github.com/ if you do not already have one.
2. Create a **New repository**. Give it a name such as `loss-landscape-optimizer`.
3. Set the repository to **Public** if you want anyone with the link to view the code.
4. Upload `app.py`, `requirements.txt`, and optionally `README.md` to the repository's root.
5. Open https://share.streamlit.io/ and sign in with GitHub.
6. Choose **Create app**, select your repository, branch (usually `main`), and main file path `app.py`.
7. Deploy. Streamlit will install the packages from `requirements.txt` and host the app.
8. Copy the generated `https://....streamlit.app` URL and test it in a private/incognito browser window.

The GitHub repository URL displays the source code. The Streamlit URL runs the interactive application. Share the Streamlit URL when you want someone to open and use the project.

## Notes
- Keep `app.py` and `requirements.txt` in the repository root unless you change the main file path during deployment.
- Do not upload passwords, API keys, or private information. This project does not require an API key.
- If you edit the code and push the changes to GitHub, Streamlit Community Cloud normally rebuilds/redeploys the app automatically.
- Results can differ from the report's sample table if learning rates, stopping tolerance, or iteration limits differ. The app calculates results live rather than hard-coding the report's numbers.
