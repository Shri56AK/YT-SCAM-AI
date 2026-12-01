# YT-SCAM AI
### YouTube Comment Spam Detection using NLP and Machine Learning

YT-SCAM AI is an end-to-end machine-learning project based on the original YouTube comment dataset and notebook. It trains and evaluates text classifiers, calibrates spam scores, provides explainability for supported linear models, and exposes both a Streamlit interface and FastAPI endpoint.

> **Dataset note:** The CSV is not included. Use your own authorised copy of `Youtube-Spam-Dataset.csv`. The project does not contain a pre-trained model; train locally before running inference.

## Main features
- Uses the original notebook fields: `CONTENT`, `AUTHOR`, `VIDEO_NAME`; target `CLASS`.
- TF-IDF with unigrams/bigrams and up to 5,000 terms.
- Leakage-safe preprocessing inside an sklearn Pipeline.
- Stratified train/test split and Stratified K-Fold cross-validation.
- GridSearchCV hyperparameter tuning for Linear SVM, Logistic Regression, Random Forest and Extra Trees.
- Model selection by mean cross-validation F1; final test set is held out until final evaluation.
- Class-weight balancing; no synthetic oversampling of sparse text features.
- Calibrated spam probability estimate.
- Confusion matrix, classification report and CV comparison saved under `reports/`.
- Term-level explanations for selected linear models when supported.
- Streamlit dashboard with individual comment analysis, session history and CSV export.
- Optional YouTube Data API v3 public-comment retrieval.
- FastAPI `/predict` and `/health` endpoints.

## Project structure
```text
yt-scam-ai/
├── app.py
├── requirements.txt
├── .env.example
├── src/
│   ├── api.py
│   ├── config.py
│   ├── data.py
│   ├── predict.py
│   ├── train.py
│   └── youtube.py
├── data/raw/       # Put the CSV here; ignored by Git
├── models/         # Trained model; ignored by Git
├── reports/        # Generated metrics and plots; ignored by Git
└── tests/
```

## Dataset format
The CSV must include:
- `CONTENT`: comment text
- `CLASS`: binary label (`0` = not spam, `1` = spam)

`AUTHOR` and `VIDEO_NAME` are used if present; if absent, empty values are substituted. The original notebook combined these three text fields. Extra columns are ignored. Rows with empty comment text are dropped and exact duplicate labelled comments are removed.

## Setup on Windows (PowerShell)
```powershell
cd path	o\yt-scam-ai
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If activation is blocked by PowerShell policy, use:
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Add your dataset
Option A — copy the CSV into:
```text
data/raw/Youtube-Spam-Dataset.csv
```
Option B — keep it in its current location and pass its full path to the training command (quotes are important when folders contain spaces).

Example using the path supplied for this project:
```powershell
python -m src.train --data "C:\Users\KIIT0001\Desktop\Python folder\YT COMMENTS\Youtube-Spam-Dataset.csv"
```
Or, after copying it into `data/raw/`:
```powershell
python -m src.train
```

## Train, tune and evaluate
```powershell
python -m src.train
```
Optional:
```powershell
python -m src.train --data "C:\path\to\Youtube-Spam-Dataset.csv" --folds 5
```
Training can take a while because GridSearchCV fits multiple configurations. It will:
1. Split the labelled data into stratified train and test sets.
2. Run stratified cross-validation and GridSearchCV using training data only.
3. Select the model with the best mean CV F1.
4. Calibrate the selected model using training folds only.
5. Evaluate once on the held-out test set.
6. Save `models/yt_scam_pipeline.joblib`, `reports/evaluation.json`, `reports/cv_results.csv`, and `reports/confusion_matrix.png`.

The model selection metric is F1 for the spam class. Review precision and recall too: a high recall may catch more spam but can also flag more legitimate comments. Reported performance depends on the dataset and split; do not assume earlier notebook scores will reproduce.

## Run the Streamlit app
```powershell
streamlit run app.py
```
Open the local URL Streamlit prints (usually `http://localhost:8501`).

## Optional: analyse public comments from a YouTube video
1. Enable **YouTube Data API v3** for a Google Cloud project and create an API key.
2. Set the key in PowerShell for the current terminal:
```powershell
$env:YOUTUBE_API_KEY="YOUR_API_KEY"
```
3. Start Streamlit and use the **Analyse a YouTube video** tab. Enter the video ID (the part after `v=` in a standard YouTube URL).
4. The app fetches up to 100 public top-level comments per request and classifies them. YouTube API quotas, disabled comments, private videos, and API restrictions may prevent retrieval.

Do not commit API keys. `.env` is ignored by Git; `.env.example` is only a template.

## Run the FastAPI service
```powershell
uvicorn src.api:app --reload
```
- Health: `http://127.0.0.1:8000/health`
- Interactive docs: `http://127.0.0.1:8000/docs`

Example request:
```powershell
$body = @{ content = "Congratulations, click this link to claim a free prize"; author = "ExampleUser" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -ContentType "application/json" -Body $body
```

## Tests
```powershell
pytest -q
```

## Push to GitHub
Create an empty GitHub repository named `yt-scam-ai`, then from this folder:
```powershell
git init
git add .
git commit -m "Initial commit: YT-SCAM AI spam detection"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/yt-scam-ai.git
git push -u origin main
```
Replace `YOUR-USERNAME` with your GitHub username. The dataset, trained model, generated reports, virtual environment and API keys are excluded from Git by `.gitignore`.

## Methodology notes and limitations
- TF-IDF is fitted within each training fold, preventing vocabulary leakage from validation/test text.
- Class weights are used instead of SMOTE because sparse TF-IDF vectors are high-dimensional; synthetic interpolated text vectors can be difficult to interpret and need careful validation.
- PCA was removed because it densifies sparse TF-IDF data and is not required for these linear text classifiers.
- The held-out test set is not used for model selection or hyperparameter tuning.
- Probability scores are calibrated estimates on this dataset, not certainty or a guarantee of safety.
- The dataset labels represent the source dataset's spam definition. They do not guarantee detection of all scams, phishing, malicious links or financial fraud.
- The optional YouTube integration only fetches public top-level comments and requires a valid API key and available quota.
- This is an educational moderation aid. Human review is recommended before consequential moderation decisions.

## Decision policy: spam, scam-risk and creator promotion

The supplied training dataset has a **binary** target (`CLASS`: 0 = not spam, 1 = spam). It does not provide separate, verified scam labels or a creator-promotion label. For that reason, this project does not claim to have trained a three-class scam detector.

The application now uses a transparent two-stage decision process:

1. The trained ML model predicts `spam` or `not_spam` and provides a calibrated spam score.
2. A small, inspectable rules layer routes comments matching selected scam-like phrases or creator self-promotion patterns to `manual_review`.

Final outcomes:
- `spam`: the ML classifier predicts spam and no review rule overrides the decision.
- `not_spam`: the ML classifier does not predict spam and no review rule is triggered.
- `manual_review`: a scam-like phrase or likely creator self-promotion pattern was detected. This is **not** a claim that the comment is fraudulent or abusive; a person should review it.

Current policy examples include giveaway/prize-claim language, guaranteed-income claims, account-verification threats, and phrases such as "check out my channel" or "subscribe to my channel". A URL by itself does not cause a scam classification. Rules are deliberately visible in `src/policy.py` and should be reviewed/adjusted for the moderation policy you want.

**Important limitation:** keyword rules can miss new scams and can flag harmless comments. Sarcasm/context is not reliably understood by the current TF-IDF model. To train a genuine multi-class model that distinguishes ordinary spam, scams, legitimate creator promotion, and normal comments, create and manually verify a dataset with separate labels, then update the training pipeline and evaluate each class independently. Do not treat the current binary dataset as evidence of scam-specific accuracy.

The model file trained before this policy update remains compatible; no retraining is required to use the new manual-review routing. Run the tests with `pytest -q` after updating the project.
