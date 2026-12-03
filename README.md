# BizFlow AI
**AI-Powered Business Operations & Decision Assistant**  
Course: ITAI-2372

BizFlow AI is a course prototype that analyzes business requests and supports operational decision-making. It uses an NLP text-classification pipeline to recommend a request category, applies transparent keyword rules to estimate priority, maps requests to departments, drafts a suggested response, and requires human review before a recommendation is approved or rejected.

## Features
- NLP request classification using TF-IDF + Logistic Regression
- Rule-based priority estimate with a visible explanation
- Department routing recommendations
- Suggested response drafting
- Request tracking and filtering
- Human approval/rejection workflow with reviewer notes
- Operational dashboard and model information

## Architecture
1. User submits a business request.
2. TF-IDF transforms request text into numerical features.
3. Logistic Regression predicts one of five request categories.
4. Transparent rules estimate priority.
5. Category-to-department mapping recommends a team and action.
6. A response draft is generated.
7. A human reviewer approves or rejects the recommendation.
8. SQLite stores the request and review history.

## Technologies
Python, Streamlit, scikit-learn, TF-IDF, Logistic Regression, Pandas, Plotly, SQLite, GitHub.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Open the local URL printed by Streamlit.

## Deploy online with Streamlit Community Cloud
1. Push this repository to GitHub.
2. Sign in to Streamlit Community Cloud using GitHub.
3. Create an app and select this repository, branch, and `app.py`.
4. Deploy.

**Persistence note:** This prototype uses a local SQLite file. On many hosted app platforms, local files may be ephemeral or reset during redeployment/restarts. For durable multi-user production storage, replace SQLite with a managed database such as PostgreSQL/Supabase and configure secrets. Do not store real customer or sensitive personal data in this course prototype.

## Dataset and model
The `data/` folder contains synthetic training examples. The `models/` folder contains the fitted scikit-learn pipeline and model evaluation report. The model can be regenerated using the notebook in `notebook/`.

## Responsible-use limitations
- Dataset examples are synthetic and template-generated.
- Strong test performance on synthetic data does not demonstrate real-world performance.
- Priority assessment is a transparent heuristic, not a trained risk model.
- The suggested response is a template draft, not an autonomous message.
- Human review is required before a recommendation is approved.
- Do not use for real financial, legal, safety-critical, or other high-impact decisions.

## Project status
Course prototype in development for ITAI-2372.
