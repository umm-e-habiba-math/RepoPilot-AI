# RepoPilot AI: GitHub Repository Analyst Agent

RepoPilot AI is a Streamlit + CrewAI application powered by Google Gemini and the public GitHub REST API. It inspects public GitHub repositories, visualizes language distributions, summarizes documentation safely, and answers follow-up technical questions grounded strictly in verified API tool outputs.

## Features

- **Single Grounded CrewAI Agent (`RepositoryAnalystAgent`)**: Answers technical questions exclusively from live tool results, reports missing information transparently, and treats repository/README content as untrusted data.
- **Three Real GitHub REST API Tools**:
  1. **Repository Info Tool**: Fetches owner, name, description, stars, forks, and open issues count (explicitly noting that GitHub's `open_issues_count` includes open pull requests).
  2. **Language Analyzer Tool**: Retrieves exact byte counts and percentage shares across programming languages.
  3. **README Reader Tool**: Fetches, base64-decodes, and safely truncates lengthy README files.
- **Model Resilience & Fallback Chain**: Uses `gemini/gemini-3.8-flash` first, with exponential backoff on HTTP `429`/`503` errors and automatic fallback to `gemini/gemini-3.5-flash` and `gemini/gemini-3.5-flash-lite`. Displays which model generated each response.
- **Live Agent Activity Telemetry**: Tracks real tool invocations (`tool_name`, `status`, `duration_ms`) in the UI.
- **Optional MongoDB Atlas Long-Term Memory**: Stores user preferences and upserts analyzed repository records without duplicates, falling back smoothly to session memory when disconnected.

## Project Structure

```text
├── app.py              # Streamlit GitHub-inspired dashboard & chat interface
├── agent.py            # CrewAI RepositoryAnalystAgent, key validation & Gemini fallback chain
├── tools.py            # Three CrewAI tools with session caching & live execution telemetry
├── github_client.py    # Unauthenticated GitHub REST API client & URL parser
├── memory_store.py     # Optional MongoDB Atlas persistence with session fallback
├── requirements.txt    # Pinned Python 3.12 dependencies
└── README.md           # Documentation & browser-only deployment guide
```

## Browser-Only Deployment on GitHub & Streamlit Community Cloud

You can deploy RepoPilot AI completely from your web browser without using a terminal:

### Step 1: Create a New GitHub Repository
1. Sign in to [GitHub](https://github.com) in your browser and click **+** (top-right) -> **New repository**.
2. Name the repository `repopilot-ai`, choose **Public** (or **Private**), and click **Create repository**.

### Step 2: Upload the Project Files
1. Extract `RepoPilot_AI.zip` on your computer so you can see the 7 root files (`app.py`, `agent.py`, `tools.py`, `github_client.py`, `memory_store.py`, `requirements.txt`, `README.md`).
2. On your new GitHub repository page, click **uploading an existing file**.
3. Drag and drop all **7 files** directly into the upload area (ensure they are at the repository root, not inside a subfolder).
4. Scroll down and click **Commit changes**.

### Step 3: Deploy on Streamlit Community Cloud with Python 3.12
1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with your GitHub account.
2. Click **Create app** (or **New app**) and select **Deploy a public app from GitHub** (or choose your repository).
3. Select:
   - **Repository**: `<your-username>/repopilot-ai`
   - **Branch**: `main`
   - **Main file path**: `app.py`
4. Click **Advanced settings** before deploying:
   - Under **Python version**, explicitly select **3.12**.
   - Click **Save**.
5. Click **Deploy!** and wait for Streamlit Community Cloud to install the dependencies from `requirements.txt`.

### Step 4: Use the App
1. Get a free API key from [Google AI Studio](https://aistudio.google.com/apikey).
2. Paste your **Gemini API Key** into the sidebar of your deployed RepoPilot AI app and click **Validate Key**.
3. *(Optional)* Enter a MongoDB Atlas connection string (`mongodb+srv://...`) in the sidebar if you want persistent cross-session history.
4. Enter any public GitHub URL (for example, `https://github.com/streamlit/streamlit`) and click **Analyze Repository**.
