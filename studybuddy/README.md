# AI Study Buddy

A simple, mobile-friendly web app where a student enters a topic or pastes study notes and gets a short explanation, 2 examples, and a 4-question multiple-choice quiz with saved scores.

## Run Locally

1. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   venv\Scripts\activate   # Windows
   # source venv/bin/activate  # macOS/Linux
   pip install -r requirements.txt
   ```

2. Add your Gemini API key to `.env`:
   ```env
   GEMINI_API_KEY=your_api_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```

3. Start the server:
   ```bash
   uvicorn main:app --reload
   ```

4. Open http://127.0.0.1:8000 in your browser.

## Deploy to Render (Free Tier)

1. Push this folder to a GitHub repository (`.gitignore` excludes `.env`, `study.db`, `__pycache__/`, and `venv/`).
2. Create a new **Web Service** on Render connected to your repository.
3. Configure the service:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
4. In Render **Environment** settings, add `GEMINI_API_KEY` (and optionally `GEMINI_MODEL=gemini-3.5-flash-lite`).
5. Deploy and open your live Render URL.

> **Note:** On Render's free tier, the filesystem is ephemeral, so `study.db` (SQLite) resets when the service restarts or spins down. A future improvement is moving history storage to a managed Postgres database (such as Render Postgres or Supabase).
