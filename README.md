# Collision Guard Backend

FastAPI API, bundled scikit-learn model, orbital/live-feed endpoints and tests. Deploy this directory as the Render service root.

- Build: `pip install --no-cache-dir -r requirements.txt`
- Start: `uvicorn app:app --host 0.0.0.0 --port $PORT`
- Health: `/api/health`
- Self-test: `/api/selftest`

Set `FRONTEND_ORIGINS` in Render to the exact Vercel origin(s). See `../DEPLOYMENT.md`.
