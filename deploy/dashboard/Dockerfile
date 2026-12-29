# Dashboard image for Google Cloud Run. Same base and lockfile as the pipeline image, plus the
# "dashboard" dependency group. On Cloud Run the service runs as the read-only service account
# soil-dashboard, so it needs no key: only STORAGE_URI (and optionally DASHBOARD_ADMIN_PASSWORD).
# For a local test, pass a key as text in GCP_SA_KEY (see deploy/deploy_dashboard.sh).
FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.5.9 /uv /usr/local/bin/uv

# Run as an unprivileged user.
RUN useradd -m -u 1000 user
WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --group dashboard --no-install-project

COPY config ./config
COPY src ./src
COPY .streamlit ./.streamlit
RUN uv sync --frozen --no-dev --group dashboard && chown -R user /app

USER user
ENV PATH="/app/.venv/bin:$PATH" HOME=/home/user
EXPOSE 7860

# Local test only: a key given as text is written to a private file for the Google client libraries.
CMD ["sh", "-c", "umask 077 && if [ -n \"$GCP_SA_KEY\" ]; then printf '%s' \"$GCP_SA_KEY\" > /tmp/gcp-key.json && export GOOGLE_APPLICATION_CREDENTIALS=/tmp/gcp-key.json; fi && exec streamlit run src/dashboard/app.py --server.port 7860 --server.address 0.0.0.0"]
