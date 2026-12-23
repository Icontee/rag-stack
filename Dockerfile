# First, simple version. Step 4 turns this into a smaller multi-stage build.
FROM python:3.13-slim

# git downloads the Kubernetes docs
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv

# Dependencies come before the code, so a code change doesn't reinstall them
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Run as a normal user, and let that user write to the model cache
RUN useradd --create-home appuser \
    && mkdir /models \
    && chown appuser:appuser /models
USER appuser

# --chown makes the files readable by appuser, whatever their permissions on the host
COPY --chown=appuser:appuser app ./app
COPY --chown=appuser:appuser tests ./tests

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
