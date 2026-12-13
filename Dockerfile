FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    AGENTKIT_HOST=0.0.0.0 \
    AGENTKIT_PORT=7860
WORKDIR /app
COPY pyproject.toml ./
COPY agentkit ./agentkit
COPY demos ./demos
RUN pip install --no-cache-dir ".[web,genomics]"
RUN python -c "import agentkit, demos.genomics.web; print('import ok')"
CMD ["sh", "-c", "exec python -m demos.genomics.web --host 0.0.0.0 --port ${PORT:-7860}"]
