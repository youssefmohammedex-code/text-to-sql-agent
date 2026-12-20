# The web app and the command line. Ollama and the model stay outside the image, on the host.
#   docker build -t sql-agent .
#   docker run --rm -p 127.0.0.1:8501:8501 sql-agent
#   docker run --rm -it sql-agent python -m sqlagent
FROM python:3.12-slim

# With Docker Desktop, host.docker.internal is the computer running Docker. On Linux, see the README.
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    OLLAMA_HOST=http://host.docker.internal:11434

WORKDIR /app
COPY requirements.txt .
# pytest is only for development
RUN grep -v '^pytest' requirements.txt > run.txt && pip install -r run.txt && rm run.txt

COPY .streamlit/ .streamlit/
COPY sqlagent/ sqlagent/
COPY app.py .
# The sample database: same seed, same data on every build
RUN python -m sqlagent.sample_db

RUN useradd --create-home --uid 1000 app
USER app
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
