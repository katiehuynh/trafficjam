# syntax=docker/dockerfile:1

# ---- build stage: compile/install dependencies into an isolated venv --------
FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY pyproject.toml ./
COPY src/ ./src/
RUN pip install .

# ---- runtime stage: no compilers, no pip cache, no root ---------------------
FROM python:3.12-slim AS runtime
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
# uid 1000 is also what Hugging Face Spaces runs containers as.
RUN useradd --create-home --uid 1000 --shell /usr/sbin/nologin gateway
COPY --from=builder /opt/venv /opt/venv
WORKDIR /home/gateway
USER gateway
EXPOSE 7860

# Liveness: /health answers from the event loop, so a wedged loop fails the check.
HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:7860/health', timeout=2).status == 200 else 1)"

# Exec form, so uvicorn is PID 1 and receives SIGTERM directly. On SIGTERM it
# stops accepting connections and waits up to 25s for in-flight requests and
# SSE streams to finish; the app then drains its own queue (see
# GatewayService.stop) before exiting. Keep this below the orchestrator's
# kill timeout (Docker: 10s by default, so compose sets stop_grace_period).
STOPSIGNAL SIGTERM
CMD ["uvicorn", "gateway.main:app", "--host", "0.0.0.0", "--port", "7860", "--timeout-graceful-shutdown", "25"]
