FROM python:3.12-slim

LABEL org.opencontainers.image.source="https://github.com/nipreps/gradunwarp" \
      org.opencontainers.image.description="gradunwarp BIDS app" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /src
COPY . /src
RUN pip install ".[bids]" && rm -rf /src /root/.cache

WORKDIR /work
ENTRYPOINT ["gradunwarp-bids"]
