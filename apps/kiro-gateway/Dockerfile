ARG CLOUDFLARED_VERSION=2026.7.3
ARG SING_BOX_VERSION=1.13.15
ARG KIRO_CLI_VERSION=2.16.0
ARG KIRO_CLI_SHA256=a7b9b3b2d159dfcf596c4400fcd9c9b13c457e9bae0c77ef3e48db931d261b60

FROM cloudflare/cloudflared:${CLOUDFLARED_VERSION} AS cloudflared
FROM ghcr.io/sagernet/sing-box:v${SING_BOX_VERSION} AS sing-box

FROM alpine:3.23 AS kiro-cli
ARG KIRO_CLI_VERSION
ARG KIRO_CLI_SHA256
RUN apk add --no-cache unzip \
    && wget -q \
        "https://desktop-release.q.us-east-1.amazonaws.com/${KIRO_CLI_VERSION}/kirocli-x86_64-linux.zip" \
        -O /tmp/kirocli.zip \
    && echo "${KIRO_CLI_SHA256}  /tmp/kirocli.zip" | sha256sum -c - \
    && unzip -q /tmp/kirocli.zip -d /opt \
    && chmod 0755 \
        /opt/kirocli/bin/kiro-cli \
        /opt/kirocli/bin/kiro-cli-chat \
        /opt/kirocli/bin/kiro-cli-term

FROM python:3.10-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Kiro CLI needs CA roots and a modern glibc.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user for security
RUN groupadd -r kiro && useradd -r -g kiro kiro

# Set working directory and give ownership to kiro user
WORKDIR /app
RUN chown kiro:kiro /app

# Install dependencies first (better layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY --chown=kiro:kiro . .

COPY --from=cloudflared /usr/local/bin/cloudflared /usr/local/bin/cloudflared
COPY --from=sing-box /usr/local/bin/sing-box /usr/local/bin/sing-box
COPY --from=kiro-cli /opt/kirocli/bin/kiro-cli /usr/local/bin/kiro-cli
COPY --from=kiro-cli /opt/kirocli/bin/kiro-cli-chat /usr/local/bin/kiro-cli-chat
COPY --from=kiro-cli /opt/kirocli/bin/kiro-cli-term /usr/local/bin/kiro-cli-term

# Remove runtime files that should not be in image
# (in case they were copied from build context or cache)
RUN rm -f credentials.json state.json

# Create directory for debug logs with proper permissions
RUN mkdir -p debug_logs /config && chown -R kiro:kiro debug_logs /config

# Switch to non-root user
USER kiro

# Expose port
EXPOSE 8080

# Health check
# Using httpx (our main HTTP library) instead of requests
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import httpx; httpx.get('http://localhost:8080/healthz', timeout=5)"

# Run the application
CMD ["python", "-m", "gateway_control.entrypoint"]
