FROM mcr.microsoft.com/devcontainers/python:3.11

# grab latest pre-compiled uv binary from the official image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# heavy stuff on separate layer
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system torch torchvision

# Copy your requirements file from the host into the container build context
COPY requirements.txt /tmp/pip-tmp/

# install requirements.txt, clean up
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system -r /tmp/pip-tmp/requirements.txt \
    && rm -rf /tmp/pip-tmp