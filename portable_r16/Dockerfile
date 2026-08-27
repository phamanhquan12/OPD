FROM python:3.11-slim-bookworm

# Code is copied into the image at build time (off the GPU host).
# GPU hosts only pull this image; they must not docker build.
WORKDIR /opt/opd
COPY . /opt/opd

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir -U pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu124 \
    && pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir -e . \
    && chmod +x /opt/opd/run.sh /opt/opd/scripts/*.sh

ENV PYTHONUNBUFFERED=1
ENV OPD_EXECUTION_CONTEXT=inside
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
WORKDIR /opt/opd
ENTRYPOINT ["/opt/opd/run.sh"]
CMD ["doctor"]
