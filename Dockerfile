FROM python:3.12-slim

WORKDIR /srv
# CPU-only PyTorch: live questions don't need a GPU, and this image is several GB smaller.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app app
COPY indexing indexing
COPY web web

ENV HF_HOME=/srv/.cache/hf
# Behind Caddy every request comes from Caddy's address; --proxy-headers makes the app use the
# visitor's address from X-Forwarded-For instead, so per-user limits work. Caddy overwrites that
# header with the real address, and port 8000 is only reachable from the VM itself.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]
