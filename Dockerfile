FROM python:3.12-alpine3.23@sha256:9a7b46da82fe49a9118e0aa7e35ac3b831aa53ad4f4ebf3e16654732bc958a62
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
# Require patched Alpine 3.23 packages without pinning out later fixes.
RUN apk upgrade --no-cache && apk add --no-cache \
    'busybox>=1.37.0-r34' 'busybox-binsh>=1.37.0-r34' 'ssl_client>=1.37.0-r34' \
    'krb5-libs>=1.22.4-r0' 'libcrypto3>=3.5.10-r0' 'libssl3>=3.5.10-r0' \
    'sqlite-libs>=3.54.1-r1'
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN addgroup -S supportops && adduser -S -G supportops -h /app supportops
COPY --chown=supportops:supportops app ./app
RUN mkdir -p /app/data && chown -R supportops:supportops /app
USER supportops
EXPOSE 8000
CMD ["uvicorn","app.main:app","--host","0.0.0.0","--port","8000"]
