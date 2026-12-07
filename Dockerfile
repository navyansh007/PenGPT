FROM node:22-alpine AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PORT=7860
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir numpy pillow \
    && useradd -m -u 1000 app
WORKDIR /app
COPY --chown=app pengpt/ pengpt/
COPY --chown=app checkpoints/ checkpoints/
COPY --chown=app --from=web /web/dist web/dist
USER app
EXPOSE 7860
CMD ["python", "-m", "pengpt.server"]
