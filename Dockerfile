FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY evalforge ./evalforge
COPY examples ./examples
RUN pip install --no-cache-dir .
ENTRYPOINT ["evalforge"]
CMD ["--help"]
