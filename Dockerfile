FROM python:3.12

ENV PYTHONDONTWRITEBYTECODE=1
ENV HF_HOME=/rag/app/.hf-cache

WORKDIR /rag
COPY requirements.txt /rag/
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r /rag/requirements.txt

WORKDIR /rag/app/src
CMD ["sleep", "infinity"]
