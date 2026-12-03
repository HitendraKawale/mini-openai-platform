FROM python:3.11-slim

WORKDIR /app

# CPU-only PyTorch. The default index ships CUDA wheels, which made this
# image ~9.9 GB for a service that never touches a GPU.
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

EXPOSE 8002

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8002"]
