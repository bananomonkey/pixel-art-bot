FROM python:3.11-slim

WORKDIR /app

# DejaVu нужен для кириллицы на autotile_map.png (иначе подписи будут квадратами)
RUN apt-get update && apt-get install -y --no-install-recommends fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .
COPY bot ./bot

RUN useradd --system --no-create-home botuser
USER botuser

CMD ["python", "main.py"]
