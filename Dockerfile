FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY model model
COPY .streamlit/config.toml .streamlit/config.toml
COPY app.py engine.py ./
USER 1000
ENV HOME=/tmp
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.headless=true"]
