# Streamlit page, built from Lab1/. It only calls the API: set API_URL to its address.
#   docker build -f Dockerfile.app -t tags-app .
#   docker run -p 8501:8501 -e API_URL=http://host.docker.internal:8000 tags-app
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY streamlit_app.py ink.py question_library.json ./
COPY .streamlit .streamlit

# Render sets PORT; 8501 locally
CMD ["sh", "-c", "exec streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port ${PORT:-8501} --server.headless true --browser.gatherUsageStats false"]
