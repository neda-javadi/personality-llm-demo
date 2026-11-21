FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    HISTORY_ENABLED=0 \
    SURVEY_OPEN=0 \
    API_CACHE=0

RUN python -m pip install --no-cache-dir \
    joblib==1.6.0 numpy==1.24.3 scipy==1.15.3 scikit-learn==1.7.2

COPY personality_llm/ personality_llm/
COPY models/styles.joblib models/styles.joblib
COPY models/english_reference/bigfive.joblib models/english_reference/bigfive.joblib

USER 10001:10001
EXPOSE 8000
CMD ["sh", "-c", "if [ -z \"$SURVEY_PUBLIC_ORIGIN\" ] && [ -n \"$NF_HOSTS\" ]; then export SURVEY_PUBLIC_ORIGIN=\"https://${NF_HOSTS%%,*}\"; fi; exec python -m personality_llm.web.server --host 0.0.0.0 --port 8000"]
