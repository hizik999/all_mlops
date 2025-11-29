FROM python:3.11-slim

WORKDIR /app

RUN pip install scikit-learn

COPY ./train_model.py /app/train_model.py

ENV TEST_SIZE=0.3
ENV RANDOM_STATE=42
ENV N_ESTIMATORS=100
ENV OUTPUT_DIR=/app/models

VOLUME /app/models

CMD ["python", "-u", "train_model.py"]
