FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install -r /app/requirements.txt


#COPY UTSwithFAQ.csv /app/

#COPY PDFs /app/PDFs

COPY . .

#CMD fastapi run --reload
#CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
#CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
#Consider app:app build and such as there is no main.py
