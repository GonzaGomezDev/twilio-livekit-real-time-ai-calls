FROM python:3.12-slim

WORKDIR /app

# Instala deps del lado Twilio.
COPY twilio-relay/requirements.txt twilio-relay/requirements.txt
RUN pip install --no-cache-dir -r twilio-relay/requirements.txt

# El cerebro compartido y el lado Twilio.
COPY shared/ shared/
COPY twilio-relay/ twilio-relay/

EXPOSE 8080
# El directorio tiene guión (no es módulo importable), así que corremos el script
# directo; su bloque __main__ levanta uvicorn en 0.0.0.0:8080.
CMD ["python", "twilio-relay/main.py"]
