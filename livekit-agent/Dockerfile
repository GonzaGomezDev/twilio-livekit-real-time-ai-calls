FROM python:3.12-slim

WORKDIR /app

# Instala deps del lado LiveKit.
COPY livekit-agent/requirements.txt livekit-agent/requirements.txt
RUN pip install --no-cache-dir -r livekit-agent/requirements.txt

# El cerebro compartido y el lado LiveKit.
COPY shared/ shared/
COPY livekit-agent/ livekit-agent/

# El worker se registra por agent name y espera trabajos de la dispatch rule SIP.
CMD ["python", "livekit-agent/agent.py", "start"]
