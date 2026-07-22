# voice-agent-comparison

Banco de pruebas para comparar **dos infraestructuras de agente de voz con IA**
—**LiveKit Agents** vs **Twilio ConversationRelay**— de forma *apples-to-apples*
sobre el ÚNICO caso de uso común entre ambas: **atender una llamada telefónica
ENTRANTE por PSTN y responder con IA en tiempo real**.

## Regla de oro: el cerebro es UNO solo

La lógica del agente (system prompt + llamada al LLM en streaming + instrumentación)
vive en `shared/` y la importan los dos lados. La **única variable** entre los dos
proyectos es la infraestructura de orquestación e ingreso de la llamada. No se
duplica ni diverge la lógica del cerebro.

- `shared/agent_brain.py` — system prompt único + `stream_reply(messages)` (SDK de
  Anthropic, **siempre en streaming**, para medir *time-to-first-token*). Expone el
  usage (tokens_in/out) para el costo.
- `shared/latency.py` — logger de etapas server-side → JSONL por turno.
- `shared/config.py` — carga de env; **sin defaults con secrets**.

### Decisión de diseño: thinking deshabilitado

La métrica de portada es *time-to-first-token / time-to-first-audio*. En Sonnet 5,
omitir `thinking` corre **adaptive thinking por defecto**, que inserta una pausa de
razonamiento antes del primer token y arruinaría la medición. Por eso el cerebro
corre con `thinking={"type":"disabled"}`. Además **no** se pasa `temperature`
(Sonnet 5 la rechaza con 400); el estilo se guía por prompting.

El modelo por defecto (fallback si no seteás `LLM_MODEL`) es `claude-sonnet-5`;
la demo actual corre sobre `claude-haiku-4-5-20251001` (más rápido, ver
`.env`) — parametrizable por `LLM_MODEL` en ambos casos.

### Proveedor del LLM: Anthropic o Groq (`LLM_PROVIDER`)

`stream_reply()` es un **dispatcher**: según `LLM_PROVIDER` (`.env`, default
`anthropic`) corre el mismo loop de streaming + tool-use contra la Messages
API de Anthropic (`_stream_anthropic`) o contra la Chat Completions API de
Groq (`_stream_groq`, compatible con el formato OpenAI). Los dos caminos
comparten `system_prompt()` y `shared/tools.py` (`tomar_mensaje`) sin
duplicar lógica — solo cambia el shape de mensajes/tools que exige cada API.
Contrato hacia los callers (Twilio/LiveKit) idéntico en los dos casos: no
hace falta tocar `agent.py`, `agent_deepgram.py` ni `twilio-relay/main.py`
para cambiar de proveedor.

- `LLM_PROVIDER=anthropic` (default): usa `LLM_MODEL`/`ANTHROPIC_API_KEY`,
  con `thinking={"type":"disabled"}` (ver arriba).
- `LLM_PROVIDER=groq`: usa `GROQ_MODEL` (default `llama-3.3-70b-versatile` —
  no es modelo de razonamiento, así que no necesita un equivalente a
  `thinking` deshabilitado) y `GROQ_API_KEY`. Groq no tiene prompt caching ni
  desglose de cache en el usage — los campos correspondientes siempre llegan
  en 0 a `on_usage()`/los logs (`cache_creation_tokens`/`cache_read_tokens`).

Es una env var **por proceso**, no global: como Twilio y LiveKit corren en
procesos separados, se puede tener uno en cada proveedor a la vez seteándola
distinto al lanzar cada uno, sin duplicar `.env` ni tocar código:

```powershell
$env:LLM_PROVIDER='groq'; python livekit-agent/agent.py dev   # LiveKit sobre Groq
# (otra terminal, sin setear LLM_PROVIDER) python twilio-relay/main.py       # Twilio sigue en Claude
```

### Herramientas del cerebro (`shared/tools.py`, `shared/faq.json`)

El cerebro tiene tool-use real (loop entero adentro de `stream_reply()`, ver
`shared/agent_brain.py`): `tomar_mensaje` es la única tool de verdad (tiene
side effect: escribe `logs/messages.jsonl`). El resto de la info del negocio
(nombre, horario, FAQ) vive en `shared/faq.json` y se **embebe directo en el
system prompt** en cada turno (`system_prompt()`), no como tools -- evita el
segundo round-trip a Claude que implicaría una tool de solo-lectura. Editar
`shared/faq.json` para cambiar el negocio de la demo; no hace falta tocar
código ni reiniciar el proceso (se relee en cada turno).

---

## Estructura

```
shared/            cerebro único (importado por los dos lados): agent_brain.py
                    (system prompt + stream_reply), tools.py (tomar_mensaje +
                    FAQ/horario), faq.json (datos editables del negocio),
                    config.py, latency.py
livekit-agent/     dos workers de LiveKit Agents, intercambiables (mismo
                    LIVEKIT_AGENT_NAME -- correr uno u otro, nunca los dos):
                      - agent.py: AgentSession (Deepgram STT, Cartesia TTS,
                        Silero VAD) + cerebro compartido (Claude o Groq según
                        LLM_PROVIDER) vía stream_reply()
                      - agent_deepgram.py: Voice Agent API de Deepgram
                        (STT+LLM+TTS co-ubicados en un solo runtime; Claude
                        Haiku sigue siendo el modelo de "think"). Sin
                        AgentSession -- bridgea el audio del room a mano.
                        Más rápido en la práctica (ver "Cómo se mide").
twilio-relay/      FastAPI: webhook TwiML + WebSocket de ConversationRelay
infra/             setup_livekit_sip.py (inbound SIP trunk + dispatch rule, idempotente)
analysis/          stereo_from_tracks.py, acoustic.py (métrica de portada), aggregate.py
recordings/        WAVs estéreo por llamada (canal 0 usuario, canal 1 agente)
logs/              JSONL server-side y acústico
```

---

## Setup

```bash
cp .env.example .env         # completá los valores (ver TODOs en el archivo)
python -m venv .venv && source .venv/bin/activate
```

Instalá las dependencias del lado que vayas a correr (Python 3.12):

```bash
pip install -r twilio-relay/requirements.txt      # lado Twilio
pip install -r livekit-agent/requirements.txt     # lado LiveKit
pip install -r analysis/requirements.txt          # análisis acústico
```

O con Docker: `docker compose up twilio-relay`  /  `docker compose up livekit-agent`.

### Levantar el lado Twilio

```bash
python twilio-relay/main.py          # FastAPI en :8080 (POST /twiml, WS /ws)
ngrok http 8080                      # exponé el WS públicamente
# poné el host de ngrok (sin esquema) en PUBLIC_WS_HOST del .env, p.ej. abc123.ngrok.io
```

Configurá el número de Twilio para que su webhook de voz apunte a `https://<ngrok>/twiml`.

### Levantar el lado LiveKit

```bash
python infra/setup_livekit_sip.py    # provisiona inbound SIP trunk + dispatch rule (idempotente)
python livekit-agent/agent.py dev     # cascade Claude + AgentSession (Deepgram STT, Cartesia TTS)
# O, en vez de la línea anterior (mismo LIVEKIT_AGENT_NAME -- nunca correr los dos a la vez):
python livekit-agent/agent_deepgram.py dev   # Voice Agent API de Deepgram, Claude Haiku como "think"
```

Los dos workers necesitan `CF_ACCOUNT_ID` / `CF_ACCESS_KEY_ID` /
`CF_SECRET_ACCESS_KEY` / `CF_SECRET_S3_API_ENDPOINT` / `CF_BUCKET_NAME` en
`.env` (bucket de Cloudflare R2, S3-compatible) para el track egress -- ver
"Cómo se mide" más abajo para el paso a paso completo de bajar y analizar
esas grabaciones.

---

## Ingress: Twilio Elastic SIP Trunking → LiveKit Cloud SIP

Las dos infra reciben la llamada por PSTN sobre el **MISMO número de Twilio** y el
mismo carrier. ConversationRelay ya es telefonía nativa. Para LiveKit, la llamada
entra por un **Elastic SIP Trunk de Twilio** que la reenvía por SIP a **LiveKit
Cloud SIP**.

```
                          ┌───────────────────────────────────────────┐
PSTN ─► número Twilio ─►  │  (A) ConversationRelay  → wss://.../ws      │  ← lado Twilio
                          │                                             │
                          │  (B) Elastic SIP Trunk → LiveKit Cloud SIP  │  ← lado LiveKit
                          │          → dispatch rule → room → agent      │
                          └───────────────────────────────────────────┘
```

> **El hop SIP extra de LiveKit NO se oculta.** Es parte del costo real de usar
> LiveKit para teléfono y se documenta como hallazgo: LiveKit suma un hop SIP
> intencional que **se mide y no se compensa**.

### Lado Twilio (manual, no se automatiza)

1. Crear un **Elastic SIP Trunk**.
2. En **Origination**, apuntar la Origination URI al host SIP de LiveKit Cloud del
   proyecto, formato `sip:<project>.sip.livekit.cloud`.
   **TODO: pegar el host SIP real de tu proyecto LiveKit Cloud.**
3. Asociar el **número de teléfono al trunk** (NO a una TwiML App). El mismo número
   que usa el lado ConversationRelay se **reutiliza** acá.
4. Completar credenciales / allowed IPs según lo que pida LiveKit
   (`SIP_ALLOWED_ADDRESSES` con las IPs de origination de Twilio, o usuario/clave).

> **Reapuntar, nunca las dos a la vez.** Para correr una infra u otra se **reapunta
> el número**: o bien su webhook de voz va a `/twiml` (ConversationRelay), o bien el
> número queda asociado al Elastic SIP Trunk (LiveKit). Nunca ambos con tráfico
> simultáneo — si no, la comparación deja de ser apples-to-apples.

### Lado LiveKit (automatizado, idempotente)

`infra/setup_livekit_sip.py` crea:

- un **inbound SIP trunk** (auth por `allowed_addresses` o usuario/clave, por env);
- una **dispatch rule** que rutea cada llamada a un **room nuevo** y despacha al
  agent worker por **agent name** (`LIVEKIT_AGENT_NAME`, compartido por
  `agent.py` y `agent_deepgram.py` -- lo que esté corriendo en ese momento).

Chequea si ya existen (por nombre) y crea solo lo que falte; volver a correrlo es seguro.

---

## Cómo se mide

### Métrica de portada: el gap acústico

El número principal se mide **desde el oído**, idéntico para las dos infra: el
silencio entre *"el usuario dejó de hablar"* y *"el agente empezó a hablar"*. Ese gap
es lo que la persona realmente siente y **no depende de la caja negra de Twilio**.

**Denominador común: un WAV ESTÉREO por llamada** — canal 0 = usuario (llamante),
canal 1 = agente. Cada infra lo produce a su manera:

- **Twilio ConversationRelay**: grabación dual-channel habilitada con
  `<Start><Recording channels="dual" /></Start>` antes del `<Connect>` en el TwiML
  (el atributo `record` NO existe en `<Connect>`; ponerlo ahí dispara un warning 12200
  de validación y la grabación nunca se genera). Bajá el `.wav` desde la consola de
  Twilio (Voice → Recordings) o vía la API de Recordings. En una grabación dual de una
  llamada entrante, **canal 0 = inbound (el llamante = usuario)** y **canal 1 =
  outbound (el agente)** — ya coincide con nuestro denominador común. Guardalo como
  `recordings/twilio-<call_id>.wav`.
- **LiveKit** (`agent.py` y `agent_deepgram.py` graban igual, mismo código de
  track egress): sube por separado el track del participante SIP (usuario) y
  el track publicado por el agente a un bucket de **Cloudflare R2**
  (S3-compatible), como `<CF_BUCKET_NAME>/<room_name>/user.ogg` y
  `<room_name>/agent.ogg`. `room_name` es el `call_id` (tiene el formato
  `call_<numero>_<random>`, lo ves en el log del worker cuando arranca el
  job: `"room_name": "call_+549..._XXXXXXXX"`).

  **Paso a paso para bajar y analizar una llamada de LiveKit:**

  1. Bajá los dos tracks del bucket (con la AWS CLI apuntada al endpoint de
     R2 -- mismas credenciales que usa el worker en `.env`):

     ```bash
     CALL_ID="call_+5491234567_XXXXXXXX"   # el room_name real de la llamada

     AWS_ACCESS_KEY_ID=<CF_ACCESS_KEY_ID de tu .env> \
     AWS_SECRET_ACCESS_KEY=<CF_SECRET_ACCESS_KEY de tu .env> \
     aws s3 cp "s3://<CF_BUCKET_NAME>/$CALL_ID/user.ogg"  "recordings/${CALL_ID}_user.ogg"  --endpoint-url <CF_SECRET_S3_API_ENDPOINT de tu .env>
     AWS_ACCESS_KEY_ID=<CF_ACCESS_KEY_ID de tu .env> \
     AWS_SECRET_ACCESS_KEY=<CF_SECRET_ACCESS_KEY de tu .env> \
     aws s3 cp "s3://<CF_BUCKET_NAME>/$CALL_ID/agent.ogg" "recordings/${CALL_ID}_agent.ogg" --endpoint-url <CF_SECRET_S3_API_ENDPOINT de tu .env>
     ```

     Alternativa sin CLI: en el dashboard de Cloudflare (Storage & Databases
     → R2 → tu bucket), navegar a la carpeta `<CALL_ID>/` y descargar
     `user.ogg` / `agent.ogg` a mano. El bucket también junta ahí un par de
     `EG_<id>.json` por llamada -- son manifiestos de LiveKit sobre el job de
     egress (qué track subió a qué archivo), **no hacen falta para el
     análisis**, se pueden ignorar/no bajar.

  2. Combinalos a un WAV estéreo (soporta `.ogg`/`.wav` de entrada, formatos
     Opus incluidos -- `libsndfile` ≥1.2 los decodifica directo, no hace
     falta convertir nada a mano):

     ```bash
     python analysis/stereo_from_tracks.py \
         --user  "recordings/${CALL_ID}_user.ogg" \
         --agent "recordings/${CALL_ID}_agent.ogg" \
         --call-id "$CALL_ID"
     # -> recordings/livekit-<call_id>.wav
     ```

**Correr el análisis acústico** (VAD por canal, gap por turno):

```bash
python analysis/acoustic.py --wav recordings/twilio-<id>.wav  --infra twilio  --call-id <id>
python analysis/acoustic.py --wav recordings/livekit-<id>.wav --infra livekit --call-id <id>
```

(Mismo comando y mismo `--infra livekit` para grabaciones de `agent.py` o de
`agent_deepgram.py` -- el gap acústico no distingue de qué worker vino, es la
métrica comparable. Para distinguirlas en la tabla final, cruzalas con el
`call_id` contra qué worker corriste esa llamada.)

Escribe `logs/acoustic-<infra>-<call_id>.jsonl` con
`{infra, call_id, turn_id, user_speech_end, agent_speech_start, gap_ms}`. Los gaps
negativos o absurdos (solapamientos, barge-in; fuera de `[MIN_GAP_MS, MAX_GAP_MS]`) se
descartan y se loguean aparte en `*.discarded.jsonl` — **no** entran al número principal.
El número de turnos acá **no tiene por qué coincidir** con los turnos del log
server-side (ver abajo): el VAD puede partir una sola oración con una pausa
larga en dos segmentos, o el que llama puede volver a hablar mientras el
agente seguía respondiendo -- normal, no es un bug.

### Diagnóstico secundario: server-side

`shared/latency.py` loguea el tramo que **sí** controlamos, por turno, a
`logs/server-<infra>-<call_id>.jsonl`:

- **`livekit`** (`agent.py`, cascade Claude+AgentSession): `user_utterance_end`,
  `llm_first_token`, `llm_complete`, `tts_first_byte`, `time_to_first_audio`.
- **`twilio`**: `prompt_received`, `first_token_sent`, `last_token_sent`.
- **`livekit-deepgram`** (`agent_deepgram.py`, a
  `logs/server-livekit-deepgram-<call_id>.jsonl`): `user_speech_end`,
  `agent_speech_start`, `agent_audio_done`, y si el turno disparó
  `tomar_mensaje`, además `function_call_request` /
  `function_call_response_sent` (para aislar cuánto de un turno lento es el
  segundo round-trip a Claude que implica cualquier tool call).

> **Caveat, por diseño:** en Twilio el **STT y el TTS ocurren dentro de Twilio** y no
> son medibles desde acá. El server-side de Twilio solo cubre *transcript → texto de
> respuesta*. Para `agent_deepgram.py` el caveat es simétrico: STT+LLM+TTS corren
> co-ubicados dentro del runtime de Deepgram, así que tampoco son medibles por
> separado desde acá -- solo vemos los eventos que Deepgram decide exponer por
> WebSocket. Por eso la comparación end-to-end vive en el gap acústico, no acá.

### Tabla comparativa final

```bash
python analysis/aggregate.py                 # imprime la tabla
python analysis/aggregate.py --csv out.csv   # además vuelca a CSV
```

Lee todos los JSONL (server-side + acústicos) y saca por infra: **p50/p95 del gap
acústico** (portada, comparable), **p50/p95 del server-side transcript→primer token**
(diagnóstico), tokens promedio y **costo estimado por llamada** (precios por token de
`LLM_PRICE_*`). La salida marca explícitamente qué columna es acústica (comparable) y
cuál server-side (parcial en Twilio).

---

## Proveedores configurados

- **LLM (compartido)**: Anthropic Claude (`LLM_MODEL`, default `claude-sonnet-5`,
  demo actual en `claude-haiku-4-5-20251001`) o **Groq** (`GROQ_MODEL`, default
  `llama-3.3-70b-versatile`) según `LLM_PROVIDER` (default `anthropic`) — ver
  "Proveedor del LLM" más arriba. Streaming en los dos casos. `agent_deepgram.py`
  es la excepción: usa el `think` de la Voice Agent API de Deepgram, no pasa
  por `LLM_PROVIDER`.
- **LiveKit, `agent.py`** (cascade): STT **Deepgram**, TTS **Cartesia**, VAD **Silero**.
- **LiveKit, `agent_deepgram.py`** (co-ubicado): **Voice Agent API de
  Deepgram** entera (`listen`=Deepgram nova-2-general, `think`=Anthropic
  Claude Haiku, `speak`=Deepgram Aura-2 `aura-2-antonia-es` -- única voz de
  Aura-2 con acento argentino). Un solo WebSocket
  (`wss://agent.deepgram.com/v1/agent/converse`) hace de STT+LLM+TTS en vez
  de tres providers separados -- en la práctica, gap acústico más bajo y más
  consistente que el cascade (~1.3-1.6s promedio vs. ~2.0-2.4s), a costa de
  no tener plugin de LiveKit (el bridge de audio en `agent_deepgram.py` es
  manual, ver el docstring del archivo).
- **Twilio**: STT y TTS los maneja **Twilio dentro de ConversationRelay**. El
  proveedor/voz de TTS queda configurado por `TWILIO_TTS_PROVIDER` / `TWILIO_TTS_VOICE`
  (p.ej. ElevenLabs, Google o Amazon, según lo que habilites en tu cuenta de Twilio).
- **Grabación LiveKit**: track egress sube a **Cloudflare R2** (S3-compatible,
  `CF_*` en `.env`) -- ver "Cómo se mide" para el paso a paso de bajar y
  combinar esas grabaciones.

---

## Checklist de smoke-test real (cuando pegues las credenciales)

1. Completá `.env` (Anthropic, Deepgram, Cartesia, LiveKit, Twilio, y las
   `CF_*` de Cloudflare R2 para el track egress de LiveKit).
2. **Lado Twilio**: `python twilio-relay/main.py` + `ngrok http 8080`; seteá
   `PUBLIC_WS_HOST`; apuntá el webhook de voz del número a `/twiml`; llamá al número;
   verificá `logs/server-twilio-*.jsonl` y bajá la grabación dual.
3. **Lado LiveKit**: `python infra/setup_livekit_sip.py`; reapuntá el número al Elastic
   SIP Trunk; corré `python livekit-agent/agent.py dev` (cascade) o
   `python livekit-agent/agent_deepgram.py dev` (co-ubicado Deepgram, no los dos a la
   vez); llamá; verificá `logs/server-livekit-*.jsonl` (o `server-livekit-deepgram-*.jsonl`)
   y bajá los tracks de R2 (ver "Cómo se mide" para el paso a paso completo).
4. Armá los estéreo, corré `acoustic.py` para cada llamada y después `aggregate.py`.

---

## Restricciones del banco

Sin base de datos, sin auth, sin front. Son scripts de línea de comandos que leen
WAVs / env y escriben JSONL y una tabla. No se hardcodean credenciales. Los turnos se
detectan por **VAD acústico sobre el WAV estéreo**, no por el transcript de Twilio
(no existe del lado LiveKit y volvería a comparar cosas distintas).
