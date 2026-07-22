"""Crea el inbound SIP trunk + dispatch rule en LiveKit Cloud (idempotente).

Contexto del ingress: la llamada entra por PSTN al número de Twilio; un Elastic
SIP Trunk de Twilio la reenvía por SIP a LiveKit Cloud SIP. De este lado creamos:

  1. Un inbound SIP trunk que acepta esa llamada. Auth por allowed_addresses
     (IPs de Twilio) o por usuario/clave, lo que esté seteado en el env.
  2. Una dispatch rule que rutea cada llamada entrante a un room NUEVO y despacha
     al agent worker (por agent name, el mismo worker de livekit-agent/agent.py)
     en ese room.

Idempotente: si el trunk o la rule ya existen (match por nombre), no los recrea
ni falla. Corré este script una vez para provisionar; volver a correrlo es seguro.

Uso:
    python infra/setup_livekit_sip.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from livekit import api  # noqa: E402

from shared.config import config, require  # noqa: E402

TRUNK_NAME = "twilio-inbound-trunk"
DISPATCH_RULE_NAME = "twilio-inbound-dispatch"


async def ensure_inbound_trunk(lkapi: api.LiveKitAPI) -> str:
    """Crea el inbound SIP trunk si no existe. Devuelve su ID."""
    existing = await lkapi.sip.list_sip_inbound_trunk(api.ListSIPInboundTrunkRequest())
    for trunk in existing.items:
        if trunk.name == TRUNK_NAME:
            print(f"[setup] inbound trunk ya existe: {trunk.sip_trunk_id}")
            return trunk.sip_trunk_id

    # Auth: allowed_addresses (IPs de Twilio) o usuario/clave, lo que esté seteado.
    allowed = os.environ.get("SIP_ALLOWED_ADDRESSES", "").strip()
    username = os.environ.get("SIP_INBOUND_USERNAME", "").strip()
    password = os.environ.get("SIP_INBOUND_PASSWORD", "").strip()

    trunk = api.SIPInboundTrunkInfo(name=TRUNK_NAME)
    if allowed:
        # Lista separada por comas de IPs/CIDRs de origination de Twilio.
        # TODO: pegá las IPs de Twilio (o el rango) en SIP_ALLOWED_ADDRESSES.
        trunk.allowed_addresses.extend([a.strip() for a in allowed.split(",") if a.strip()])
    elif username and password:
        trunk.auth_username = username
        trunk.auth_password = password
    else:
        raise RuntimeError(
            "Configurá la autenticación del inbound trunk: seteá SIP_ALLOWED_ADDRESSES "
            "(IPs de Twilio) o SIP_INBOUND_USERNAME + SIP_INBOUND_PASSWORD en el env."
        )

    created = await lkapi.sip.create_sip_inbound_trunk(
        api.CreateSIPInboundTrunkRequest(trunk=trunk)
    )
    print(f"[setup] inbound trunk creado: {created.sip_trunk_id}")
    return created.sip_trunk_id


async def ensure_dispatch_rule(lkapi: api.LiveKitAPI, trunk_id: str) -> str:
    """Crea la dispatch rule (room individual + despacho por agent name) si falta."""
    existing = await lkapi.sip.list_sip_dispatch_rule(api.ListSIPDispatchRuleRequest())
    for rule in existing.items:
        if rule.name == DISPATCH_RULE_NAME:
            print(f"[setup] dispatch rule ya existe: {rule.sip_dispatch_rule_id}")
            return rule.sip_dispatch_rule_id

    request = api.CreateSIPDispatchRuleRequest(
        name=DISPATCH_RULE_NAME,
        trunk_ids=[trunk_id],
        # Un room nuevo por llamada entrante.
        rule=api.SIPDispatchRule(
            dispatch_rule_individual=api.SIPDispatchRuleIndividual(room_prefix="call")
        ),
        # Despacha el worker por agent name (mismo de livekit-agent/agent.py).
        room_config=api.RoomConfiguration(
            agents=[api.RoomAgentDispatch(agent_name=config.livekit_agent_name)]
        ),
    )
    created = await lkapi.sip.create_sip_dispatch_rule(request)
    print(f"[setup] dispatch rule creada: {created.sip_dispatch_rule_id}")
    return created.sip_dispatch_rule_id


async def main() -> None:
    # Secretos de LiveKit (sin defaults). Si faltan, require() explica cuál.
    lkapi = api.LiveKitAPI(
        url=require("LIVEKIT_URL"),
        api_key=require("LIVEKIT_API_KEY"),
        api_secret=require("LIVEKIT_API_SECRET"),
    )
    try:
        trunk_id = await ensure_inbound_trunk(lkapi)
        await ensure_dispatch_rule(lkapi, trunk_id)
        print(
            "\n[setup] Listo. Apuntá la Origination URI del Elastic SIP Trunk de "
            "Twilio a  sip:<project>.sip.livekit.cloud  (ver README, sección Ingress)."
        )
    finally:
        await lkapi.aclose()


if __name__ == "__main__":
    asyncio.run(main())
