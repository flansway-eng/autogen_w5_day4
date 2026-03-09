import argparse
import asyncio
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote_plus
from urllib.request import urlopen, Request

from dotenv import load_dotenv

from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.models.openai._transformation.registry import get_transformer
import autogen_ext.models.openai._transformation.registry as registry_mod


# ---------- DeepSeek client (auto family, no guess) ----------
def discover_openai_families() -> list[str]:
    fams = set()
    for name in dir(registry_mod):
        try:
            val = getattr(registry_mod, name)
        except Exception:
            continue
        if isinstance(val, dict) and "openai" in val and isinstance(val["openai"], dict):
            for k in val["openai"].keys():
                fams.add(str(k))
    return sorted(fams)

def detect_supported_family(model_name: str) -> str:
    fams = discover_openai_families()
    if not fams:
        raise RuntimeError("No model families discovered in autogen-ext registry.")
    forced = (os.getenv("AUTOGEN_MODEL_FAMILY") or "").strip()
    if forced:
        get_transformer("openai", model_name, forced)
        return forced
    for fam in fams:
        try:
            get_transformer("openai", model_name, fam)
            return fam
        except Exception:
            continue
    raise RuntimeError(f"No compatible transformer. Families={fams}")

def build_llm() -> AssistantAgent:
    api_key = (os.getenv("DEEPSEEK_API_KEY") or "").strip()
    base_url = (os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com").strip()
    model = (os.getenv("DEEPSEEK_MODEL") or "deepseek-chat").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY missing")

    fam = detect_supported_family(model)
    client = OpenAIChatCompletionClient(
        model=model,
        api_key=api_key,
        base_url=base_url,
        model_info={
            "family": fam,
            "vision": False,
            "function_calling": True,
            "json_output": False,
            "structured_output": False,
        },
        include_name_in_message=False,
        add_name_prefixes=True,
    )

    return AssistantAgent(
        name="llm",
        model_client=client,
        system_message="Réponds en français. Sois concis, structuré, et factuel.",
    )


# ---------- Simple web search (DuckDuckGo lite) ----------
def ddg_lite_search(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """
    Recherche sans API key via DuckDuckGo lite.
    Retourne une liste: [{title, url}]
    Si réseau bloqué: retourne [] (pas de supposition).
    """
    try:
        url = "https://lite.duckduckgo.com/lite/?q=" + quote_plus(query)
        req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        html = urlopen(req, timeout=15).read().decode("utf-8", errors="ignore")
    except Exception:
        return []

    results: List[Dict[str, str]] = []
    # Pattern simple pour liens "result-link"
    for m in re.finditer(r'<a[^>]+class="result-link"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', html, flags=re.I | re.S):
        link = m.group(1).strip()
        title = re.sub("<.*?>", "", m.group(2)).strip()
        if link and title:
            results.append({"title": title, "url": link})
        if len(results) >= max_results:
            break
    return results


# ---------- Worker roles ----------
async def role_pro(agent: AssistantAgent, question: str) -> Dict[str, Any]:
    sources = ddg_lite_search("AutoGen Core distributed runtime host worker gRPC", max_results=5)
    prompt = (
        "Tu es l'agent PRO.\n"
        f"Question: {question}\n"
        "Liste 5 avantages concrets d'AutoGen (contexte: agents + runtime), en puces.\n"
        "Si des sources sont fournies, cite-les sous forme de liste d'URLs à la fin.\n"
        f"Sources: {sources}\n"
    )
    r = await agent.run(task=prompt)
    text = extract_last_text(r)
    return {"stance": "pro", "answer": text, "sources": sources}

async def role_con(agent: AssistantAgent, question: str) -> Dict[str, Any]:
    sources = ddg_lite_search("AutoGen Core distributed runtime experimental API may change", max_results=5)
    prompt = (
        "Tu es l'agent CON.\n"
        f"Question: {question}\n"
        "Liste 5 limites/risques concrets (API instable, coût, complexité, observabilité, etc.), en puces.\n"
        "Si des sources sont fournies, cite-les sous forme de liste d'URLs à la fin.\n"
        f"Sources: {sources}\n"
    )
    r = await agent.run(task=prompt)
    text = extract_last_text(r)
    return {"stance": "con", "answer": text, "sources": sources}

async def role_judge(agent: AssistantAgent, question: str, pro: Dict[str, Any], con: Dict[str, Any]) -> str:
    prompt = (
        "Tu es le JUGE.\n"
        f"Question: {question}\n\n"
        "Tu dois produire:\n"
        "1) Décision: ADOPTER / PILOTER / NE PAS ADOPTER\n"
        "2) Justification (5 lignes max)\n"
        "3) 3 critères de succès si PILOTER/ADOPTER\n\n"
        f"PRO:\n{pro['answer']}\n\n"
        f"CON:\n{con['answer']}\n\n"
        "Ne pas inventer de sources: si aucune source, dis 'Sources: aucune (réseau/outil indisponible)'."
    )
    r = await agent.run(task=prompt)
    return extract_last_text(r)

def extract_last_text(result) -> str:
    last = ""
    for m in reversed(getattr(result, "messages", [])):
        if getattr(m, "type", "") == "TextMessage" and getattr(m, "source", "") != "user":
            c = getattr(m, "content", "")
            if isinstance(c, str) and c.strip():
                last = c.strip()
                break
    return last or "(no final text)"


# ---------- TCP client ----------
async def send(writer: asyncio.StreamWriter, obj: dict) -> None:
    writer.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
    await writer.drain()

async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", required=True, choices=["pro", "con", "judge", "printer"])
    parser.add_argument("--key", default="001")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    load_dotenv(override=True)

    reader, writer = await asyncio.open_connection(args.host, args.port)

    # register
    await send(writer, {"kind": "register", "agent_type": args.role, "key": args.key})
    line = await reader.readline()  # registered ack
    if line:
        print(f"[{args.role}] {line.decode().strip()}", flush=True)

    llm_agent = None
    if args.role in {"pro", "con", "judge"}:
        llm_agent = build_llm()

    # judge state
    question = "Do we adopt AutoGen for a new agentic AI project?"
    pro_resp: Optional[Dict[str, Any]] = None
    con_resp: Optional[Dict[str, Any]] = None

    while True:
        line = await reader.readline()
        if not line:
            break
        msg = json.loads(line.decode("utf-8").strip())
        if msg.get("kind") != "deliver":
            continue

        payload = msg.get("message", {})
        mtype = payload.get("type")

        # printer: print everything delivered
        if args.role == "printer":
            print("\n[printer] DELIVERED:", json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
            continue

        # pro/con: handle research request
        if args.role in {"pro", "con"} and mtype == "research_request":
            q = payload.get("question", question)
            if args.role == "pro":
                data = await role_pro(llm_agent, q)
            else:
                data = await role_con(llm_agent, q)

            await send(writer, {
                "kind": "send",
                "to": {"type": "judge", "key": "001"},
                "from": {"type": args.role, "key": args.key},
                "message": {"type": "evidence", "stance": data["stance"], "answer": data["answer"], "sources": data["sources"]},
            })

        # judge: start decision -> ask pro/con
        if args.role == "judge" and mtype == "start_decision":
            q = payload.get("question", question)
            question = q
            # ask pro
            await send(writer, {
                "kind": "send",
                "to": {"type": "pro", "key": "001"},
                "from": {"type": "judge", "key": "001"},
                "message": {"type": "research_request", "question": question},
            })
            # ask con
            await send(writer, {
                "kind": "send",
                "to": {"type": "con", "key": "001"},
                "from": {"type": "judge", "key": "001"},
                "message": {"type": "research_request", "question": question},
            })

        # judge: collect evidence
        if args.role == "judge" and mtype == "evidence":
            stance = payload.get("stance")
            if stance == "pro":
                pro_resp = payload
            elif stance == "con":
                con_resp = payload

            if pro_resp and con_resp:
                decision = await role_judge(llm_agent, question, pro_resp, con_resp)

                # send to printer
                await send(writer, {
                    "kind": "send",
                    "to": {"type": "printer", "key": "001"},
                    "from": {"type": "judge", "key": "001"},
                    "message": {"type": "final_decision", "question": question, "decision": decision},
                })

                # stop after one decision (fin TD)
                break

    writer.close()
    await writer.wait_closed()

if __name__ == "__main__":
    asyncio.run(main())
