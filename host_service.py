import asyncio
import json
from typing import Dict, Tuple

AgentKey = Tuple[str, str]  # (agent_type, key)


class HostService:
    def __init__(self) -> None:
        self.agents: Dict[AgentKey, asyncio.StreamWriter] = {}
        self.by_writer: Dict[asyncio.StreamWriter, set[AgentKey]] = {}

    async def handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        peer = writer.get_extra_info("peername")
        self.by_writer[writer] = set()
        print(f"[HOST] connected: {peer}", flush=True)

        try:
            while True:
                line = await reader.readline()
                if not line:
                    break

                # 1) UTF-8 strict: si ce n'est pas du texte UTF-8, on coupe sans crasher
                try:
                    text = line.decode("utf-8").strip()
                except UnicodeDecodeError:
                    print(f"[HOST] non-utf8 payload from {peer} -> closing", flush=True)
                    break

                # 2) JSON
                try:
                    msg = json.loads(text)
                except Exception:
                    await self._send_safe(writer, {"kind": "error", "error": "invalid_json"})
                    continue

                kind = msg.get("kind")
                if kind == "register":
                    await self._register(writer, msg)
                elif kind == "send":
                    await self._route_send(writer, msg)
                else:
                    await self._send_safe(writer, {"kind": "error", "error": f"unknown_kind:{kind}"})
        finally:
            # cleanup registrations for this writer
            reg = self.by_writer.get(writer, set())
            for k in list(reg):
                self.agents.pop(k, None)
            self.by_writer.pop(writer, None)

            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
            print(f"[HOST] disconnected: {peer}", flush=True)

    async def _register(self, writer: asyncio.StreamWriter, msg: dict) -> None:
        agent_type = str(msg.get("agent_type", "")).strip()
        key = str(msg.get("key", "")).strip()
        if not agent_type or not key:
            await self._send_safe(writer, {"kind": "error", "error": "register_missing_fields"})
            return

        k = (agent_type, key)
        self.agents[k] = writer
        self.by_writer[writer].add(k)

        await self._send_safe(writer, {"kind": "registered", "agent_type": agent_type, "key": key})
        print(f"[HOST] registered: {k}", flush=True)

    async def _route_send(self, writer: asyncio.StreamWriter, msg: dict) -> None:
        to = msg.get("to") or {}
        to_type = str(to.get("type", "")).strip()
        to_key = str(to.get("key", "")).strip()
        if not to_type or not to_key:
            await self._send_safe(writer, {"kind": "error", "error": "send_missing_to"})
            return

        recipient = (to_type, to_key)
        dest = self.agents.get(recipient)
        if not dest:
            await self._send_safe(writer, {"kind": "error", "error": f"recipient_not_found:{recipient}"})
            return

        deliver = {
            "kind": "deliver",
            "from": msg.get("from", {"type": "client", "key": "000"}),
            "message": msg.get("message", {}),
        }
        await self._send_safe(dest, deliver)

    async def _send_safe(self, writer: asyncio.StreamWriter, obj: dict) -> None:
        try:
            data = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
            writer.write(data)
            await writer.drain()
        except (ConnectionResetError, BrokenPipeError):
            # client fermé -> on ignore
            pass


async def main() -> None:
    host = HostService()
    server = await asyncio.start_server(host.handle_client, "127.0.0.1", 8765)
    addrs = ", ".join(str(sock.getsockname()) for sock in server.sockets or [])
    print(f"[HOST] listening on {addrs}", flush=True)
    async with server:
        await server.serve_forever()

if __name__ == "__main__":
    asyncio.run(main())
