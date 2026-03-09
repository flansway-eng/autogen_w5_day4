import asyncio
import json

async def send(writer, obj):
    writer.write((json.dumps(obj) + "\n").encode("utf-8"))
    await writer.drain()

async def main():
    reader, writer = await asyncio.open_connection("127.0.0.1", 8765)

    # déclenche la décision chez le juge
    await send(writer, {
        "kind": "send",
        "to": {"type": "judge", "key": "001"},
        "from": {"type": "client", "key": "000"},
        "message": {"type": "start_decision", "question": "Do we adopt AutoGen for a new agentic AI project?"},
    })

    writer.close()
    await writer.wait_closed()

if __name__ == "__main__":
    asyncio.run(main())
