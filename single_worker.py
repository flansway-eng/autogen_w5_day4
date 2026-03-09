import asyncio
import os
import json

from dotenv import load_dotenv

from worker import build_llm, role_pro, role_con, role_judge  # réutilisation stricte, zéro duplication


async def main() -> None:
    load_dotenv(override=True)

    question = "Do we adopt AutoGen for a new agentic AI project?"

    llm = build_llm()

    # Même logique métier que multi-workers, mais exécutée localement
    pro = await role_pro(llm, question)
    con = await role_con(llm, question)
    decision = await role_judge(llm, question, pro, con)

    output = {
        "type": "final_decision",
        "question": question,
        "decision": decision,
        "sources_pro": pro.get("sources", []),
        "sources_con": con.get("sources", []),
    }

    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
