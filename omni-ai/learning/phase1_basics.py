"""Phase 1 practice: OOP + JSON + async. Run: python learning/phase1_basics.py"""
import asyncio
import json
import time


# ---- OOP ----
class Message:
    def __init__(self, role: str, content: str):
        self.role = role
        self.content = content

    def to_dict(self) -> dict:
        return {"role": self.role, "content": self.content}


class Conversation:
    def __init__(self):
        self.messages: list[Message] = []

    def add(self, role: str, content: str) -> None:
        self.messages.append(Message(role, content))

    def to_json(self) -> str:
        return json.dumps([m.to_dict() for m in self.messages], indent=2)


# ---- async ----
async def fake_llm_call(name: str, seconds: float) -> str:
    await asyncio.sleep(seconds)  # network wait simulate
    return f"{name} done in {seconds}s"


async def main():
    chat = Conversation()
    chat.add("user", "Hello")
    chat.add("assistant", "Hi! How can I help?")
    text = chat.to_json()
    print(text)
    print(json.loads(text)[0]["role"])  # JSON string -> Python

    start = time.perf_counter()
    results = await asyncio.gather(fake_llm_call("A", 1), fake_llm_call("B", 1))
    print(results, f"total {time.perf_counter() - start:.1f}s (sequential hota to 2s)")


asyncio.run(main())
