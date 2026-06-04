#!/usr/bin/env python3
"""Interactive REPL chat client for the shared vLLM server.

Talks to the OpenAI-compatible endpoint, keeps conversation history, and
streams responses token-by-token.

Usage:
    python scripts/chat.py --host gpu4 --port 8000
    python scripts/chat.py --base-url http://gpu4:8000/v1

In-chat commands:
    /reset   clear the conversation history
    /system  set a new system prompt (you'll be prompted for it)
    /paradox ask the model to generate a physical paradox
    /exit    quit  (Ctrl-D or Ctrl-C also work)
"""
import argparse
import sys

from openai import OpenAI


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive chat with the vLLM server.")
    ap.add_argument("--host", default="gpu4", help="server node hostname (default: gpu4)")
    ap.add_argument("--port", default="8000", help="server port (default: 8000)")
    ap.add_argument("--base-url", default=None, help="override full base url, e.g. http://gpu4:8000/v1")
    ap.add_argument("--model", default="qwen2.5-vl", help="served model name (default: qwen2.5-vl)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--system", default="You are a helpful, concise research assistant.")
    args = ap.parse_args()

    base_url = args.base_url or f"http://{args.host}:{args.port}/v1"
    client = OpenAI(base_url=base_url, api_key="EMPTY")

    print(f"Connected to {base_url}  (model: {args.model})")
    print("Type your message. Commands: /reset, /system, /paradox, /exit\n")

    messages = [{"role": "system", "content": args.system}]

    while True:
        try:
            user = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            break

        if not user:
            continue
        if user == "/exit":
            print("bye sude")
            break
        if user == "/reset":
            messages = [{"role": "system", "content": args.system}]
            print("[history cleared]\n")
            continue
        if user == "/system":
            new_sys = input("new system prompt> ").strip()
            if new_sys:
                args.system = new_sys
                messages = [{"role": "system", "content": args.system}]
                print("[system prompt updated, history cleared]\n")
            continue
        if user == "/paradox":
            user = (
                "Generate a fascinating physical paradox — something that seems to "
                "contradict intuition or the laws of physics, yet has a real scientific "
                "explanation. Describe the paradox vividly and then explain its resolution."
            )
        
        if user == "/sude":
            user = "make a joke:)"


        messages.append({"role": "user", "content": user})

        print("bot> ", end="", flush=True)
        reply = ""
        try:
            stream = client.chat.completions.create(
                model=args.model,
                messages=messages,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    reply += delta
                    print(delta, end="", flush=True)
            print("\n")
        except Exception as e:  # noqa: BLE001
            print(f"\n[error talking to server: {e}]\n", file=sys.stderr)
            messages.pop()  # drop the user turn that failed
            continue

        messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
