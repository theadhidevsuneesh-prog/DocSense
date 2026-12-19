import argparse
import json
import os
import sys

from .answer import answer
from .evaluate import evaluate
from .index import Index
from .server import make_server


def main():
    parser = argparse.ArgumentParser(prog="docsense", description="Cited answers from your own documents.")
    parser.add_argument("command", choices=["ask", "eval", "serve"])
    parser.add_argument("folder", help="folder of .md and .txt files")
    parser.add_argument("argument", nargs="?", help="the question (ask) or the cases file (eval)")
    parser.add_argument("--model", help="optional Ollama model to phrase answers")
    args = parser.parse_args()
    if args.command != "serve" and not args.argument:
        parser.error(f"{args.command} needs one more argument")
    index = Index.from_folder(args.folder)
    if args.command == "ask":
        result = answer(index, args.argument, args.model)
        print(result["answer"])
    elif args.command == "eval":
        with open(args.argument, encoding="utf-8") as file:
            report = evaluate(index, json.load(file), model=args.model)
        for name, value in report.items():
            if name != "failures":
                print(f"{name:18}{value:.2f}" if isinstance(value, float) else f"{name:18}{value}")
        for question, got in report["failures"]:
            print(f"\nMISSED: {question}\n   got: {got}")
    else:
        port = int(os.environ.get("PORT", 3000))
        print(f"DocSense: http://localhost:{port}", file=sys.stderr)
        make_server(index, port, args.model).serve_forever()


if __name__ == "__main__":
    main()
