"""Makes the texts on which the engine is compared with llama.cpp: token ids, in the chat template of the model, each with a turn of the model to judge.

  python make_prompts.py PROMPTS.json                                                  three texts, from the source files of this repository
  python make_prompts.py PROMPTS.json --tokens 60000,250000                            other lengths
  python make_prompts.py PROMPTS.json --tokens 8000 --files A B C --answer ANSWER      your own files: the question, and the answer to judge

By default the user gives the source files of a program and asks for one that is missing, and the model "answers" with that file. The answer names many things that are only defined in
the files, the most useful of them being the very first one: in a long text it is far away. The files are the same for everybody who has the same version of this repository,
so the token ids are too: compare the SHA-256 printed for each text.

Lengths are exact: the question is cut where needed. The model's turn takes the last --judged tokens, at most three quarters of the text. An answer file can hold the reasoning of the
model too, between [THINK] and [/THINK] at its beginning; a real answer of the model is the best thing to judge.

PROMPTS.json is a list of {"id", "ids", "judged"}; the engine (golden, replay) reads it. Neither the card nor the model file is used, only the tokenizer
folder that setup.sh wrote. Run it with your Strata Python environment (.venv): the tokenizer is the one of the server, and it needs the package "regex".
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TOKENIZER = Path(__file__).resolve().parents[1] / "data" / "tokenizer"
ANSWER = "terminal/strata_control/nemochonk_fit.py"                  # the missing file
FIRST = "terminal/strata_control/nemochonk_family.py"                # the file it leans on most
FOLDERS = ("terminal/serve", "terminal/strata_control")             # the others, by name, without the tests
QUESTION = "Here are source files of a program. {name} is missing. Read the files, then write it.\n"
REASONING = "The other files show which names exist and how they are used. I follow them."
START = '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]'          # what the chat template puts before the first question


def text_of(path):
    return Path(path).read_text(encoding="utf-8")                    # line ends become \n, however the repository was cloned


def tokenizer(folder):
    if not (Path(folder) / "vocab.json").is_file():
        raise SystemExit(f"no tokenizer in {folder}: run mistral-5-nano/setup.sh first, or give its folder with --tokenizer")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "terminal" / "tools"))
    try:
        import nemochonk_tokenizer
        return nemochonk_tokenizer.load_dir(folder)
    except ImportError as e:
        raise SystemExit(f"{e}. Run this program with your Strata Python virtual environment (.venv/bin/python).") from None


def model_turn(tok, answer):
    reasoning = REASONING
    if answer.startswith("[THINK]") and "[/THINK]" in answer:
        reasoning, answer = answer[len("[THINK]"):].split("[/THINK]", 1)
    return tok.encode("[THINK]", parse_special=True) + tok.encode(reasoning) + tok.encode("[/THINK]", parse_special=True) + tok.encode(answer) + tok.encode("</s>", parse_special=True)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out", help="PROMPTS.json, the file to write")
    a.add_argument("--tokens", default="2000,6000,20000", metavar="N,N", help="length of each text (default 2000,6000,20000)")
    a.add_argument("--judged", type=int, default=4000, metavar="N", help="length of the model's turn (default 4000)")
    a.add_argument("--files", nargs="+", default=[], metavar="FILE", help="text files for the question (default: source files of this repository)")
    a.add_argument("--answer", default="", metavar="FILE", help="text file for the model's turn")
    a.add_argument("--question", default=None, metavar="TEXT", help="first line of the question")
    a.add_argument("--tokenizer", default=str(TOKENIZER), metavar="DIR", help="folder that setup.ps1 wrote (default: ../data/tokenizer)")
    o = a.parse_args()
    sizes = sorted({int(x) for x in o.tokens.split(",") if x.strip()})
    if bool(o.files) != bool(o.answer):
        a.error("--files and --answer go together")
    if not sizes or sizes[0] < 100 or o.judged < 1:
        a.error("a text needs at least 100 tokens, and one to judge")
    tok = tokenizer(o.tokenizer)

    if o.files:
        sources, answer, question = [(Path(f).name, f) for f in o.files], text_of(o.answer), o.question or ""
    else:
        others = sorted(p.relative_to(ROOT).as_posix() for d in FOLDERS for p in (ROOT / d).glob("*.py") if not p.name.startswith("test_"))
        sources = [(n, ROOT / n) for n in dict.fromkeys([FIRST, *others]) if n != ANSWER]
        answer, question = f"```python\n{text_of(ROOT / ANSWER)}```", o.question or QUESTION.format(name=ANSWER)
    start = tok.encode(START, parse_special=True) + tok.encode(question)
    turn = tok.encode("[/INST]", parse_special=True) + model_turn(tok, answer)
    material = []
    for name, path in sources:
        material += tok.encode(text_of(path) if len(sources) == 1 else f"\n=== {name}\n{text_of(path)}")
        if len(material) >= sizes[-1]:
            break

    prompts = []
    for n in sizes:
        judged = min(o.judged, n * 3 // 4, len(turn) - 1)
        room = n - len(start) - 1 - judged                           # 1: the end mark of the question
        if room < 0 or room > len(material):
            raise SystemExit(f"{n} tokens cannot be made: these files allow {len(start) + 1 + judged} to {len(start) + len(material) + 1 + judged}")
        ids = start + material[:room] + turn[:judged + 1]
        prompts.append(dict(id=f"text-{n}", ids=ids, judged=judged + 1))          # + 1: the end mark of the question is where the first token of the answer is predicted
        digest = hashlib.sha256(np.array(ids, "<i4").tobytes()).hexdigest()[:16]
        print(f"text-{n}: {len(ids):,} tokens, the last {judged:,} are the model's turn, SHA-256 of the ids {digest}")
    out = Path(o.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("[\n" + ",\n".join(json.dumps(p) for p in prompts) + "\n]\n", encoding="utf-8", newline="\n")
    print(out)


if __name__ == "__main__":
    main()
