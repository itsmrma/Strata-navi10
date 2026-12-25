"""NemoChonk-Nano-95B-A7B's text spelling (serve/nemochonk_dialect.py), its parser (frontend.NemochonkOutputParser), the template switch (reasoning effort), and the tool-format detection.
No engine, no server: the end-to-end tests are test_nemochonk_serve_e2e.py.  The traps listed in the dialect's docstring are the community dialect's bugs (PR #10138 review)."""
from __future__ import annotations

import itertools
import json
import re
import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))
if str(TERMINAL / "tools") not in sys.path:
    sys.path.insert(0, str(TERMINAL / "tools"))

from serve import nemochonk_dialect as D, toolformat
from serve import frontend
from serve.frontend import ChatTemplate, NemochonkOutputParser, OutputParser, parser_for_template

TEMPLATE = TERMINAL / "tests" / "data" / "nemochonk" / "chat_template.jinja"
WEATHER = [{"type": "function", "function": {"name": "get_weather", "description": "weather",
                                              "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}}]
CALL = '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "days": 3}'


def whole(name, args_json):
    return D.call_text(name, args_json)


def chunks(text, size=None, final=True):
    d = D.NemochonkDialect()
    out = []
    if size is None:
        out += d.feed_channels(text, final=final)
    else:
        for i in range(0, len(text), size):
            out += d.feed_channels(text[i:i + size])
        out += d.feed_channels("", final=final)
    return merge(out)


REAL_TAGS = re.compile(r"(\[/?THINK\]|\[TOOL_CALLS\]|\[ARGS\])")


def tokens(text, size=1000):
    """The reply as the server reads it: each tag in `text` is one of the model's own tokens, `[~THINK]` is the same one in ordinary letters; `size`: the characters of the other tokens."""
    for n, piece in enumerate(REAL_TAGS.split(text)):
        letters = piece.replace("[~", "[")
        for part in [piece] if n % 2 else [letters[i:i + size] for i in range(0, len(letters), size)]:
            yield part, bool(n % 2)


def merge(chs):
    out = []
    for k, t in chs:
        if out and out[-1][0] == k and not (k == "content" and t.startswith("<tool_call>")) and not (k == "content" and out[-1][1].endswith("</tool_call>")):
            out[-1] = (k, out[-1][1] + t)
        else:
            out.append((k, t))
    return out


class DialectTest(unittest.TestCase):
    def test_reasoning_and_answer(self):
        self.assertEqual(chunks("[THINK]plan it[/THINK]The answer."), [("reasoning", "plan it"), ("content", "The answer.")])

    def test_single_call_keeps_the_arguments_as_the_model_wrote_them(self):
        self.assertEqual(chunks(CALL), [("content", whole("get_weather", '{"city": "Paris", "days": 3}'))])

    def test_parallel_calls_and_text_around(self):
        text = 'Let me look. [TOOL_CALLS]a[ARGS]{"x": 1}[TOOL_CALLS]b[ARGS]{"y": {"z": [1, 2]}} done'
        got = chunks(text)
        self.assertEqual([t for k, t in got if t.startswith("<tool_call>")], [whole("a", '{"x": 1}'), whole("b", '{"y": {"z": [1, 2]}}')])
        self.assertEqual("".join(t for k, t in got if not t.startswith("<tool_call>")), "Let me look.  done")

    def test_every_split_of_the_text_gives_the_same_result(self):
        text = f'[THINK]I will [TOOL_CALLS] call it[/THINK]Hello <think>x</think>\n{CALL}[TOOL_CALLS]b[ARGS]{{"s": "a [ARGS] [/THINK] }}"}}tail'
        want = chunks(text)
        self.assertEqual(sum(1 for k, t in want if t.startswith("<tool_call>")), 2)
        for size in range(1, 14):
            self.assertEqual(chunks(text, size), want, size)
        for cut in range(len(text) + 1):
            d = D.NemochonkDialect()
            got = merge(d.feed_channels(text[:cut]) + d.feed_channels(text[cut:]) + d.feed_channels("", final=True))
            self.assertEqual(got, want, cut)

    def test_reasoning_then_a_call(self):
        self.assertEqual(chunks("[THINK]need weather[/THINK]" + CALL), [("reasoning", "need weather"), ("content", whole("get_weather", '{"city": "Paris", "days": 3}'))])

    def test_a_tool_calls_tag_inside_the_thinking_stays_reasoning_and_never_swallows_the_end(self):
        got = chunks('[THINK]I could write [TOOL_CALLS]f[ARGS]{"a": 1} but no[/THINK]Final.')
        self.assertEqual(got, [("reasoning", 'I could write [TOOL_CALLS]f[ARGS]{"a": 1} but no'), ("content", "Final.")])

    def test_a_whole_call_of_a_declared_tool_ends_the_thinking(self):
        # the model goes from its thinking to the call with no [/THINK]: llama.cpp ends the reasoning there and runs the call
        def got(text, size, stream=False):
            d = D.NemochonkDialect(declared=lambda name: name in ("f", "g"), stream_args=stream)
            out = []
            for i in range(0, len(text), size):
                out += d.feed_channels(text[i:i + size])
            return merge(out + d.feed_channels("", final=True))
        call = '[TOOL_CALLS]f[ARGS]{"a": "[/THINK]"}'
        for size in (1, 2, 3, 5, 8, 13, 1000):
            self.assertEqual(got("[THINK]plan " + call, size), [("reasoning", "plan "), ("content", whole("f", '{"a": "[/THINK]"}'))], size)
            self.assertEqual(got("[THINK]plan" + call + "[TOOL_CALLS]g[ARGS]{}[/THINK]x", size),
                             [("reasoning", "plan"), ("content", whole("f", '{"a": "[/THINK]"}')), ("content", whole("g", "{}")), ("content", "x")], size)
            # an unknown tool, a half call, a name alone: reasoning, as written, and the [/THINK] that follows still ends it
            for text in ('[TOOL_CALLS]h[ARGS]{"a": 1} no', "[TOOL_CALLS]f is the tag", "[TOOL_CALLS]f[ARGS]not json", '[TOOL_CALLS]f[ARGS]{"a": 1 2}', '[TOOL_CALLS]f[ARGS]{"a": "cut'):
                self.assertEqual(got("[THINK]a " + text + "[/THINK]b", size), [("reasoning", "a " + text), ("content", "b")], (size, text))
            self.assertEqual(got("[THINK]a [TOOL_CALLS]f[ARGS]{\"a\": \"cut", size), [("reasoning", 'a [TOOL_CALLS]f[ARGS]{"a": "cut')], size)
            self.assertEqual([k for k, t in got("[THINK]plan" + call, size, stream=True) if k != "call_args"], ["reasoning", "call_open", "call_done"], size)

    def test_literal_think_tags_and_the_nonexistent_calls_tag_are_text(self):
        text = "Use <think>x</think> and [CALLS]foo[ARGS]{} as text."
        self.assertEqual(chunks(text), [("content", text)])
        got = chunks('[TOOL_CALLS]w[ARGS]{"note": "<think>keep</think>"}')
        self.assertEqual(got, [("content", whole("w", '{"note": "<think>keep</think>"}'))])

    def test_a_tool_calls_tag_inside_a_string_argument_is_part_of_the_string(self):
        raw = '{"code": "print(\\"[TOOL_CALLS]x[ARGS]{}\\")", "b": "}"}'
        self.assertEqual(chunks("[TOOL_CALLS]run[ARGS]" + raw), [("content", whole("run", raw))])

    def test_empty_args_is_a_call_with_no_arguments_and_the_stream_goes_on(self):
        self.assertEqual(chunks("[TOOL_CALLS]ping[ARGS]"), [("content", whole("ping", "{}"))])
        self.assertEqual(chunks("[TOOL_CALLS]ping[ARGS]   [TOOL_CALLS]pong[ARGS]{}"), [("content", whole("ping", "{}")), ("content", whole("pong", "{}"))])
        self.assertEqual(chunks("[TOOL_CALLS]ping[ARGS][THINK]more[/THINK]x"), [("content", whole("ping", "{}")), ("reasoning", "more"), ("content", "x")])

    def test_non_json_after_args_is_text_and_does_not_swallow_the_rest(self):
        text = "[TOOL_CALLS]f[ARGS]not json at all. [THINK]still[/THINK]end"
        self.assertEqual(chunks(text), [("content", text)])
        self.assertEqual(chunks(text + CALL), [("content", text), ("content", whole("get_weather", '{"city": "Paris", "days": 3}'))])

    def test_a_call_with_no_args_tag_or_cut_arguments_is_not_run(self):
        self.assertEqual(chunks("[TOOL_CALLS]get_wea"), [("content", "[TOOL_CALLS]get_wea")])
        self.assertEqual(chunks('[TOOL_CALLS]f[ARGS]{"a": "par'), [("content", '[TOOL_CALLS]f[ARGS]{"a": "par')])
        got = chunks('[TOOL_CALLS]f[TOOL_CALLS]g[ARGS]{"k": 1}')
        self.assertEqual([t for k, t in got if t.startswith("<tool_call>")], [whole("g", '{"k": 1}')])

    def test_invalid_but_balanced_json_is_text(self):
        got = chunks("[TOOL_CALLS]f[ARGS]{'a': 1}")
        self.assertEqual(got, [("content", "[TOOL_CALLS]f[ARGS]{'a': 1}")])

    def each_way(self, reply, reason="stop"):
        """The calls that run and the text of `reply`, read whole and streamed, in pieces of several sizes.  The streamed pieces of a call must add up to its arguments."""
        for stream_args, size in [(s, n) for s in (False, True) for n in (1, 3, 7, len(reply))]:
            d, calls, text, aborted = D.NemochonkDialect(stream_args=stream_args), [], "", None
            events = [e for i in range(0, len(reply), size) for e in d.feed_channels(reply[i:i + size])]
            for kind, t in events + d.feed_channels("", final=True, reason=reason):
                if aborted is not None and not (kind == "content" and t.startswith(aborted)):
                    text += aborted
                if kind == "call_abort":
                    aborted = t
                    continue
                aborted = None
                if kind == "call_open":
                    sent = ""
                elif kind == "call_args":
                    sent += t
                elif kind == "call_done":
                    self.assertEqual(sent, t[1])
                    calls.append(whole(*t))
                elif t.startswith("<tool_call>"):
                    calls.append(t)
                elif kind != "reasoning":
                    text += t
            if aborted is not None:
                text += aborted
            yield calls, text

    def test_a_list_left_open_at_the_end_of_its_object_is_closed(self):
        # Mistral 5 Nano Preview, an agent's first turn: `"..."}]}` where `"..."]}]}` was meant (here in both phases).  The call never closed and took the calls after it with it.
        todo = '[TOOL_CALLS]todo[ARGS]{"op": "init", "list": [{"phase": "Fix ]}", "items": ["Read", "Edit [x"}, {"phase": "Test", "items": ["Run"}]}'
        fixed = whole("todo", '{"op": "init", "list": [{"phase": "Fix ]}", "items": ["Read", "Edit [x"]}, {"phase": "Test", "items": ["Run"]}]}')
        for after, more in (("", []), ("\n", []), ("[THINK]ok[/THINK]", []), ('[TOOL_CALLS]read[ARGS]{"path": "x"}', [whole("read", '{"path": "x"}')])):
            for calls, text in self.each_way(todo + after):
                self.assertEqual((calls, text.strip()), ([fixed, *more], ""), after)

    def test_a_broken_call_is_not_guessed_and_takes_nothing_with_it(self):
        for raw in ('{"list": ["a", "b"}, "op": "init"}',                    # a `}` for the `]`: must not run without "op"
                    '{"list": [[1, 2]}',                                     # [[1, 2]] or [[1], 2]
                    '{"list": ["a", {"b":',                                  # value missing / never closed
                    '{"list": ["a"}, "text": "[TOOL_CALLS]rm[ARGS]{}"]',     # a call in one of its strings is no call
                    '{"op": "init"]\nNow the 5" case. '):                    # the text after it is not part of it
            for got in self.each_way("[TOOL_CALLS]todo[ARGS]" + raw + '[TOOL_CALLS]read[ARGS]{"path": "x"} done [1]'):
                self.assertEqual(got, ([whole("read", '{"path": "x"}')], "[TOOL_CALLS]todo[ARGS]" + raw + " done [1]"))
        for reason in ("length", "cancel"):                                  # cut off here: `, "op": "init"}` may have been next
            for got in self.each_way('[TOOL_CALLS]todo[ARGS]{"list": ["a", "b"}', reason):
                self.assertEqual(got, ([], '[TOOL_CALLS]todo[ARGS]{"list": ["a", "b"}'), reason)

    def test_the_array_form_the_guide_documents_is_read_too(self):
        text = '[TOOL_CALLS][{"name": "a", "arguments": {"p": 1}}, {"name": "b", "arguments": "{\\"q\\": 2}"}]'
        self.assertEqual(chunks(text), [("content", whole("a", '{"p": 1}')), ("content", whole("b", '{"q": 2}'))])
        for size in (1, 3, 7):
            self.assertEqual(chunks(text, size), chunks(text), size)
        # the arguments in a string: an object is read like the others, an empty string is a call with no arguments, anything else is no call
        for written, want in (('"{\\"q\\": \\"\\\\ud83d\\",}"', '{"q": "\ufffd"}'), ('""', "{}")):
            self.assertEqual(chunks('[TOOL_CALLS][{"name": "a", "arguments": %s}]' % written), [("content", whole("a", want))], written)
        text = '[TOOL_CALLS][{"name": "a", "arguments": "[1]"}]'
        self.assertEqual(chunks(text), [("content", text)])

    def test_a_tag_opens_or_closes_the_thinking_once_and_is_text_anywhere_else(self):
        # an answer about these tags: a quoted [THINK] used to send the rest of the answer to the reasoning, and a quoted [/THINK] was dropped
        r, c = "reasoning", "content"
        for text, want in (("[THINK]r[/THINK]`[THINK]` opens, `[/THINK]` closes.", [(r, "r"), (c, "`[THINK]` opens, `[/THINK]` closes.")]),
                           ("[THINK]r[/THINK][THINK] opens it.", [(r, "r"), (c, "[THINK] opens it.")]),
                           ("[THINK]r[/THINK]\n\n[/THINK] closes it.", [(r, "r"), (c, "[/THINK] closes it.")]),
                           ("answer[/THINK] more [THINK]", [(c, "answer[/THINK] more [THINK]")]),
                           ("[/THINK]x", [(c, "[/THINK]x")]),
                           (" \n[THINK]r [THINK] r[/THINK] \n x\n", [(r, "r [THINK] r"), (c, "x\n")]),
                           ("[THINK]r[/THINK]```\nTHINK = \"[THINK]\"\n```\n", [(r, "r"), (c, "```\nTHINK = \"[THINK]\"\n```\n")]),
                           ("the tag is [TOOL_CALLS] and [ARGS].", [(c, "the tag is [TOOL_CALLS] and [ARGS].")]),
                           ("[THINK]a[/THINK][TOOL_CALLS]f[ARGS]{}[THINK]b[/THINK]x [THINK] y", [(r, "a"), (c, whole("f", "{}")), (r, "b"), (c, "x [THINK] y")])):
            for size in (None, 1, 2, 3, 7, 11):
                self.assertEqual(chunks(text, size), want, (text, size))

    def test_a_tag_in_ordinary_letters_is_never_a_tag(self):
        # the model writes its tags as control tokens: the same letters in ordinary tokens (`plain`) are a quotation, wherever they stand
        def got(*pieces, size=1000):
            """Every other piece is written in letters."""
            d, out = D.NemochonkDialect(declared=lambda name: name == "f", known=lambda name: name == "f", stream_args=True), []
            for n, piece in enumerate(pieces):
                for i in range(0, len(piece), size) if n % 2 else (0,):
                    out += d.feed_channels(piece[i:i + size] if n % 2 else piece, plain=bool(n % 2))
            return merge(out + d.feed_channels("", final=True)), d.broken
        call, r, c = '[TOOL_CALLS]f[ARGS]{"a": 1}', "reasoning", "content"
        for size in (1, 2, 5, 1000):
            self.assertEqual(got("", "[THINK] opens the thinking.", size=size), ([(c, "[THINK] opens the thinking.")], []), size)
            self.assertEqual(got("[THINK]", "a [/THINK] and " + call, "[/THINK]", " [/THINK][THINK] b " + call, size=size), ([(r, "a [/THINK] and " + call), (c, "[/THINK][THINK] b " + call)], []), size)
            self.assertEqual(got("", "`" + call + "` is a call", size=size), ([(c, "`" + call + "` is a call")], []), size)
            # inside a real call: its [ARGS] may be spelled out, its strings hold what they hold
            raw = '{"a": "[/THINK] [TOOL_CALLS]f[ARGS]{}"}'
            self.assertEqual(got("[TOOL_CALLS]", "f[ARGS]" + raw + " [TOOL_CALLS]", size=size), ([("call_open", "f"), ("call_args", raw), ("call_done", ("f", raw)), (c, " [TOOL_CALLS]")], []), size)
            self.assertEqual(got("[TOOL_CALLS]", "f", "[ARGS]", '{"a": 1[TOOL_CALLS]f[ARGS]{}', size=size)[0][-1], (c, '[TOOL_CALLS]f[ARGS]{"a": 1[TOOL_CALLS]f[ARGS]{}'), size)

    def test_a_late_think_end_after_a_call_in_the_thinking_is_dropped_once(self):
        call = '[TOOL_CALLS]f[ARGS]{"a": 1}'
        for size in (1, 3, 1000):
            d = D.NemochonkDialect(declared=lambda name: name == "f")
            text = f"[THINK]plan{call}\n[/THINK]Then [/THINK] stays."
            got = merge([x for i in range(0, len(text), size) for x in d.feed_channels(text[i:i + size])] + d.feed_channels("", final=True))
            self.assertEqual(got, [("reasoning", "plan"), ("content", whole("f", '{"a": 1}')), ("content", "Then [/THINK] stays.")], size)

    def test_nothing_after_args_is_a_call_with_no_arguments_only_when_nothing_follows(self):
        for gap in (" ", "\n", " " * 64):
            self.assertEqual(chunks(f"[TOOL_CALLS]ping[ARGS]{gap}"), [("content", whole("ping", "{}"))])
        text = "[TOOL_CALLS]ping[ARGS]" + " " * 200 + "x"               # it used to be run with {} once the blanks were too many to wait for the rest
        for size in (None, 1, 7):
            self.assertEqual(chunks(text, size), [("content", text)], size)

    def test_an_open_thinking_at_the_end_is_reasoning_text(self):
        self.assertEqual(chunks("[THINK]cut off [TOOL_CA"), [("reasoning", "cut off [TOOL_CA")])

    def test_force_text(self):
        self.assertEqual(D.force_text("<tool_call>\n<function=get_weather>\n"), "[TOOL_CALLS]get_weather[ARGS]")
        self.assertEqual(D.force_text("<tool_call>\n"), "[TOOL_CALLS]")
        self.assertIsNone(D.force_text(None))
        self.assertEqual(D.force_text("other"), "other")
        self.assertEqual(chunks(D.force_text("<tool_call>\n<function=f>\n") + '{"a": 1}'), [("content", whole("f", '{"a": 1}'))])

    def test_view_text(self):
        self.assertEqual(D.translate("[THINK]t[/THINK]a"), "<think>t</think>a")


class RealTagsTest(unittest.TestCase):
    """The replies of the server, which says of each token whether it is one of the model's own tags."""
    call, ran = '[TOOL_CALLS]f[ARGS]{"a": 1}', whole("f", '{"a": 1}')

    def read(self, text, reason="stop"):
        """-> (reasoning, answer, the calls run), the dialect: the same whatever the size of the tokens."""
        seen, d = [], None
        for size in (1, 2, 3, 7, 1000):
            d, out = D.NemochonkDialect(declared=lambda name: name in ("f", "g"), known=lambda name: name in ("f", "g"), stream_args=True), []
            for part, real in tokens(text, size):
                out += d.feed_channels(part, plain=not real)
            out += d.feed_channels("", final=True, reason=reason)
            said = ["".join(x for kind, x in out if kind == k and not isinstance(x, D.WholeCall)) for k in ("reasoning", "content")]
            seen.append((*said, [whole(*x) if kind == "call_done" else str(x) for kind, x in out if kind == "call_done" or isinstance(x, D.WholeCall)]))
            self.assertEqual(seen[-1], seen[0], (text, size))
            # a call is announced once it is whole: a client cannot take back a piece of one that is not run, and one that closes a cut JSON by itself would run it
            live = [kind for kind, _ in out if kind.startswith("call_")]
            self.assertEqual(live, ["call_open", "call_args", "call_done"] * (len(live) // 3), (text, size))
        return seen[0], d

    def test_a_stray_think_end_is_dropped(self):
        # the server closes the thinking, then the model closes it too, or opens it again: tags, and no text of the answer
        for text, want in (("answer[/THINK] more", ("", "answer more", [])), ("[/THINK]x", ("", "x", [])), ("[THINK]a[/THINK][/THINK]b", ("a", "b", [])), ("[THINK]a[/THINK]\n[/THINK]\n\n b", ("a", "b", [])),
                           ("[THINK]a[/THINK][THINK]b[/THINK]c", ("ab", "c", [])), ("[THINK]a[/THINK]b.\n[THINK]c[/THINK]d", ("ac", "b.\nd", [])), (f"[THINK]a[/THINK][/THINK]{self.call}", ("a", "", [self.ran]))):
            self.assertEqual(self.read(text)[0], want, text)
        # where only a word can stand, the real token is a quotation too
        for text in ("`[THINK]` opens, `[/THINK]` closes.", "```\n[THINK]a[/THINK]b\n```", 'It writes "[/THINK]" here', "The tag [THINK] opens it and [/THINK] closes it.", "- **[THINK]**: opens"):
            self.assertEqual(self.read("[THINK]r[/THINK]" + text)[0], ("r", text, []), text)

    def test_a_real_tag_in_a_string_never_closed_is_the_tag(self):
        # the string must not take it with all that follows: the next call would be lost, or the answer read as arguments
        open_, next_ = '[TOOL_CALLS]f[ARGS]{"path": "foo', "f: its next call begins inside its arguments"
        for text, want, broken in ((f"[THINK]plan {open_}[/THINK]{self.call}", (f"plan {open_}", "", [self.ran]), []),
                                   (f"[THINK]plan {open_}[/THINK]The answer.", (f"plan {open_}", "The answer.", []), []),
                                   (f"[THINK]plan {open_}[/THINK][THINK]more[/THINK]x", (f"plan {open_}more", "x", []), []),
                                   (f"{open_}{self.call}", ("", open_, [self.ran]), [next_]),
                                   (f"{open_}{self.call}{open_}{self.call} end", ("", open_ + open_ + " end", [self.ran] * 2), [next_] * 2)):
            got, d = self.read(text)
            self.assertEqual((got, d.broken), (want, broken), text)
        for inside in (self.call, "[/THINK] [THINK]", self.call.replace('"', '\\"')):                                         # ... and in one that is closed, a quotation
            args = '{"text": "a %s b", "n": 2}' % inside.replace('\\"', '"').replace('"', '\\"')
            self.assertEqual(self.read(f"[TOOL_CALLS]f[ARGS]{args}")[0], ("", "", [whole("f", args)]), args)

    def test_a_call_cut_anywhere_never_takes_the_next_one(self):
        # in a string, or where a value is due (there the tag begins like a list): the next call used to be lost with the one that was cut
        args = '{"a": ["x", {"b": -1.5e3}, [true]], "c": "y\\n z", "d": null}'
        for k in range(len(args) + 1):
            for start, room in (("", 1), ("[THINK]", 0)):
                first = f"[TOOL_CALLS]f[ARGS]{args[:k]}"
                (reasoning, answer, calls), d = self.read(start + first + self.call)
                self.assertEqual(calls[-1], self.ran, first)
                self.assertEqual((reasoning, answer, len(d.broken)), ("", "", 0) if len(calls) == 2 else (("", first, 1) if room else (first, "", 1)), first)
        for tag in ("[THINK]", "[/THINK]"):                           # (after a call that cannot be read, the thinking is opened, and a [/THINK] says nothing)
            self.assertEqual(self.read(f'[TOOL_CALLS]f[ARGS]{{"a": {tag}b')[0], ("b", '[TOOL_CALLS]f[ARGS]{"a": ', []) if tag == "[THINK]" else ("", '[TOOL_CALLS]f[ARGS]{"a": b', []), tag)

    def test_a_think_end_in_letters_never_ends_the_thinking(self):
        # not even in the draft of a call that cannot be read: the rest of the thinking used to go to the answer, and the tag was lost
        draft = 'plan [TOOL_CALLS]f[ARGS]{"text": "the tag [~/THINK] closes" oops} and so on'
        self.assertEqual(self.read(f"[THINK]{draft}[/THINK]Answer")[0], (draft.replace("~", ""), "Answer", []))

    def test_only_a_call_that_is_run_is_announced(self):
        # (`read` checks it) the beginning of a call that cannot be read used to be sent beside the good one: a client that closes a cut JSON by itself would run both
        for bad in ('[TOOL_CALLS]f[ARGS]{"path": "a.txt", "text": "see C:\\src\\app\\nThe folder"}', '[TOOL_CALLS]f[ARGS]{"path": "a" "b": 1}'):
            for text in (bad + self.call, self.call + bad):
                got, d = self.read(text)
                self.assertEqual((got, len(d.broken)), (("", bad, [self.ran]), 1), text)
        self.assertEqual(self.read(self.call + '[TOOL_CALLS]f[ARGS]{"path": "a', "length")[0], ("", '[TOOL_CALLS]f[ARGS]{"path": "a', [self.ran]))

    def test_a_line_end_before_the_name_or_the_list(self):
        # the list used to be run or not depending on how the text was cut, and a name was refused after a line end but not after a space
        for gap in ("", " ", "\n", "\r\n\n  "):
            for form in ('f[ARGS]{"a": 1}', '[{"name": "f", "arguments": {"a": 1}}]', '\n[ {"name": "f", "arguments": {"a": 1}} ]'):
                text = f"[TOOL_CALLS]{gap}{form}"
                self.assertEqual(self.read(text)[0], ("", "", [self.ran]), text)
                for size in (None, 1, 2, 3, 5, 12, 13, 14):
                    self.assertEqual(chunks(text, size), [("content", self.ran)], (text, size))

    def test_the_list_form_loses_no_argument(self):
        # they used to be looked for under `arguments` only, and the call was run with none
        got, d = self.read('[TOOL_CALLS][{"name": "f", "parameters": {"a": 1}}]')
        self.assertEqual((got, d.repairs), (("", "", [self.ran]), ["f: parameters for arguments"]))
        for form in ('{"name": "f", "a": 1}', '{"name": "f", "arguments": {"a": 1}, "b": 2}', '{"name": "f", "arguments": {"a": 1}, "parameters": {"a": 2}}'):
            got, d = self.read(f"[TOOL_CALLS][{form}]")
            self.assertEqual((got, d.broken), (("", f"[TOOL_CALLS][{form}]", []), ["f: it holds more than its name and its arguments"]), form)
        for form in ('{"name": "f"}', '{"name": "f", "id": "x1", "type": "function", "arguments": {}}', '{"name": "f", "arguments": {}, "parameters": {}}'):
            self.assertEqual(self.read(f"[TOOL_CALLS][{form}]")[0], ("", "", [whole("f", "{}")]), form)
        text = '[TOOL_CALLS][{"name": "f", "arguments": {"a": 1e400}}]'
        got, d = self.read(text)
        self.assertEqual((got, d.broken), (("", text, []), ["(no name): a number in its arguments is too large"]))

    def test_the_unread_characters_are_those_of_the_calls(self):
        # counted from the calls, not from the last [TOOL_CALLS] of the answer, which may be a word of it
        bad, says, cut = '[TOOL_CALLS]f[ARGS]{"path": "a" oops}', " The tag [~TOOL_CALLS] opens a call.", '[TOOL_CALLS]f[ARGS]{"path": "a'
        for text, chars, broken in ((bad, len(bad), 1), (bad + says, len(bad), 1), (f"x {bad} y {bad}{says}", 2 * len(bad), 2), (f"[THINK]{bad}[/THINK]{says}", 0, 1), (f"[THINK]plan: [TOOL_CALLS]f[ARGS][/THINK]{says}", 0, 0),
                                    (f"{cut}{self.call}{says}", len(cut), 1)):
            _, d = self.read(text)
            self.assertEqual((d.unread_chars, len(d.broken)), (chars, broken), text)
        _, d = self.read(f"x {cut}", "length")
        self.assertEqual((d.unread_chars, d.broken, d.cut), (len(cut), [], "f"))

    def test_the_thinking_goes_on_after_a_call_it_ran(self):
        # what the model goes on thinking after the call is reasoning, not the beginning of the answer
        cut = '[TOOL_CALLS]f[ARGS]{"path": "foo'
        for text, want in ((f"[THINK]plan {self.call} and more[/THINK]Answer", ("plan  and more", "Answer", [self.ran])), (f"[THINK]plan {self.call}\n[/THINK]\nAnswer", ("plan ", "Answer", [self.ran])),
                           (f"[THINK]plan {self.call}{self.call}", ("plan ", "", [self.ran] * 2)), (f"[THINK]plan {self.call}\n[THINK]more[/THINK]x", ("plan more", "x", [self.ran])),
                           (f"[THINK]plan {self.call} one {self.call} two[/THINK]Answer", ("plan  one  two", "Answer", [self.ran] * 2)), (f"[THINK]plan {self.call} so {cut}[/THINK]Answer", (f"plan  so {cut}", "Answer", [self.ran])),
                           # its [/THINK] never comes: the call ended the thinking, and this is the answer
                           (f"[THINK]plan {self.call}\nDone.", ("plan ", "Done.", [self.ran])), (f"[THINK]plan {self.call} one {self.call} two", ("plan ", " one  two", [self.ran] * 2)),
                           (f"[THINK]plan {self.call} so {cut}", ("plan ", f" so {cut}", [self.ran]))):
            self.assertEqual(self.read(text)[0], want, text)

    def test_the_indentation_after_a_call_is_kept(self):
        for start in ("", "[THINK]a[/THINK]"):                        # the blanks after the thinking are dropped once, not again after the call
            self.assertEqual(self.read(f"{start}{self.call}\n    x = 1")[0], (start[7:8], "\n    x = 1", [self.ran]), start)

    def test_the_server_drops_the_draft_that_takes_the_room_of_the_answer(self):
        d = D.NemochonkDialect(declared=lambda name: name == "f", known=lambda name: name == "f", stream_args=True)
        out = [x for part, real in tokens('[THINK]plan [TOOL_CALLS]f[ARGS]{"path": "foo') for x in d.feed_channels(part, plain=not real)]
        self.assertEqual((merge(out), d.draft, d.drafted), ([("reasoning", "plan ")], True, 0))
        self.assertEqual((merge(d.drop_draft()), d.draft, d.drafted, d.in_think), ([("reasoning", '[TOOL_CALLS]f[ARGS]{"path": "foo')], False, 3, True))      # 3 tokens after its [TOOL_CALLS]
        self.assertEqual(d.drop_draft(), [])
        out = [x for part, real in tokens("[/THINK]Answer") for x in d.feed_channels(part, plain=not real)]
        self.assertEqual((merge(out + d.feed_channels("", final=True)), d.broken), ([("content", "Answer")], []))


class ArgumentsTest(unittest.TestCase):
    """JsonArgs: what the model writes after [ARGS].  The engine has no grammar: a slip that can only mean one thing is repaired, any other makes the call text."""
    def read(self, text):
        """-> (the JSON, None when it is no JSON; the text left; what was repaired; why it is broken), the same for every cut of `text`."""
        def one(*cuts):
            a, js, rest = D.JsonArgs(), "", ""
            for x, y in zip((0, *cuts), (*cuts, len(text))):
                piece, left = a.feed(text[x:y]) if not (a.done or a.broken) else ("", text[x:y])
                js, rest = js + piece, rest + left
            if not (a.done or a.broken):
                piece, left = a.feed("", final=True)
                js, rest = js + piece, rest + left
            self.assertEqual(a.written + rest, text)                 # nothing is lost
            return js if a.done else None, rest, tuple(a.repairs) if a.done else (), a.broken
        want = one()
        for cut in range(1, len(text)):
            self.assertEqual(one(cut), want, (text, cut))
        self.assertEqual(one(*range(1, len(text))), want, text)
        return want

    def test_json_goes_through_as_it_was_written(self):
        for text in ('{}', '{ }', '{"a":1,  "b" : [ 1.50, -2e+3 , {"c":null}] }', '{"a": "\\u00e9 \\/ \\" \\\\ \\n [/THINK] </tool_call>"}', '{"a": "\\ud83d\\ude00 \\uD83D\\uDE00"}', '{"a": "C:\\\\src\\\\new"}', '{"a": "C:\\new"}',
                     '{"a": {"a": {"a": []}}, "a": ""}', '{"\\n": true}'):
            self.assertEqual(self.read(text + " and more"), (text, " and more", (), ""), text)

    def test_a_slip_with_one_meaning_is_repaired(self):
        control, lone, path = "a raw control character in a string", "a backslash that starts no escape", "the backslashes of a Windows path"
        for text, want, repairs in (('{"a": "x\n\ty\r\nz\x07"}', '{"a": "x\\n\\ty\\r\\nz\\u0007"}', (control,)),
                                    ('{"path": "C:\\src\\notes\\test"}', '{"path": "C:\\\\src\\\\notes\\\\test"}', (path,)),
                                    ('{"a": "C:\\src\\", "b": 1}', '{"a": "C:\\\\src\\\\", "b": 1}', (path,)),
                                    ('{"a": "cd \\"C:\\src\\ai\\" && dir"}', '{"a": "cd \\"C:\\\\src\\\\ai\\" && dir"}', (path,)),
                                    ('{"a": "re.compile(\'\\d+\\s*\')\\nx = 1"}', '{"a": "re.compile(\'\\\\d+\\\\s*\')\\nx = 1"}', (lone,)),
                                    ('{"a": "x",}', '{"a": "x"}', ("a comma before a closing bracket",)),
                                    ('{"a": True, "b": [None]}', '{"a": true, "b": [null]}', ("True for true", "None for null")),
                                    ('{"a": "\\ud83d x \\ude00\\ud83d\\ude00"}', '{"a": "\\ufffd x \\ufffd\\ud83d\\ude00"}', ("half of a character",)),
                                    ('{"a": "x = 1\nre.findall(\'\\d+\', x)"}', '{"a": "x = 1\\nre.findall(\'\\\\d+\', x)"}', (control, lone)),
                                    ('{"a": "cd C:\\\\src\\\\new\nls"}', '{"a": "cd C:\\\\src\\\\new\\nls"}', (control,)),
                                    ('{"a": "if x:\n\ty = 1", "b": 1}', '{"a": "if x:\\n\\ty = 1", "b": 1}', (control,)),
                                    ('{"a": {"b": [1, 2', '{"a": {"b": [1, 2]}}', ("a closing bracket left out",))):
            self.assertEqual(self.read(text), (want, "", repairs, ""), text)
            json.loads(want)
        self.assertEqual(self.read('{"a": [1[TOOL_CALLS]g[ARGS]{}'), ('{"a": [1]}', "[TOOL_CALLS]g[ARGS]{}", ("a closing bracket left out",), ""))

    def test_an_escape_beside_a_line_end_as_it_is_can_be_read_two_ways(self):
        # a model that does not escape its line ends may have copied the backslashes of the code as they are: read as escapes, `print('a\nb')` is cut in two lines and `\bword\b` holds two U+0008
        two = "a backslash in its arguments can be read two ways"
        for text in ('{"a": "x = 1\nprint(\'a\\nb\')\n"}', '{"a": "print(\'a\\nb\')\nx = 1"}', '{"a": "import re\nm = re.findall(r\'\\bword\\b\', \'a word\')\n"}', '{"a": "x\ny", "b": "1\\t2"}', '{"a": "x\\ny", "b": "1\r\n2"}',
                     '{"a": "x\ny = \'C:\\\\src\'"}', '{"a": "x = \'\\\\d\'\ny"}', '{"a": "x\ny = \'\\u00e9\'"}', '{"a": "x\ty\\tz"}', '{"a": "x\t\\bword"}'):
            self.assertEqual(self.read(text)[3], two, text)
        for text, want in (('{"a": "x\ty\\nz"}', '{"a": "x\\ty\\nz"}'), ('{"a": "x\ny = \\"z\\""}', '{"a": "x\\ny = \\"z\\""}')):      # a tab as it is says nothing of a line end, and a quote is escaped either way
            self.assertEqual(self.read(text)[0], want, text)

    def test_a_line_end_after_an_undoubled_path_can_be_read_two_ways(self):
        # the string may be one path, or a path, a line end or a tab, and more text
        two, path = "a backslash in its arguments can be read two ways", "the backslashes of a Windows path"
        for text in ("C:\\src\\app\\nThe folder of the app", "see C:\\src\\app\\nThe folder", "D:\\Games\\bin\\n", "C:\\src\\ai\\t12 GB", "C:\\src\\notes\\test", "C:\\\\nsrc\\main.py"):
            self.assertEqual(self.read(f'{{"text": "{text}"}}')[3], two, text)
        # in an argument that is a path no line ends; in a text the path ends with its word
        for key, text in (("path", "C:\\src\\new\\test"), ("filePath", "C:\\Program Files\\nodejs\\node.exe"), ("cwd", "C:\\\\nsrc\\main.py"), ("text", "C:\\src\\temp\\app is the folder.\\nIt is large.")):
            got = self.read(f'{{"{key}": "{text}"}}')
            self.assertEqual(json.loads(got[0])[key], text.replace("\\n", "\n") if key == "text" else text.replace("\\\\", "\\"), text)
        self.assertEqual(self.read('{"path": "D:\\Games\\bin\\n"}')[3], two)

    def test_a_number_json_cannot_hold_is_no_argument(self):
        for number in ("1e400", "-1E+999", "[1, 2e308]"):              # Python reads it as Infinity, which is no JSON: a strict client could not read the call
            self.assertEqual(self.read(f'{{"a": {number}}}')[3], "a number in its arguments is too large", number)
        self.assertEqual(self.read('{"a": [1e308, 1e-400, 9007199254740993]}'), ('{"a": [1e308, 1e-400, 9007199254740993]}', "", (), ""))

    def test_anything_else_is_broken_and_says_why(self):
        two, ends, no = "a backslash in its arguments can be read two ways", "the reply ends inside its arguments", "its arguments are not JSON"
        for text, why in (('{"a": "x', ends), ('{"a": "x",', ends), ('{"a":', ends), ("{", ends), ('{"a": "x[TOOL_CALLS]g[ARGS]{"', ends),
                          ('{"a": 1 "b": 2}', no), ("{'a': 1}", no), ("{a: 1}", no), ('{"a": x}', no), ('{"a": NaN}', no), ('{"a": 01}', no), ('{"a": 1,, "b": 2}', no), ('{"a": "he said "no"."}', no), ('{"a": 1]', no),
                          ('{"a": "cd C:\\src\\new"}', two), ('{"a": "src\\new\\app"}', two), ('{"a": "\\\\server\\share"}', two), ('{"a": "it\\\'s"}', two), ('{"a": "\\alpha + \\theta"}', two), ('{"a": "\\d \\b"}', two)):
            got = self.read(text)
            self.assertEqual((got[0], got[3]), (None, why), text)
        self.assertEqual(self.read('{"a": ' + "[" * 300)[3], "its arguments are nested too deep")


class ParserTest(unittest.TestCase):
    def parse(self, text, *, size=3, tools=WEATHER, finish="stop"):
        p = NemochonkOutputParser(thinking=True, tools=[t["function"] for t in tools], stream_tools=True, recover=False)
        events = []
        for i in range(0, len(text), size):
            events += p.feed(text[i:i + size])
        events += p.finish(finish)
        return events

    def calls(self, ev):
        return [e.call for e in ev if e.kind == "tool_call"]

    def test_tool_call_event_with_typed_arguments(self):
        for size in (1, 2, 7, 1000):
            ev = self.parse(f"Checking.\n{CALL}", size=size)
            calls = self.calls(ev)
            self.assertEqual(len(calls), 1, size)
            self.assertEqual(calls[0].name, "get_weather")
            self.assertEqual(calls[0].arguments, {"city": "Paris", "days": 3})
            self.assertEqual("".join(e.text for e in ev if e.kind == "content").strip(), "Checking.")

    def test_string_values_that_look_like_numbers_stay_strings_and_nested_values_stay_typed(self):
        tools = [{"type": "function", "function": {"name": "t", "parameters": {"type": "object", "properties": {"id": {"type": "string"}}}}}]
        ev = self.parse('[TOOL_CALLS]t[ARGS]{"id": "42", "flag": true, "n": 1.5, "o": {"a": [1, {"b": null}]}, "s": "007", "e": ""}', tools=tools, size=4)
        (call,) = self.calls(ev)
        self.assertEqual(call.arguments, {"id": "42", "flag": True, "n": 1.5, "o": {"a": [1, {"b": None}]}, "s": "007", "e": ""})
        self.assertIsInstance(call.arguments["id"], str)
        self.assertIsInstance(call.arguments["s"], str)

    def test_a_final_call_is_a_call_not_raw_content_finish_feeds_the_base_parser(self):
        # OutputParser.finish() flushes a held call by feeding ""; the community parser skipped an empty feed and leaked "<tool_call>..." as content
        for text in (CALL, "[THINK]plan[/THINK]" + CALL, CALL + CALL.replace("Paris", "Rome")):
            ev = self.parse(text, size=len(text))
            self.assertTrue(self.calls(ev), text)
            content = "".join(e.text for e in ev if e.kind == "content")
            self.assertNotIn("<tool_call>", content)
            self.assertNotIn("<function=", content)
        ev = self.parse(CALL + CALL.replace("Paris", "Rome"), size=5)
        self.assertEqual([c.arguments["city"] for c in self.calls(ev)], ["Paris", "Rome"])

    def test_the_last_call_survives_a_bare_finish_after_one_big_feed(self):
        p = NemochonkOutputParser(thinking=False, tools=[t["function"] for t in WEATHER], stream_tools=False)
        ev = p.feed(CALL)
        ev += p.finish(None)
        self.assertEqual([c.name for c in (e.call for e in ev if e.kind == "tool_call")], ["get_weather"])

    def test_thinking_is_a_channel_and_starts_in_the_model_own_block(self):
        ev = self.parse("[THINK]I should call the tool.[/THINK]Sure.")
        self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning"), "I should call the tool.")
        self.assertEqual("".join(e.text for e in ev if e.kind == "content").strip(), "Sure.")

    def test_no_thinking_block_is_all_content(self):
        ev = self.parse("Just the answer.")
        self.assertFalse([e for e in ev if e.kind == "reasoning"])
        self.assertEqual("".join(e.text for e in ev if e.kind == "content"), "Just the answer.")

    def test_literal_think_text_in_the_answer_is_kept(self):
        ev = self.parse("Write <think> like this </think> please.")
        self.assertEqual("".join(e.text for e in ev if e.kind == "content"), "Write <think> like this </think> please.")

    def test_a_call_inside_the_thinking_is_a_call_only_for_a_declared_tool(self):
        ev = self.parse('[THINK]I need it.[TOOL_CALLS]get_weather[ARGS]{"city": "X"}')
        self.assertEqual([(c.name, c.arguments) for c in self.calls(ev)], [("get_weather", {"city": "X"})])
        self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning"), "I need it.")
        self.assertEqual("".join(e.text for e in ev if e.kind == "content"), "")
        for tools in (WEATHER, []):
            ev = self.parse('[THINK]maybe [TOOL_CALLS]get_time[ARGS]{"city": "X"}[/THINK]done', tools=tools)
            self.assertFalse(self.calls(ev))
            self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning"), 'maybe [TOOL_CALLS]get_time[ARGS]{"city": "X"}')
            self.assertEqual("".join(e.text for e in ev if e.kind == "content"), "done")

    def test_a_call_after_code_is_a_call_streamed_or_not(self):
        # the base parser takes a `<tool_call>` inside code for a quoted example, and one after a `<tool_call>` in the text for its body: such a call used to be shown and not run, unless it was
        # streamed with arguments
        for before in ("```python\nx = 1\n```", "```python\nx = 1\n", "the name ` is", "as in:\n\n    ", "the <tool_call>", 'the <tool_call>{"name"'):
            for args, want in (('{"city": "X"}', {"city": "X"}), ("{}", {})):
                for form in (f"[TOOL_CALLS]get_weather[ARGS]{args}", '[TOOL_CALLS][{"name": "get_weather", "arguments": %s}]' % args):
                    for stream in (False, True):
                        for size in (1, 5, 1000):
                            p = NemochonkOutputParser(tools=[t["function"] for t in WEATHER], stream_tools=stream)
                            text = f"[THINK]r[/THINK]{before}{form}"
                            ev = [e for i in range(0, len(text), size) for e in p.feed(text[i:i + size])] + p.finish("stop")
                            self.assertEqual([(c.name, c.arguments) for c in self.calls(ev)], [("get_weather", want)], (before, form, stream, size))
                            self.assertEqual("".join(e.text for e in ev if e.kind == "content").rstrip(), before.rstrip())
        # typed by the model as text, the same form inside code stays an example
        ev = self.parse("```\n" + whole("get_weather", '{"city": "X"}') + "\n```")
        self.assertFalse(self.calls(ev))

    def read(self, text, *, tools=WEATHER, finish="stop"):
        """The same reply streamed or not, whole or in pieces, by tokens as the server reads it (`real`) or as a text: -> (reasoning, content, calls run, broken calls, repairs), one result for all."""
        seen = []
        for stream, size, real in itertools.product((True, False), (1, 2, 5, 13, len(text)), (True, False)):
            p = NemochonkOutputParser(tools=[t["function"] for t in tools], stream_tools=stream, recover=True, declared_only=True)
            ev = [e for part, tag in tokens(text, size) for e in p.feed_token(part, is_special=tag)] if real else [e for i in range(0, len(text), size) for e in p.feed(text[i:i + size])]
            ev += p.finish(finish)
            sent = {}
            for e in ev:
                if e.kind == "tool_args":
                    sent[e.call.id] = sent.get(e.call.id, "") + e.text
            for call in self.calls(ev):
                if stream:
                    self.assertEqual(json.loads(sent.pop(call.id)), call.arguments)
            self.assertFalse(real and sent, text)                    # the server announces a call once it is whole
            for args in sent.values():                               # announced, then broken or cut: what went out must never read as arguments
                self.assertRaises(ValueError, json.loads, args)
            seen.append(("".join(e.text for e in ev if e.kind == "reasoning"), "".join(e.text for e in ev if e.kind == "content"), [(c.name, c.arguments) for c in self.calls(ev)], p.broken_calls, sorted(set(p.notes))))
            self.assertEqual(seen[-1], seen[0], (text, stream, size, real))
        return seen[0]

    def test_a_call_that_cannot_be_read_is_the_text_the_model_wrote_and_says_why(self):
        # once its arguments had begun, it used to vanish: no call, no text, no line in the log
        for call, why in (('[TOOL_CALLS]get_weather[ARGS]{"city": "Paris" "days": 3}', "get_weather: its arguments are not JSON"),
                          ('[TOOL_CALLS]get_weather[ARGS]{"city": "Par', "get_weather: the reply ends inside its arguments"),
                          ("[TOOL_CALLS]get_weather[ARGS] city=Paris", "get_weather: no JSON after its [ARGS]"),
                          ('[TOOL_CALLS]get_weather{"city": "Paris"}', "(no name): no [ARGS] after its name"),
                          ("[TOOL_CALLS]get_weather", "get_weather: no [ARGS] after its name"),
                          ('[TOOL_CALLS][ARGS]{"city": "Paris"}', "(no name): no tool name before its [ARGS]"),
                          ('[TOOL_CALLS][{"name": "get_weather", "arguments": {"city": x}}]', "(no name): its arguments are not JSON"),
                          ('[TOOL_CALLS][{"tool": "get_weather"}]', "(no name): no list of calls")):
            self.assertEqual(self.read(f"[THINK]r[/THINK]I look: {call}"), ("r", f"I look: {call}", [], [why], []), call)
        good, bad = [("get_weather", {"city": "Paris", "days": 3})], '[TOOL_CALLS]get_weather[ARGS]{"city": x}'          # a good call beside it is still run
        for text, left in ((f"{bad}{CALL}", bad), (f"{CALL}{bad} end", f"{bad} end"), (f"{CALL}\n{bad}", bad), (f"[TOOL_CALLS]get_weather {CALL}", "[TOOL_CALLS]get_weather ")):
            got = self.read(f"[THINK]r[/THINK]{text}")
            self.assertEqual((*got[:3], len(got[3])), ("r", left, good, 1), text)

    def test_a_call_cut_by_max_tokens_is_not_run_and_is_named(self):
        for text, name in (('[TOOL_CALLS]get_weather[ARGS]{"city": "Par', "get_weather"), ("[TOOL_CALLS]get_weather[ARGS]", "get_weather"), ("[TOOL_CALLS]get_wea", "get_wea"), ('[TOOL_CALLS][{"name": "get_weather", "arg', "(no name)"),
                           (CALL, ""), ("[THINK]the tag [TOOL_CALLS]", ""), ("[THINK]r[/THINK]x", "")):
            for stream in (True, False):
                p = NemochonkOutputParser(tools=[t["function"] for t in WEATHER], stream_tools=stream)
                ev = p.feed(text) + p.finish("length")
                self.assertEqual((len(self.calls(ev)), p.cut_call, p.broken_calls), (int(text == CALL), name, []), (text, stream))
                if name and not any(e.kind == "tool_start" for e in ev):       # (a call already announced stays unfinished: the finish says why)
                    self.assertEqual("".join(e.text for e in ev if e.kind == "content"), text)

    def test_a_repaired_call_is_run_and_noted(self):
        raw = '[TOOL_CALLS]get_weather[ARGS]{"city": "New\nYork\tCity", "days": 3,}'
        self.assertEqual(self.read(raw), ("", "", [("get_weather", {"city": "New\nYork\tCity", "days": 3})], [], ["get_weather: a comma before a closing bracket", "get_weather: a raw control character in a string"]))

    def test_a_call_of_an_unknown_tool_is_the_exact_text(self):
        # it used to be shown as a `<tool_call>` the model never wrote
        for call in ('[TOOL_CALLS] get_time [ARGS]  {"b":1,  "a": "\\u00e9 [/THINK] [TOOL_CALLS]get_weather[ARGS]{}"}', '[TOOL_CALLS]get_time[ARGS]{"a": 1 2}', "[TOOL_CALLS]get_time[ARGS]"):
            for tools in (WEATHER, []):
                got = self.read(f"[THINK]r[/THINK]As in {call} here [THINK].", tools=tools)
                if tools or not call.endswith("[ARGS]"):
                    self.assertEqual(got[:4], ("r", f"As in {call} here [THINK].", [], []), (call, bool(tools)))
        p = NemochonkOutputParser(tools=[t["function"] for t in WEATHER], stream_tools=True, declared_only=True)
        p.feed("[TOOL_CALLS]get_time[ARGS]{}")
        p.finish("stop")
        self.assertEqual((p.unread, p.unread_names), (1, ["get_time"]))

    def test_the_call_forms_of_other_models_are_text(self):
        # they used to be run
        hermes = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
        invoke = '<function_calls>\n<invoke name="get_weather">\n<parameter name="city">Paris</parameter>\n</invoke>\n</function_calls>'
        bare = "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>"
        for form in (hermes, invoke, bare, f"<tool_call>\n{bare}\n</tool_call>", whole("get_weather", '{"city": "Paris"}')):
            self.assertEqual(self.read(f"[THINK]r[/THINK]{form}"), ("r", form, [], [], []), form)
            self.assertEqual(self.read(f"[THINK]r {form}[/THINK]x\n{form}\ny"), (f"r {form}", f"x\n{form}\ny", [], [], []), form)
            self.assertEqual(self.read(f"{CALL}\n\n{form}"), ("", form, [("get_weather", {"city": "Paris", "days": 3})], [], []), form)

    def test_a_schema_whose_required_is_no_list(self):
        # `"required": true` beside the properties (as an OpenAPI parameter has it): the reply used to be an HTTP error
        for required in (True, "city", None, [None, 3, "city"], {"city": True}):
            tools = [{"function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string", "required": True}}, "required": required}}}]
            self.assertEqual(self.read(CALL, tools=tools)[2], [("get_weather", {"city": "Paris", "days": 3})], required)
        p = NemochonkOutputParser(tools=[tools[0]["function"] | {"parameters": {"type": "object", "required": ["city", "to", 3]}}], stream_tools=True)
        p.feed(CALL)
        p.finish("stop")
        self.assertEqual(p.missing_required, [{"name": "get_weather", "missing": ["to"]}])

    def test_a_long_call_is_read_in_linear_time(self):
        import time
        args = json.dumps({"city": 'x = "\\d"\n\ty = [1, 2]\n' * 8000})         # 200 000 characters and more, a few at a time: the list form used to be read from its start again at every token (minutes)
        for text in (f"[TOOL_CALLS]get_weather[ARGS]{args}", '[TOOL_CALLS][{"name": "get_weather", "arguments": %s}]' % args, f"[TOOL_CALLS]get_time[ARGS]{args}"):
            p, t = NemochonkOutputParser(tools=[t["function"] for t in WEATHER], stream_tools=True), time.perf_counter()
            ev = [e for i in range(0, len(text), 4) for e in p.feed(text[i:i + 4])] + p.finish("stop")
            self.assertLess(time.perf_counter() - t, 10, text[:60])
            self.assertEqual([c.arguments for c in self.calls(ev)] or "".join(e.text for e in ev if e.kind == "content"), [json.loads(args)] if "get_time" not in text else text)

    def test_reasoning_state_properties(self):
        p = NemochonkOutputParser(tools=[t["function"] for t in WEATHER])
        p.feed("[THINK]abc")
        self.assertTrue(p.reasoning_now)
        p.feed("[/THINK]x")
        self.assertFalse(p.reasoning_now)
        self.assertTrue(p.clean)
        self.assertIn("[/THINK]", p.wrap_up)

    def test_the_call_being_written_has_a_name_before_it_is_announced(self):
        # (a long one takes minutes: the server's status line names it all that time)
        p = NemochonkOutputParser(tools=[t["function"] for t in WEATHER], stream_tools=True)
        seen = [([e.kind for e in p.feed_token(piece, is_special=piece in ("[THINK]", "[TOOL_CALLS]", "[ARGS]"))], p.writing)
                for piece in ("[THINK]", "plan", "[TOOL_CALLS]", "get_weather", "[ARGS]", '{"city": "Par', 'is"', "}", " so")]
        self.assertEqual(seen, [([], ""), (["reasoning"], ""), ([], ""), ([], "")] + [([], "get_weather")] * 3 + [(["tool_start", "tool_args", "tool_call"], ""), ([], "")])

    def test_parser_for_the_template(self):
        src = TEMPLATE.read_text(encoding="utf-8")
        self.assertEqual(toolformat.tool_format(src), "nemochonk")
        self.assertIs(parser_for_template(src), NemochonkOutputParser)
        self.assertIs(parser_for_template(None), OutputParser)


class ResultsOrderTest(unittest.TestCase):
    """frontend.RESULTS_BY_CALL, set with a GGUF's own template (Contour C2-Lite): the results of a turn go in the order of its calls whatever the history lacks, as in llama.cpp."""
    def order(self, *turns, on=True):
        """`turns`: "abc" an assistant turn that calls a, b and c, ("c", "a") their results as received -> the results as the template gets them."""
        msgs = [{"role": "user", "content": "go"}]
        for t in turns:
            if isinstance(t, str):
                msgs.append({"role": "assistant", "content": None, "tool_calls": [{"id": c, "type": "function", "function": {"name": "f", "arguments": "{}"}} for c in t]})
            else:
                msgs += [{"role": "tool", "tool_call_id": c, "content": c} for c in t]
        was, frontend.RESULTS_BY_CALL = frontend.RESULTS_BY_CALL, on
        try:
            return "".join(m["content"] for m in frontend.openai_to_messages({"messages": msgs})[0] if m["role"] == "tool")
        finally:
            frontend.RESULTS_BY_CALL = was

    def test_results_follow_the_calls_even_when_some_are_missing_or_unknown(self):
        for turns, on, off in ((("abc", ("c", "a")), "ac", "ca"), (("abc", ("c", "x", "a")), "acx", "cxa"), (("abc", ("b", "a", "b")), "abb", "bab"), (("ab", ("b", "a")), "ab", "ab"), (("ab", ("x", "y")), "xy", "xy"),
                               (("ab", ("b",), "cd", ("d", "c", "a")), "bcda", "bdca"), (("ab", "c", ("c", "b", "a")), "abc", "cba")):
            self.assertEqual((self.order(*turns), self.order(*turns, on=False)), (on, off), turns)
        self.assertFalse(frontend.RESULTS_BY_CALL)                   # off unless the server says so


class TemplateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frontend.use_family("nemochonk")
        cls.t = ChatTemplate(TEMPLATE)

    @classmethod
    def tearDownClass(cls):
        frontend.use_family(None)

    def test_caps(self):
        self.assertEqual(self.t.caps, {"supports_tools": True, "supports_tool_calls": True, "supports_system_role": True, "supports_parallel_tool_calls": True,
                                       "supports_preserve_reasoning": True})

    def test_effort_levels_and_the_default(self):
        msgs = [{"role": "user", "content": "hi"}]
        for given, want in (("low", "low"), ("high", "high"), ("max", "max"), ("xhigh", "max"), ("medium", "high"), (None, "high")):
            kw = {} if given is None else {"reasoning_effort": given}
            self.assertEqual(self.t.render(msgs, **kw), f'<s>[MODEL_SETTINGS]{{"reasoning_effort": "{want}"}}[/MODEL_SETTINGS][INST]hi[/INST]', given)

    def test_none_leaves_the_block_out_and_closes_an_empty_thinking(self):
        msgs = [{"role": "user", "content": "hi"}]
        for kw in ({"reasoning_effort": "none"}, {"enable_thinking": False}, {"reasoning_effort": "off"}):
            self.assertEqual(self.t.render(msgs, **kw), "<s>[INST]hi[/INST][THINK][/THINK]", kw)
        # a last message from the assistant (a prefill) gets no empty block; a tool result does
        self.assertEqual(self.t.render(msgs + [{"role": "assistant", "content": "ok"}], reasoning_effort="none"), "<s>[INST]hi[/INST]ok")     # a last assistant message is a prefill: no end token (mistral_common continue_final_message)
        self.assertTrue(self.t.render(msgs + [{"role": "tool", "content": "r"}], reasoning_effort="none").endswith("[TOOL_RESULTS]r[/TOOL_RESULTS][THINK][/THINK]"))

    def test_default_follows_the_config(self):
        msgs = [{"role": "user", "content": "hi"}]
        try:
            D.set_default("low")
            self.assertIn('"low"', self.t.render(msgs))
            self.assertIn('"max"', self.t.render(msgs, reasoning_effort="max"))      # a request wins
            D.set_default("none")
            self.assertTrue(self.t.render(msgs).endswith("[/INST][THINK][/THINK]"))
        finally:
            D.set_default("high")
        self.assertIn('"high"', self.t.render(msgs))

    def test_the_tool_call_history_is_rendered_in_the_models_spelling(self):
        msgs = [{"role": "user", "content": "weather?"}, {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Paris", "n": 3}}}]},
                {"role": "tool", "content": "sunny"}]
        text = self.t.render(msgs, tools=[w["function"] for w in WEATHER])
        self.assertIn('[TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "n": 3}</s>[TOOL_RESULTS]sunny[/TOOL_RESULTS]', text)

    def test_effort_words(self):
        self.assertEqual(frontend.effort_kwargs("max"), {"reasoning_effort": "max"})
        self.assertEqual(frontend.effort_kwargs("none"), {"reasoning_effort": "none"})
        self.assertEqual(frontend.effort_kwargs(False), {"enable_thinking": False})
        self.assertEqual(frontend.effort_kwargs("medium"), {"reasoning_effort": "high"})
        with self.assertRaises(ValueError):
            frontend.effort_kwargs("ludicrous")
        self.assertTrue(frontend.thinking_enabled({"reasoning_effort": "low"}))
        self.assertFalse(frontend.thinking_enabled({"reasoning_effort": "none"}))
        self.assertFalse(frontend.thinking_enabled({"enable_thinking": False}))

    def test_wants_thinking_and_template_kwargs(self):
        self.assertTrue(D.wants_thinking({}))
        for word in ("none", "off", "false"):
            self.assertFalse(D.wants_thinking({"reasoning_effort": word}), word)
        self.assertFalse(D.wants_thinking({"enable_thinking": False, "reasoning_effort": "high"}))
        kw = D.template_kwargs({"reasoning_effort": "xhigh", "preserve_thinking": False})
        self.assertEqual(kw["reasoning_effort"], "max")
        self.assertEqual((kw["bos_token"], kw["eos_token"]), ("<s>", "</s>"))
        self.assertNotIn("enable_thinking", kw)


    def test_literal_closing_tool_call_tag_in_args_is_preserved(self):
        # PR #10394: literal </tool_call>, </arguments>, </function> inside JSON argument strings must survive NemochonkDialect + OutputParser intact across chunk sizes
        raw_text = 'before </tool_call> mid </arguments> and </function> after'
        payload = json.dumps({"path": "a.py", "content": raw_text})
        stream = f'[TOOL_CALLS]write_file[ARGS]{payload}'
        for size in (1, 2, 7, len(stream)):
            p = NemochonkOutputParser(thinking=True, stream_tools=True)
            events = []
            for i in range(0, len(stream), size):
                events.extend(p.feed(stream[i:i + size]))
            events.extend(p.finish())
            calls = [e.call for e in events if e.kind == "tool_call"]
            self.assertEqual(len(calls), 1, (size, events))
            self.assertEqual(calls[0].name, "write_file")
            self.assertEqual(calls[0].arguments, {"path": "a.py", "content": raw_text})
            self.assertEqual(json.loads("".join(e.text for e in events if e.kind == "tool_args")), {"path": "a.py", "content": raw_text})
            self.assertEqual("".join(e.text for e in events if e.kind == "content"), "")

    def test_streamed_tool_call_emits_live_tool_args_before_closing_brace(self):
        # #10532: long write_file calls must stream tool_start and incremental tool_args pieces as JSON arrives, not wait for the final }.
        tools = [{"name": "write_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}]
        body = "<html>\n<body>\n" + "".join(f"<p>line {i} </parameter></function></tool_call></p>\n" for i in range(25)) + "</body>\n</html>"
        payload = json.dumps({"path": "index.html", "content": body, "emoji": "\U0001f600", "num": 42, "flag": True}, ensure_ascii=True)
        stream = f"[TOOL_CALLS]write_file[ARGS]{payload}"
        for size in (1, 3, 7, 19, len(stream)):
            p = NemochonkOutputParser(thinking=True, tools=tools, stream_tools=True)
            events = []
            saw_args_before_close = False
            for i in range(0, len(stream), size):
                chunk = stream[i:i + size]
                evs = p.feed(chunk)
                events.extend(evs)
                if i + size < len(stream) - 1 and any(e.kind == "tool_args" for e in evs):
                    saw_args_before_close = True
            events.extend(p.finish("stop"))
            if size < len(stream):
                self.assertTrue(saw_args_before_close, f"size={size} held tool_args until close")
            starts = [e for e in events if e.kind == "tool_start"]
            arg_pieces = [e.text for e in events if e.kind == "tool_args"]
            calls = [e.call for e in events if e.kind == "tool_call"]
            self.assertEqual(len(starts), 1, size)
            self.assertEqual(len(calls), 1, size)
            self.assertEqual(calls[0].id, starts[0].call.id)
            self.assertEqual(calls[0].name, "write_file")
            self.assertEqual(calls[0].arguments, {"path": "index.html", "content": body, "emoji": "\U0001f600", "num": 42, "flag": True})
            self.assertEqual(json.loads("".join(arg_pieces)), calls[0].arguments)
            if size <= 7:
                self.assertGreater(len(arg_pieces), 10, f"expected incremental pieces for size={size}")

    def test_cut_streamed_tool_call_never_emits_tool_call_and_parallel_calls_stay_two(self):
        tools = [{"name": "write_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}]
        # Cut mid-object: tool_start/tool_args may stream, but finish() must NOT emit tool_call.
        p = NemochonkOutputParser(thinking=True, tools=tools, stream_tools=True)
        evs = p.feed('[TOOL_CALLS]write_file[ARGS]{"path": "a.txt", "content": "cut') + p.finish("length")
        self.assertTrue(any(e.kind == "tool_start" for e in evs))
        self.assertEqual([e for e in evs if e.kind == "tool_call"], [])
        # Two consecutive calls stay two distinct calls with distinct IDs.
        two = '[TOOL_CALLS]write_file[ARGS]{"path": "a.txt", "content": "1"}[TOOL_CALLS]write_file[ARGS]{"path": "b.txt", "content": "2"}'
        p2 = NemochonkOutputParser(thinking=True, tools=tools, stream_tools=True)
        evs2 = []
        for i in range(0, len(two), 5):
            evs2.extend(p2.feed(two[i:i + 5]))
        evs2.extend(p2.finish("stop"))
        calls = [e.call for e in evs2 if e.kind == "tool_call"]
        self.assertEqual([c.arguments["path"] for c in calls], ["a.txt", "b.txt"])
        self.assertNotEqual(calls[0].id, calls[1].id)


if __name__ == "__main__":
    unittest.main()
