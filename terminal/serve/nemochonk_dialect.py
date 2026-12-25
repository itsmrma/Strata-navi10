"""NemoChonk-Nano-95B-A7B's text spelling (Mistral Tekken v15), translated for serve's OutputParser.

What the model writes (the ids are the model's own tekken.json: [THINK] 34, [/THINK] 35, [TOOL_CALLS] 9, [ARGS] 32; they are control tokens, so they decode to their text):

    [THINK]reasoning[/THINK]answer text</s>
    [THINK]reasoning[/THINK][TOOL_CALLS]NAME[ARGS]{"k": "v"}</s>
    [TOOL_CALLS]NAME[ARGS]{...}[TOOL_CALLS]NAME2[ARGS]{...}</s>          (parallel calls: the tag again for each one)

and, as the integration pack's guide also documents (accepted, never written by the template): `[TOOL_CALLS][{"name": NAME, "arguments": {...}}, ...]`.

`NemochonkDialect.feed_channels()` turns the stream into typed chunks, `("reasoning", text)` and `("content", text)`; a whole tool call is a content chunk in the form OutputParser reads,
`<tool_call>\\n<function=NAME>\\n<arguments>{raw JSON}</arguments>\\n</function>\\n</tool_call>`: the arguments are the model's own JSON object, so every value keeps its type (a string "42" stays
a string, nested objects stay objects); parse_tool_call reads that form in recovery mode, which the NemochonkOutputParser always turns on.  The chunks of one call are held until its JSON object is
whole (a half-written call is never run).

Where a tag counts, so that an answer about these tags comes out as it was written:
  * the model writes its tags as control tokens and quotes one in ordinary letters.  The server says which it is, token by token (`plain`): no tag in letters counts (but the `[ARGS]` of a call that a
    real `[TOOL_CALLS]` opened), and a real one does.  A `[/THINK]` when the thinking is over already says nothing and is dropped, a `[THINK]` opens it again; only in code, in quotes or inside a
    sentence is one of them a word of the answer (_word_of_the_text).  In the arguments of a call a real tag is a quotation when its string is closed (_read);
  * when nobody says (`plain` None: a text read at once, the tests), `[THINK]` opens the thinking at the start of the reply only (or right after a call), `[/THINK]` closes it once, and anywhere else
    both are text, as in llama.cpp.

What it does NOT do (each is a bug of the community engine's dialect, PR #10138, found in its review):
  * there is no `[CALLS]` tag (the token does not exist);
  * a literal `<think>` in prose or in an argument is plain text: this module never writes or strips `<think>` (the reasoning is a channel of its own);
  * inside `[THINK]...[/THINK]` a `[TOOL_CALLS]` is reasoning text: it never opens a call and never swallows the `[/THINK]` after it.  The one exception is a whole call of a tool the request
    declares (`declared`): the model went from its thinking to the call without a `[/THINK]`, so the call is run and not lost (what follows it is more thinking if that `[/THINK]` comes, else the answer);
  * an `[ARGS]` followed by nothing, or by something that is not a JSON object, does not hold the stream until the end.

What becomes of a call, so that none is lost:
  * an empty `[ARGS]` is a call with no arguments, and arguments that are not JSON are repaired when they can only mean one thing (JsonArgs);
  * any other call that cannot be read is the text the model wrote, and `broken` says which and why.  So is a call of a tool the request does not know (`known`);
  * the end of the reply (`final=True`) flushes everything held.
"""
from __future__ import annotations

import collections
import json
import logging
import re

LOGGER = logging.getLogger(__name__)
_ARRAY_OPEN = re.compile(r"\[\s*\{")
_ARRAY_WAIT = re.compile(r"\[\s+")
THINK, THINK_END = "[THINK]", "[/THINK]"
CALLS, ARGS = "[TOOL_CALLS]", "[ARGS]"
TAGS = (THINK, THINK_END, CALLS, ARGS)
#: the control tokens a quoted message must not be able to write (serve encodes everything else of the template's own as plain): the ids and texts are strata_control/nemochonk_family.py's
MAX_NAME_CHARS = 256
MAX_ARGS_CHARS = 4 * 1024 * 1024
MAX_GAP_CHARS = 64          # whitespace after [ARGS] / [TOOL_CALLS] before anything else
MAX_REPLAYS = 32            # how many times a reply is read again from a [TOOL_CALLS] that stood in a string never closed
WRAP_UP = "\n\nI have thought about this long enough; time to give my answer.[/THINK]"
WRAP_UP_SHORT = THINK_END

_NAME_STOPS = (ARGS, CALLS, THINK, THINK_END)
_ARG_KEYS = ("arguments", "parameters")         # of the array form (`parameters`: another family's word for them)
_NAME = re.compile(r"[\w.:/\-]{1,80}")          # what a log line may show of a call's name (anything longer or stranger is the answer's own text)


def _partial_at(buf: str, tags) -> int:
    """Where the tail of `buf` starts a proper prefix of one of `tags` (so it must wait for more text); -1 when it does not."""
    start = max(0, len(buf) - max(len(t) for t in tags) + 1)
    j = buf.find("[", start)
    while j >= 0:
        tail = buf[j:]
        if any(t.startswith(tail) and t != tail for t in tags):
            return j
        j = buf.find("[", j + 1)
    return -1


def _earliest(buf: str, tags):
    best, which = -1, None
    for t in tags:
        i = buf.find(t)
        if i >= 0 and (best < 0 or i < best):
            best, which = i, t
    return best, which


def call_text(name: str, args_json: str) -> str:
    """One whole call in the form OutputParser reads (the arguments as the model's own JSON object).
    Escape `</` as `\\u003c/` (valid RFC 8259 JSON string escape) so literal `</tool_call>` / `</arguments>` / `</function>` inside argument strings cannot prematurely close the wrapper (PR #10394)."""
    safe = args_json.replace("</", r"\u003c/")
    return f"<tool_call>\n<function={name.strip()}>\n<arguments>{safe}</arguments>\n</function>\n</tool_call>"


class WholeCall(str):
    """call_text() of a call read from the model's own tags, with its `name` and `body` (what the wrapper holds): the parser takes it as the call it is, wherever it stands in the text."""

    def __new__(cls, name: str, args_json: str):
        self = super().__new__(cls, call_text(name, args_json))
        self.name = name.strip()
        self.body = self[len("<tool_call>\n"):-len("\n</tool_call>")]
        return self


# ---- the arguments of a call ----

_PLAIN = re.compile(r'[^"\\\x00-\x1f]+')                            # what a JSON string holds as it is
_GAP = re.compile(r"[ \t\r\n]+")
_ESCAPE = re.compile(r'\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})')
_HALF_ESCAPE = re.compile(r"\\(?:u[0-9a-fA-F]{0,3})?")
_HALF_CHAR = re.compile(r"\\u[dD][89a-fA-F]")                       # an emoji is two escapes, and one of them alone is no character
_WHOLE_CHAR = re.compile(r"\\u[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2}")
_MORE_CHAR = re.compile(r"\\u[dD][89abAB][0-9a-fA-F]{2}(?:\\(?:u(?:[dD](?:[c-fC-F][0-9a-fA-F]?)?)?)?)?")
_WORD = re.compile(r"[A-Za-z0-9+\-.]+")
_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+\-]?[0-9]+)?")
_HALF_NUMBER = re.compile(r"-?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]*)?(?:(?<=[0-9])[eE][+\-]?[0-9]*)?)?")
_LITERALS = {"true": "true", "false": "false", "null": "null", "True": "true", "False": "false", "None": "null"}
_SPELLED = {"\n": r"\n", "\t": r"\t", "\r": r"\r", "\b": r"\b", "\f": r"\f"}
_WORD_ENDS = re.compile(r"[\s'`]")
_WORD_STARTS = "\0 \"'`=(,;:<>|&"                                   # what may stand before a network path (`\\server\share`) in a string
_DRIVE = re.compile(r"(?:^|[^A-Za-z0-9])[A-Za-z]:$")               # `C:`, not the `p:` of `http:`
_UNQUOTED_DRIVE = re.compile(r"[\0\s=(,;][A-Za-z]:$")               # the same, not in the quotes of a piece of code (which doubles its backslashes itself)
_ONE_PATH = re.compile(r'[^:*?"<>|\x00-\x1f]{0,400}')               # what may follow the drive in a string that is one Windows path, ...
_NAMES = re.compile(r"(?:[\\/]+[^\\/]*[^\\/ .])*[\\/]*")           # ... whose names never end in a space or a dot
_PATH_KEY = re.compile(r"(?:paths?|files?|(?:file|dir)_?names?|dirs?|director(?:y|ies)|folders?|cwd|root|src|dst|dest|destination)$", re.I)     # an argument that is a path
_PATH_WORD = re.compile(r"(?:[\w.\-~$%@+=#/]|\\[\w.\-~$%@+=#/\\]){1,400}")   # a path inside a longer text goes to the end of its word
_LINE_IN_PATH = re.compile(r"\\n|\\t(?![a-z])")                     # in a path whose backslashes are not doubled: a name, or the end of the line or a tab after the path (`\temp` is a name)
_LINE_AFTER_PATH = re.compile(r"\\[nrt]$")                          # the same where nothing but a path is expected
_CALL_OPENS = re.compile(r"[\[\]] ?\{$")                            # `[ARGS]{` or `[TOOL_CALLS][{` right before a quote: the first one of a call's own arguments
_SLASHES = re.compile(r"\\(?:u(?:(?![dD][89a-fA-F])[0-9a-fA-F]{4}|[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2})|[\s\S])?")
MAX_DEPTH = 200
MAX_WORD_CHARS = 1000       # a number longer than this is no argument (and Python refuses to read it)
_TWO_READINGS = "a backslash in its arguments can be read two ways"


def _lone(path: str) -> list[str]:
    """The backslashes of `path` that are not doubled, each with the character after it (`\\u00e9` is an escape in a path too)."""
    return [g for g in _SLASHES.findall(path) if g != "\\\\" and len(g) < 6]


def _undoubled(path: str) -> bool:
    """One of them starts no JSON escape: the path was written without doubling its backslashes."""
    return any(g[1:] not in ("b", "f", "n", "r", "t", "/", '"') for g in _lone(path))


def _doubled(path: str) -> str:
    return _SLASHES.sub(lambda m: m.group() if m.group() == "\\\\" or len(m.group()) >= 6 else "\\" + m.group(), path)


class JsonArgs:
    """The JSON object of a call (`opening` "[": the list of the array form), read as the model writes it.  JSON goes through as it was written.  llama.cpp holds the model to JSON with a grammar;
    this server has none, so a slip that can only mean one thing is written as JSON and named in `repairs`:
      * a line end, a tab or another control character as it is in a string;
      * a backslash that starts no escape is doubled, with the others of the Windows path it stands in (in the `C:\\src\\notes` of an argument that is a path the `\\n` is no line end);
      * a comma before a closing bracket; Python's True, False and None;
      * half of a character (`\\ud83d` without the `\\ude00` that completes it) becomes `\\ufffd`, as in a file;
      * the brackets still open after a whole value, when the model ends its turn there or goes on to its next call.
    Anything else (a string the reply ends in, a quote inside a string, a word that is no value, a `\\n` that may be a line end or a piece of a path, or one beside line ends that are not escaped
    (_unsure), a `\\'` that may be a quote or a backslash and a quote) is `broken`, which says why: the call is not run."""

    def __init__(self, opening: str = "{"):
        self.done, self.broken = False, ""
        self.started = False            # the first key is being written: a call with arguments
        self.json: list[str] = []       # what is settled, as JSON
        self.raw: list[str] = []        # the same as the model wrote it
        self.size = 0
        self.repairs: list[str] = []
        self.tags = True                # may a [TOOL_CALLS] in the text be the tag?
        self._tail = ""                 # written, not decided yet
        self._due: list[str] = []       # the closing brackets still to come
        self._want = opening            # { or [ | key | key, | : | value | item | item, | next        (the comma: one was just read)
        self._comma = ""                # that comma and the space after it, held until what follows shows that it belongs there
        self._in_str = self._is_key = False
        self.tagged = False             # a real [TOOL_CALLS] stands in the last string: a quotation once that string is closed and the JSON goes on, else the next call
        self._key = ""                  # the last key (its end): does it name a path?
        self._last = ""                 # the last characters of the open string ("\0": its start)
        self._word = ""                 # what its last word holds: "n" an escaped line end or tab, "x" a backslash that started no escape, "u" a `\\` at its start, "p" one after a drive
        self._bad = self._esc = 0       # what all of it holds (_two_readings)
        self._ended = self._twice = False       # does it hold a line end as it is; a `\\`, a `\/` or a `\u` (_unsure)
        self._bare: set[str] = set()    # the control characters that stand as they are in the strings so far ...
        self._escs: set[str] = set()    # ... and the letters of those that are escaped

    @property
    def written(self) -> str:
        return "".join(self.raw) + self._tail

    @property
    def in_string(self) -> bool:
        return self._in_str and not (self.done or self.broken)

    def feed(self, text: str, final: bool = False) -> tuple[str, str]:
        """-> (the JSON that `text` settles, what is left of the text when the object is over).  `final`: the model ended its turn."""
        s, out, i = self._tail + text, [], 0
        self.size += len(text)
        while i < len(s) and not (self.done or self.broken):
            at = self._string(s, i, out, final) if self._in_str else self._between(s, i, out, final)
            if at < 0:
                break                                                # it depends on what comes next
            i = at
        if final and not (self.done or self.broken):
            if i == len(s) and self._want == "next" and not self._in_str and not self._holds_call(out):
                self._close_all(out)
            else:
                self.broken = "the reply ends inside its arguments"
        self.raw.append(s[:i])
        self._tail, rest = ("", s[i:]) if self.done or self.broken else (s[i:], "")
        piece = "".join(out)
        self.json.append(piece)
        return piece, rest

    def _fix(self, what: str) -> None:
        if what not in self.repairs:
            self.repairs.append(what)

    def _break(self, at: int, why: str = "its arguments are not JSON") -> int:
        self.broken = why
        return at

    def _shut(self, out: list, i: int) -> int:
        out.append(self._due.pop())
        self.done, self._want, self.tagged = not self._due, "next", False
        return i + 1

    def _holds_call(self, out: list) -> bool:
        """One of its strings holds a [TOOL_CALLS]: perhaps the next call, begun inside a string that was never closed."""
        return CALLS in "".join(self.json + out)

    def _close_all(self, out: list) -> None:
        out.append("".join(reversed(self._due)))
        self._due, self.done = [], True
        self._fix("a closing bracket left out")

    def _open_string(self, out: list, i: int, key: bool) -> int:
        out.append(self._comma + '"')
        self._comma, self._in_str, self._is_key, self._last, self._word = "", True, key, "\0", ""
        self._bad = self._esc = 0
        self._ended = self._twice = self.tagged = False
        if key:
            self._key = ""
        return i + 1

    def _unsure(self) -> bool:
        """A line end as it is and an escaped one (`x = 1`, a line end, `print('a\\nb')`): the second is one more line end, or the model copied a file and its backslashes are as they are too.  The
        same in one string for a `\\\\`, a `\\/` or a `\\u`.  Tabs as they are say less (a file whose line ends are escaped may have some): only `\\t`, `\\b` and `\\f` are in doubt beside them."""
        ends = "\n" in self._bare or "\r" in self._bare
        return bool(ends and self._escs or "\t" in self._bare and self._escs - {"n", "r"} or self._ended and self._twice)

    def _two_readings(self, bad: int = 0, esc: int = 0) -> bool:
        """The open string has a backslash that should have been doubled (`bad`; 2: a word follows it, as in `\\alpha` or `src\\app`), or an escape that may be one more of them (`esc`: a letter follows it, as
        in `\\theta`; 2: `\\b` and `\\f`, which are no text, or a piece of a path) -> does it have both now?  A line end beside a `\\d` or a repaired path stays a line end."""
        # (outside an argument that is a path, the `\\n` of `C:\\new` is one of them too: `C:\` and a line end)
        self._bad, self._esc = max(self._bad, bad), max(self._esc, esc)
        return min(self._bad, self._esc) > 0 and self._bad + self._esc > 2

    def _ends_with_bracket(self, out: list) -> bool:
        for chunk in reversed(out):
            s = chunk.rstrip()
            if s:
                return s[-1] == "]"
        for chunk in reversed(self.json):
            s = chunk.rstrip()
            if s:
                return s[-1] == "]"
        return False

    def _between(self, s: str, i: int, out: list, final: bool) -> int:
        """s[i] is outside the strings -> how far it is read, -1 when that depends on what comes next."""
        c, want = s[i], self._want
        gap = _GAP.match(s, i)
        if gap:
            if self._comma:
                self._comma += gap.group()
            else:
                out.append(gap.group())
            return gap.end()
        if want == "next":
            if c == ",":
                self._comma, self._want, self.tagged = c, "key," if self._due[-1] == "}" else "item,", False
                return i + 1
            if c == self._due[-1]:
                return self._shut(out, i)
            if (c == "}" and len(self._due) >= 2 and self._due[-1] == "]" and self._due[-2] == "}"
                    and not self._ends_with_bracket(out)):
                gap = _GAP.match(s, i + 1)
                k = gap.end() if gap else i + 1
                if len(self._due) == 2:
                    if k == len(s):
                        if not final:
                            return -1
                        if not self._holds_call(out):
                            out.append(self._due.pop())
                            self._fix("a list left open at the end of its object")
                            return self._shut(out, i)
                    elif self.tags and s.startswith((CALLS, THINK, THINK_END), k):
                        if not self._holds_call(out):
                            out.append(self._due.pop())
                            self._fix("a list left open at the end of its object")
                            return self._shut(out, i)
                    elif self.tags and not final and any(t.startswith(s[k:]) for t in (CALLS, THINK, THINK_END)):
                        return -1
                elif self._due[-3] == "]":
                    if k == len(s) and not final:
                        return -1
                    if k < len(s) and s[k] in ",]}":
                        out.append(self._due.pop())
                        self._fix("a list left open at the end of its object")
                        return self._shut(out, i)
            if self.tags and s.startswith(CALLS, i):                 # the next call: this one's brackets were left open
                if self._holds_call(out):
                    return self._break(i)
                self._close_all(out)
                return i
            return -1 if self.tags and not final and CALLS.startswith(s[i:]) else self._break(i)
        if want == ":" or not self._due:
            if c != want:
                return self._break(i)
            out.append(c)
            self.tagged = False
            if c != ":":
                self._due.append("}" if c == "{" else "]")
            self._want = {"{": "key", "[": "item", ":": "value"}[c]
            return i + 1
        if want != "value" and c == self._due[-1]:
            if self._comma:
                self._comma = ""
                self._fix("a comma before a closing bracket")
            return self._shut(out, i)
        if want in ("key", "key,"):
            if c != '"':
                return self._break(i)
            self.started = True
            return self._open_string(out, i, True)
        if c == '"':
            return self._open_string(out, i, False)
        if c == "[" and self.tags:                                    # a tag where a value is due opens no list: the call was cut there
            if s.startswith(TAGS, i):
                return self._break(i)
            if not final and any(t.startswith(s[i:]) for t in TAGS):
                return -1
        if c in "{[":
            if len(self._due) >= MAX_DEPTH:
                return self._break(i, "its arguments are nested too deep")
            out.append(self._comma + c)
            self._comma = ""
            self._due.append("}" if c == "{" else "]")
            self._want = "key" if c == "{" else "item"
            return i + 1
        m = _WORD.match(s, i)
        w = m.group() if m else ""
        if m and m.end() == len(s) and not final and len(w) < MAX_WORD_CHARS and (any(x.startswith(w) for x in _LITERALS) or _HALF_NUMBER.fullmatch(w)):
            return -1
        value = _LITERALS.get(w) or (w if len(w) < MAX_WORD_CHARS and _NUMBER.fullmatch(w) else None)
        if value is None or (m.end() == len(s) and not final):
            return self._break(i)
        if w[-1:].isdigit() and not w.lstrip("-").isdigit() and abs(float(w)) == float("inf"):
            return self._break(i, "a number in its arguments is too large")      # `1e400`: json.loads makes it an Infinity, which is no JSON
        if value != w:
            self._fix(f"{w} for {value}")
        out.append(self._comma + value)
        self._comma, self._want = "", "next"
        return m.end()

    def _string(self, s: str, i: int, out: list, final: bool) -> int:
        """The same inside a string."""
        m = _PLAIN.match(s, i)
        if m:
            t = m.group()
            out.append(t)
            self._last = t[-3:] if len(t) > 2 else (self._last + t)[-3:]
            if self._word and _WORD_ENDS.search(t):
                self._word = ""
            if self._is_key:
                self._key = (self._key + t)[-24:]
            return m.end()
        c = s[i]
        if c == '"':
            if self.tagged and _CALL_OPENS.search(self._last):
                return self._break(i)                                # this quote is the next call's
            out.append(c)
            self._in_str, self._want = False, ":" if self._is_key else "next"
            return i + 1
        if c != "\\":
            self._bare.add(c)
            self._ended = self._ended or c in "\r\n"
            if self._unsure():
                return self._break(i, _TWO_READINGS)
            out.append(_SPELLED.get(c) or "\\u%04x" % ord(c))
            self._last, self._word = " ", ""
            self._fix("a raw control character in a string")
            return i + 1
        if i + 1 == len(s):
            return self._break(i, "the reply ends inside its arguments") if final else -1
        if self._last[-1:] == ":" and s[i + 1] != "\\" and _DRIVE.search(self._last):
            at = self._path(s, i, out, final)
            if at is not None:
                return at
        m = _ESCAPE.match(s, i)
        if m:
            e, end = m.group(), m.end()
            if _HALF_CHAR.match(e):
                if not final and _MORE_CHAR.fullmatch(s, i):
                    return -1                                        # is its other half coming?
                m = _WHOLE_CHAR.match(s, i)
                if not m:                                            # (left there, no client could write it to a file and no server could send it)
                    self._fix("half of a character")
                e, end = (m.group(), m.end()) if m else (r"\ufffd", end)
            elif e[1] in "bfnrt":
                if end == len(s) and not final:
                    return -1                                        # is it followed by a letter?
                self._escs.add(e[1])
                if self._word == "x" or self._unsure() or self._two_readings(esc=2 if e[1] in "bf" else int(s[end:end + 1].isalpha())):
                    return self._break(i, _TWO_READINGS)             # `\d\n`, `\alpha + \theta`: a line end or a tab, or one more backslash that should have been doubled
                self._word = "n"
            elif e[1] == '"':
                self._word = ""
            elif e[1] == "\\" and self._word in ("", "u"):
                if _UNQUOTED_DRIVE.search(self._last):
                    if end == len(s) and not final:
                        return -1
                    if s[end:end + 1] in tuple("bfnrt") and not _PATH_KEY.search(self._key) and self._two_readings(esc=2):
                        return self._break(i, _TWO_READINGS)         # `C:\\nsrc\main`: a folder, or `C:\` and a line end
                    self._word = "p"
                elif self._word or self._last[-1:] not in _WORD_STARTS:
                    self._word = "" if self._last == "\\" else self._word         # (`\\\\server`: a network path written as it should be)
                else:
                    self._word = "u"
            if e[1] in "\\/u" and self._word != "p":                 # (a path that is not in the quotes of a piece of code has single backslashes)
                self._twice = True
                if self._unsure():
                    return self._break(i, _TWO_READINGS)
            out.append(e)
            self._last = " " if e[1] in "bfnrt" else '"' if e[1] == '"' else "\\"
            return end
        if not final and _HALF_ESCAPE.fullmatch(s, i):
            return -1
        if self._word in ("n", "u") or s[i + 1] in "'`":             # `\n\d`; `\\server\share`, where all the backslashes may lack; `it\'s`: another language's escape of a quote, or a backslash of the text
            return self._break(i, _TWO_READINGS)
        if i + 2 == len(s) and not final:
            return -1                                                # does a word follow it, or one letter?
        if self._two_readings(bad=2 if s[i + 1:i + 3].isalpha() and i + 2 < len(s) else 1):
            return self._break(i, _TWO_READINGS)
        out.append("\\\\")
        self._last, self._word = "\\", "x"
        self._fix("a backslash that starts no escape")
        return i + 1

    def _path(self, s: str, i: int, out: list, final: bool) -> int | None:
        """s[i] is a single backslash after a drive letter -> how far the path is read, -1 to wait for its end, None: no path after all."""
        whole = None
        if self._last[0] == "\0":                                    # the string starts with the drive: is it one path, to its end?
            e = _ONE_PATH.match(s, i).end()
            if e == len(s) and not final:
                return -1
            t = s[i:e]
            if s[e:e + 1] == '"':
                whole = t
                if (len(t) - len(t.rstrip("\\"))) % 2:               # `C:\src\"`: the path's last backslash before the closing quote, or an escaped quote
                    gap = _GAP.match(s, e + 1)
                    k = gap.end() if gap else e + 1
                    if k == len(s) and not final and _undoubled(t[:-1]):
                        return -1
                    whole = t if _undoubled(t[:-1]) and (k == len(s) or s[k] in ",}]") else None
                if whole and _undoubled(whole) and not _NAMES.fullmatch(whole):
                    whole = None
        if whole is None:
            m = _PATH_WORD.match(s, i)
            if not m:
                return None
            e = m.end()
            if not final and (e == len(s) or (s[e] == "\\" and e + 1 == len(s))):
                return -1
            t = m.group()
        bare = _undoubled(t)
        if bare:                                                     # `cd C:\src\new`, `C:\src\a\nThe folder`: a folder, or a line end?  In an argument that is a path, a folder
            line = _LINE_AFTER_PATH if whole is not None and _PATH_KEY.search(self._key) else _LINE_IN_PATH
            if line.search(t) or self._two_readings(bad=1):
                return self._break(i, _TWO_READINGS)
        elif _lone(t):
            self._escs.update(g[1] for g in _lone(t) if g[1] in "bfnrt")
            if self._unsure() or self._two_readings(esc=2):
                return self._break(i, _TWO_READINGS)
        out.append(_doubled(t) if bare else t)
        if bare:
            self._fix("the backslashes of a Windows path")
        self._last, self._word = "\\", "x" if bare else "n" if _lone(t) else ""
        return e


# ---- a real tag in the answer: the tag it is, or a word of the text? ----

_TICKS = re.compile("`+")
_OPENS = re.compile(r"(?:^|[\s(\[{=,:])(?:'|[*_]{1,3})$|[“‘«‹(\[{<=][^\S\n]?$|\|[^\S\n]$")      # right before it: an opening quote or bracket, a bold word, a table's cell
_IN_SENTENCE = re.compile(r"(?:[^\s.!?:;…]|(?:^|\s)\d{1,3}\.)[^\S\n]+$")                                       # ... a word, a bullet or a list's number, and a space


class NemochonkDialect:
    """Stateful: one per reply."""

    def __init__(self, *, max_args_chars: int = MAX_ARGS_CHARS, stream_args: bool = False, declared=None, known=None):
        self.state = "text"          # text | think | name | args | json | array
        self.buf = ""
        self.name = ""
        self.calls = 0
        self._cut = False            # the reply was cut off (max_tokens, cancel): the model did not end it
        self.max_args_chars = max_args_chars
        self.stream_args = stream_args
        self.declared = declared     # name -> is it a tool of the request?  Only such a call may open inside the thinking (None: none may)
        self.known = known           # name -> may a call of it be run at all?  (None: any name)
        self.undeclared: list[str] = []   # the names of the calls that stayed text because `known` said no
        self.broken: list[str] = []       # "name: why" of the calls that stayed text because they could not be read
        self.cut = ""                     # the call that max tokens cut
        self.unread_chars = 0             # how much of the answer is the text of that one and of the broken ones
        self.repairs: list[str] = []      # what was repaired in the arguments of the calls that ran
        self.draft = False                # the open call began inside the thinking: until it is whole, it may be no more than a draft of one
        self.drafted = 0                  # the tokens of those that were only that, after their [TOOL_CALLS]
        self._todo: collections.deque = collections.deque()      # the pieces still to read: (text, plain)
        self._plain: bool | None = None   # the piece being read: ordinary letters (True), one of the model's own tags (False), nobody says (None)
        self._exact = False          # the stream does say it
        self._fed = self._draft_at = 0    # the tokens so far, and at the start of the open draft
        self._ended = False          # the model ended its turn itself
        self._start = True           # a [THINK] here opens the thinking: nothing is written yet, or a call just ended
        self._lead = False           # a [/THINK] was just read: the white space before the answer is dropped
        self._thinking = False       # a [THINK] was read, and its [/THINK] not yet
        self._back = False           # ... and a call just ran from there: the thinking may be over, or go on
        self._after: list[list[str]] = []       # what was written after each such call, held until its [/THINK] or the end of the reply says which
        self._tail = ""              # the end of the answer so far (since the last call)
        self._fenced = False         # ... is inside a ``` block
        self._named = False          # a [THINK] was a word of the answer: so is the [/THINK] that follows it
        self._call_text = ""         # what the open call has consumed so far, as written (returned as text when it turns out to be no call)
        self._args: JsonArgs | None = None       # the open call's arguments (or the list of the array form)
        self._unknown = False        # it calls no tool of the request: it is text, but a tag inside its arguments is no tag either
        self._announced = False      # ... and whether call_open went out for it (stream_args)
        self._doubt: tuple[str, list] | None = None     # a real [TOOL_CALLS] stands in the open string of its arguments: (its text before that tag, the pieces from it on)
        self._replays = 0
        self._open = 0               # the brackets still open in a call that could not be read: the answer is its text up to the last of them

    # ------------------------------------------------------------------ the stream
    @property
    def in_think(self) -> bool:
        return self.state == "think" and not self._back

    def feed_channels(self, text: str = "", final: bool = False, reason=None, plain: bool | None = None) -> list[tuple[str, str]]:
        """`reason`: how the turn ended (None, "stop": by the model itself).  `plain`: `text` is one token, of ordinary letters (True) or one of the model's own tags (False); None: nobody says, and any
        tag in it counts."""
        out: list[tuple[str, str]] = []
        self._fed += 1
        if text:
            self._exact = plain is not None
            tag = next((t for t in TAGS if text.endswith(t)), "") if plain is False else ""
            if tag and tag != text:                                   # (the bytes of a character this token left unfinished come out with it)
                self._todo.append((text[:-len(tag)], True))
            self._todo.append((tag, False) if tag else (text, plain or None))
        while self._todo or final and reason in (None, "stop") and self._doubt:
            if not self._todo:
                self._again(out)                                      # the reply ends in a string that holds a [TOOL_CALLS]
                continue
            piece, self._plain = self._todo.popleft()
            if self._doubt:
                self._doubt[1].append((piece, self._plain))
            self.buf += piece
            while self._step(out, False):
                pass
        if final:
            self._plain, self._ended = self._exact or None, reason in (None, "stop")
            if reason == "length" and not self._unknown and (self.state in ("args", "json", "array") or self.state == "name" and not self.draft):    # (the thinking may only name the tag)
                self.cut = self.shown()
            while self._step(out, True):
                pass
            self._flush(out)
        return [(k, t) for k, t in out if t]

    def feed(self, text: str = "", final: bool = False) -> str:
        """The stream as one text for tests and the Monitor: reasoning between <think>..</think> (a view only; serve uses feed_channels)."""
        parts, open_ = [], False
        for kind, chunk in self.feed_channels(text, final=final):
            if kind == "reasoning" and not open_:
                parts.append("<think>")
                open_ = True
            elif kind != "reasoning" and open_:
                parts.append("</think>")
                open_ = False
            parts.append(chunk)
        if open_ and not self.in_think:
            parts.append("</think>")
        return "".join(parts)

    def drop_draft(self) -> list[tuple[str, str]]:
        """The server ends the thinking: the call begun in it that is still open was a draft."""
        out: list[tuple[str, str]] = []
        if self.draft:
            self._call_text += (self._args.written if self._args else "") + self.buf
            self.buf = ""
            self._abort(out)
        return out

    def _find(self, tags) -> tuple[int, str | None]:
        """The first of `tags` in the buffer.  A real tag ends it: the same letters before it are a quotation."""
        if self._plain is None:
            return _earliest(self.buf, tags)
        tag = next((t for t in tags if self.buf.endswith(t)), None)
        return (len(self.buf) - len(tag), tag) if tag else (-1, None)

    def _hold_or_pass(self, tags, kind: str, out: list, final: bool) -> bool:
        """No tag in the buffer: pass the text on, except a partial tag at its end; True when something moved (never loops)."""
        hold = -1 if final or not tags else _partial_at(self.buf, tags)
        end = len(self.buf) if hold < 0 else hold
        if end:
            self._say(out, kind, self.buf[:end])
            self.buf = self.buf[end:]
        return False

    def _say(self, out: list, kind: str, text: str) -> None:
        if kind == "reasoning" and self._after:
            self._after[-1].append(text)
            return
        out.append((kind, text))
        if kind != "content" or not text:
            return
        self._start = self._lead = False
        for m in _TICKS.finditer(text):                               # ``` opens and closes a block, however the stream cuts it
            before = 0 if m.start() else len(self._tail) - len(self._tail.rstrip("`"))
            self._fenced ^= before < 3 <= before + len(m.group())
        self._tail = (self._tail + text)[-400:]
        if self._open:
            n = 0
            for n, c in enumerate(text, 1):
                self._open += (c in "{[") - (c in "}]")
                if not self._open:
                    break
            self.unread_chars += n

    def _settle(self, out: list, kind: str) -> None:
        """What was written after the calls run from the thinking is `kind`."""
        after, self._after = self._after, []
        for pieces in after:
            self._say(out, kind, "".join(pieces).lstrip("\n") if kind == "content" else "".join(pieces))

    def _step(self, out: list, final: bool) -> bool:
        return getattr(self, "_step_" + self.state)(out, final)

    def _think(self) -> None:
        self.state, self._thinking, self._start, self._open = "think", True, False, 0

    def _step_think(self, out: list, final: bool) -> bool:
        tags = () if self._plain else (THINK_END,) if self.declared is None else (THINK_END, CALLS)
        if self._back:                                                # a call ran from here
            head = self.buf.lstrip()
            if not head or not final and self._plain is None and any(t.startswith(head) and t != head for t in (*tags, THINK)):
                self.buf = "" if final else self.buf
                return False                                          # blanks, half of a tag: wait for the rest
            self._back = False
            tag = None if self._plain else next((t for t in (*tags, THINK) if head.startswith(t)), None)
            if tag:
                self.buf = head
            if tag in (THINK, CALLS):
                self.buf = head[len(tag):]
                if tag == CALLS:
                    self._open_call()                                 # the next call beside it: no draft
                else:
                    self._settle(out, "reasoning")
                return True
        i, tag = self._find(tags)
        if tag is None:
            return self._hold_or_pass(tags, "reasoning", out, final)
        if i:
            self._say(out, "reasoning", self.buf[:i])
        self.buf = self.buf[i + len(tag):]
        if tag == THINK_END:
            self._settle(out, "reasoning")
            self.state, self._thinking, self._lead = "text", False, not self._tail
        else:
            self._open_call(draft=True)
        return True

    def _step_text(self, out: list, final: bool) -> bool:
        """The answer: text, up to the `[TOOL_CALLS]` of a call."""
        tags = (CALLS,) if self._plain is None else () if self._plain else (CALLS, THINK, THINK_END)
        if self._lead:
            self.buf = self.buf.lstrip()
        if self._start or self._lead:                                 # nothing of the answer is written yet
            head, first = self.buf.lstrip(), (*tags, THINK) if self._start and self._plain is None else tags
            if not head:
                self.buf = "" if final else self.buf
                return False
            if head.startswith(first):
                self.buf = head
                if head.startswith(THINK):
                    self.buf = head[len(THINK):]
                    self._think()
                    return True
            elif not final and self._plain is None and any(t.startswith(head) for t in first):
                return False                                          # half of a tag: wait for the rest
        i, tag = self._find(tags)
        if tag in (THINK, THINK_END) and self._word_of_the_text(tag):
            tag, tags = None, ()
        if tag is None:
            return self._hold_or_pass(tags, "content", out, final)
        if i:
            self._say(out, "content", self.buf[:i])
        if tag == CALLS and self._open and self._tail.rpartition("\n")[2].count('"') % 2:
            self._say(out, "content", tag)
            self.buf = self.buf[i + len(tag):]
            return True
        self.buf = self.buf[i + len(tag):]
        if tag == CALLS:
            self._open_call()
        elif tag == THINK:
            self._think()
        else:                                                         # the thinking is over already (the server closed it, or the model closes it twice)
            self._start, self._lead = False, self._start or self._lead
        return True

    def _word_of_the_text(self, tag: str) -> bool:
        """A real [THINK] or [/THINK] in the answer.  The model quotes its tags in letters, so it is the tag, except where only a word can stand: in code, in quotes, `[THINK]` inside a sentence (the rest
        of the answer would go to the reasoning)."""
        line = self._tail.rpartition("\n")[2]
        word = bool(tag == THINK_END and self._named or self._fenced or line.count("`") % 2 or line.count('"') % 2 or _OPENS.search(line) or tag == THINK and _IN_SENTENCE.search(line))
        self._named = word and tag == THINK
        return word

    # ------------------------------------------------------------------ a call
    def _open_call(self, draft: bool = False) -> None:
        self.state, self.name, self._call_text, self.draft, self._draft_at, self._open = "name", "", CALLS, draft, self._fed, 0

    def _close(self, call: bool = True) -> None:
        """The open call is over.  The thinking it was written in may go on after it; when it was no call (`call` False), it does."""
        if call:
            self._tail, self._fenced, self._named = "", False, False
        if call and self._thinking:
            self.state, self._back = "think", True
            self._after.append([])
        elif call:
            self.state, self._start, self._lead = "text", True, False
        else:
            self.state, self._thinking = "think" if self.draft else "text", self.draft
        self.name, self._call_text, self.draft, self._args, self._unknown, self._announced, self._doubt = "", "", False, None, False, False, None

    def shown(self) -> str:
        """The open call's name, for the log."""
        name = self.name.strip()
        return name if _NAME.fullmatch(name) else "(no name)"

    def _abort(self, out: list, why: str = "") -> None:
        """What the call consumed so far was no call: it is text as it was written, or reasoning when it was a draft.  `why`: it was one that cannot be read."""
        why = "" if self._unknown else why
        if why:
            self.broken.append(f"{self.shown()}: {why}")
        text, draft, due = self._call_text, self.draft, len(self._args._due) if self._args else 0
        self._close(call=False)
        if not draft:
            self._settle(out, "content")
            self._say(out, "content", text)
            if why or self.cut:
                self.unread_chars, self._open = self.unread_chars + len(text), due
            return
        self.drafted += self._fed - self._draft_at
        thought, end, text = (text, "", "") if self._exact else text.partition(THINK_END)
        self._say(out, "reasoning", thought)
        if end:                                                       # nobody says which tags are real: the first [/THINK] it ran over ended the thinking
            self._settle(out, "reasoning")
            self.state, self._thinking, self._lead = "text", False, True
            self._say(out, "content", text.lstrip())

    def _again(self, out: list) -> None:
        """The string that holds a real [TOOL_CALLS] was never closed, so that tag opened the next call: the first one cannot be read, and the reply is read again from the tag."""
        self._call_text, pieces = self._doubt
        self._replays += 1
        self.buf, self._args = "", None
        self._todo.extendleft(reversed(pieces))
        self._abort(out, "its next call begins inside its arguments")

    def _step_name(self, out: list, final: bool) -> bool:
        stripped = self.buf.lstrip()
        if not self.name.strip() and stripped.startswith("["):        # the array form: [TOOL_CALLS][{"name": ..., "arguments": ...}]
            if _ARRAY_OPEN.match(stripped):
                self._call_text += self.buf[:len(self.buf) - len(stripped)]
                self.buf, self.state, self._args = stripped, "array", JsonArgs("[")
                return True
            if (stripped == "[" or _ARRAY_WAIT.fullmatch(stripped)) and not final:
                return False                                           # could still become either: wait for the next character
        no_args = "" if self.draft else "no [ARGS] after its name"     # (the thinking may only name the tag)
        i, tag = _earliest(self.buf, _NAME_STOPS)                      # (its [ARGS] may be spelled out)
        if tag is None:
            if len(self.name) + len(self.buf) > MAX_NAME_CHARS or final:   # no name, or the reply ends in it: text
                self._call_text += self.buf
                self.name += self.buf
                self.buf = ""
                self._abort(out, no_args if self._ended or not final else "")   # (cut by max tokens: the turn's own finish says so)
                return False
            hold = _partial_at(self.buf, _NAME_STOPS)
            end = len(self.buf) if hold < 0 else hold
            self.name += self.buf[:end]
            self._call_text += self.buf[:end]
            self.buf = self.buf[end:]
            return False
        self.name += self.buf[:i]
        self._call_text += self.buf[:i]
        self.buf = self.buf[i + len(tag):]
        if tag == ARGS:
            self._call_text += tag
            name = self.name.strip()
            if self.draft and not self.declared(name):
                self._abort(out)
            elif not name or len(self.name) > MAX_NAME_CHARS or any(c in name for c in "<>\n"):
                self._abort(out, "no tool name before its [ARGS]")
            else:
                if self.known is not None and not self.known(name):
                    self.undeclared.append(name)
                    self._unknown = True
                self.state = "args"
            return True
        # another structural tag before [ARGS]: the call never got its arguments, so it is not run; the text stays as it was written, the tag is read again
        self.buf = tag + self.buf
        self._abort(out, no_args)
        return True

    def _step_args(self, out: list, final: bool) -> bool:
        """What follows [ARGS]: a JSON object, nothing (a call with no arguments), or something else (the call is text)."""
        stripped = self.buf.lstrip()
        gap = self.buf[:len(self.buf) - len(stripped)]
        if stripped.startswith("{"):
            self._call_text += gap
            self.buf, self.state, self._args = stripped, "json", JsonArgs()
            return True
        tags = () if self._plain else (CALLS, THINK, THINK_END)
        tag = next((t for t in tags if stripped.startswith(t)), None)
        if not (tag or final) and (not stripped and len(gap) <= MAX_GAP_CHARS or stripped and any(t.startswith(stripped) for t in tags)):
            return False                                             # it may still come
        self._call_text += gap
        self.buf = stripped
        named = self.draft and tag == THINK_END                      # the thinking ends on the name of a call
        if (tag and not named or self._ended and not stripped) and not self._unknown:     # followed by the next tag, or by nothing: a call with no arguments
            self._emit(out, self.name, "{}")
            self._close()
        else:                                                        # it is text, and so is whatever follows (cut by max tokens: the turn's own finish says so)
            self._abort(out, "" if named or final and not stripped else "no JSON after its [ARGS]")
        return True

    def _read(self, out: list) -> str | None:
        """The arguments take the buffer -> the JSON it settles (None: the thinking ended, and the call with it).  Where the stream says which tags are real, one of them in a string is a quotation only if
        that string is closed: a [/THINK] ends the draft it stands in, a [TOOL_CALLS] waits (_doubt)."""
        a = self._args
        if self._plain is False and self.buf == THINK_END and self._thinking:
            self._call_text += a.written
            self._abort(out, "" if self.draft else "the thinking ends inside its arguments")
            return None
        if self._plain is False and self.buf == CALLS and a.in_string:
            if not self._doubt and self._replays < MAX_REPLAYS:
                self._doubt = (self._call_text + a.written, [(CALLS, False)])
            a.tagged = bool(self._doubt)
        a.tags = not self._plain
        text, self.buf = a.feed(self.buf, final=self._ended)
        if not a.tagged:
            self._doubt = None
        return text

    def _step_json(self, out: list, final: bool) -> bool:
        """The arguments themselves.  stream_args (#10532): the call is announced at `[ARGS]{"...` and its arguments go out as they are settled; but a client can take back nothing of what it was sent, and
        one that closes a cut JSON by itself would run it.  So where the stream says which tags are real (every reply of the server), a call is announced once it is whole: the same calls streamed or
        not."""
        a, name = self._args, self.name.strip()
        text = self._read(out)
        if text is None:
            return True
        if (a.done or a.started) and (self._announced or self.stream_args and not (self._exact or self.draft or self._unknown)):
            if not self._announced:
                self._announced, text = True, "".join(a.json)
                out.append(("call_open", name))
            out.append(("call_args", text))
        if a.done and not self._unknown:
            self.repairs += [f"{name}: {x}" for x in a.repairs]
            args = "".join(a.json)
            if self.stream_args:
                out += [("call_open", name), ("call_args", args)] if not self._announced else []
                out.append(("call_done", (name, args)))
                self.calls += 1
            else:
                self._emit(out, name, args)
            self._close()
            return True
        if self._doubt and a.broken:
            self._again(out)
            return True
        why = a.broken or (a.size > self.max_args_chars and "its arguments are too long") or ""
        if not (a.done or why or final):
            return False
        self._call_text += a.written
        announced = self._announced
        if announced:
            out.append(("call_abort", self._call_text))               # it was announced: it stays unfinished (#211)
        if why or not announced:
            self._abort(out, why)
        else:
            self._close(call=False)                                   # cut by max tokens: the turn's own finish says so
        return True

    def _emit(self, out: list, name: str, args_json: str) -> None:
        out.append(("content", WholeCall(name, args_json)))
        self.calls += 1

    def _step_array(self, out: list, final: bool) -> bool:
        a = self._args
        if self._read(out) is None:
            return True
        if self._doubt and a.broken:
            self._again(out)
            return True
        why = a.broken or (a.size > self.max_args_chars and "its arguments are too long")
        if not (a.done or why or final):
            return False
        items = json.loads("".join(a.json)) if a.done else None
        if not items or not all(isinstance(x, dict) and isinstance(x.get("name"), str) and all(isinstance(x.get(k, {}), (dict, str)) for k in _ARG_KEYS) for x in items) or (
                self.draft and not all(self.declared(x["name"].strip()) for x in items)):
            self._call_text += a.written
            self._abort(out, "" if self.draft else why or a.done and "no list of calls" or "")
            return True
        self.repairs += [f"{items[0]['name'].strip()}: {r}" for r in a.repairs]
        for x in items:
            name, inner, given, why = x["name"].strip(), JsonArgs(), [k for k in _ARG_KEYS if x.get(k)], ""
            args = x[given[0]] if given else {}
            if isinstance(args, str):                                 # an object written in a string: read like the others
                _, rest = inner.feed(args, final=True)
                args = json.loads("".join(inner.json)) if inner.done and not rest.strip() else None
            if len(given) > 1 or set(x) - {"name", "id", "type", *_ARG_KEYS}:
                why = "it holds more than its name and its arguments"       # (arguments beside them would be lost: it ran without them)
            elif not isinstance(args, dict):
                why = "its arguments are not JSON"
            known = self.known is None or self.known(name)
            if why or not known:                                      # this one is no call: text, in the same form
                text = CALLS + json.dumps([x], ensure_ascii=False)
                self._say(out, "reasoning" if self.draft else "content", text)
                if known:
                    self.broken.append(f"{name}: {why}")
                    self.unread_chars += 0 if self.draft else len(text)
                else:
                    self.undeclared.append(name)
                continue
            self.repairs += [f"{name}: {r}" for r in inner.repairs] + ([f"{name}: parameters for arguments"] if given == ["parameters"] else [])
            self._emit(out, name, json.dumps(args, ensure_ascii=False))
        self._close()
        return True

    def _flush(self, out: list) -> None:
        """The reply ended: what is held goes out as what it is.  An open call has been settled by _step with final=True; text and thinking pass."""
        if self.buf:
            self._say(out, "reasoning" if self.state == "think" else "content", self.buf)
            self.buf = ""
        self._settle(out, "content")
        self.state = "text" if self.state != "think" else "think"


# ---- the names PR #10138's dialect had (so a merge of that PR keeps working): this module replaces it ----

THINK_OPEN, THINK_CLOSE = THINK, THINK_END
TOOL_CALLS_TAG, ARGS_TAG = CALLS, ARGS
#: client reasoning words -> the template's levels (None: no [MODEL_SETTINGS] block); the same table as strata_control/nemochonk_family.REASONING_ALIASES
EFFORT = {"none": None, "off": None, "minimal": "low", "disabled": None, "false": None, "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max", "maximum": "max"}
_CODEC = None


def render_v15_prompt(messages: list[dict], tools: list[dict] | None = None, reasoning_effort: str | None = "high", json_schema: dict | None = None) -> str:
    """Messages -> the Tekken v15 prompt text, by the pack's own chat template (data/nemochonk-chat_template.jinja) through serve's ChatTemplate: the same text serve renders.
    `reasoning_effort` low / high / max / none; `json_schema`: the response schema for `[MODEL_SETTINGS]`."""
    global _CODEC
    if _CODEC is None:
        from pathlib import Path
        from serve.frontend import ChatTemplate
        _CODEC = ChatTemplate(Path(__file__).resolve().parents[1] / "data" / "nemochonk-chat_template.jinja")
    return _CODEC.render(messages, tools=tools, reasoning_effort=reasoning_effort if reasoning_effort is not None else "none", json_schema=json_schema)


def translate(text: str) -> str:
    """The whole text at once (tests, the Monitor's views)."""
    return NemochonkDialect().feed(text, final=True)


def force_text(force):
    """forced_call's opening of the call the reply must make (Qwen's spelling) in Nemochonk's: `<tool_call>\\n<function=NAME>\\n` -> `[TOOL_CALLS]NAME[ARGS]`."""
    if not isinstance(force, str):
        return force
    import re
    m = re.fullmatch(r"<tool_call>\n(?:<function=([^>\n]+)>\n)?", force)
    if not m:
        return force
    return CALLS + ((m.group(1) + ARGS) if m.group(1) else "")


# ---- reasoning effort and the template's variables ----

_OFF = frozenset({"none", "off", "no_think", "disabled", "false", "0", "no"})
_DEFAULT = "high"


def set_default(word) -> None:
    """The run config's reasoning default: low / high / max / none (anything unknown is high)."""
    global _DEFAULT
    from strata_control import nemochonk_family as fam
    w = str(word if word is not None else fam.DEFAULT_REASONING).strip().lower()
    _DEFAULT = w if w in _OFF or w in fam.REASONING_ALIASES else fam.DEFAULT_REASONING


def default_effort() -> str:
    return _DEFAULT


def effort_of(kwargs: dict | None) -> str | None:
    """The level a render with these kwargs asks for: "low" / "high" / "max", or None for none (no [MODEL_SETTINGS] block).  `enable_thinking: false` is none; `reasoning_effort` / `thinking_mode`
    name a level; else the config's default."""
    from strata_control import nemochonk_family as fam
    kwargs = kwargs or {}
    en = kwargs.get("enable_thinking")
    if en is False or (en is not None and not isinstance(en, bool) and str(en).strip().lower() in _OFF):
        return None
    for key in ("reasoning_effort", "thinking_mode"):
        value = kwargs.get(key)
        if value is None or value == "":
            continue
        return fam.reasoning_level(value)
    return fam.reasoning_level(_DEFAULT)


#: reasoning "none": the template leaves the [MODEL_SETTINGS] block out (tekken.json: `accepts_none`), and this prefill closes an empty thinking block right after the last turn, so the reply starts on
#: the answer or the call (the integration pack's guide, 04 section 2.2).  NOT yet checked against the real model: the first real chat decides (set False for the template alone).
NONE_PREFILL = True


def finish_prompt(text: str, messages, kwargs: dict, add_generation_prompt: bool = True) -> str:
    """The rendered prompt, plus the empty thinking block when the reasoning is none and the reply is next (the last message is not an assistant's).  A LAST assistant message that makes no
    tool call is a prefill (the reply goes on from its text): mistral_common writes it without `</s>` (`continue_final_message`), so the end token the template put there is taken off."""
    last = messages[-1] if messages and isinstance(messages[-1], dict) else None
    if add_generation_prompt and last is not None and last.get("role") == "assistant" and not last.get("tool_calls") and text.endswith("</s>"):
        return text[:-len("</s>")]
    if (NONE_PREFILL and add_generation_prompt and kwargs.get("reasoning_effort") is None
            and messages and isinstance(messages[-1], dict) and messages[-1].get("role") != "assistant"):
        return text + THINK + THINK_END
    return text


def wants_thinking(kwargs: dict | None) -> bool:
    return effort_of(kwargs) is not None


# ---- tools and the response schema, in the form mistral_common's Tekken v15 writes (checked against 1.13.1: tests/data/nemochonk/mistral_common_render2.json) ----

#: the SHA-256 of the pack's own chat_template.jinja (LF text): the template this module knows how to extend.  Another template is used as it is: no tool rewrite, no native json_schema.
PINNED_TEMPLATE_SHA256 = "e4e23e1b23855c04f60e1b70371cf91e6d1f925e7e720b816a5df4ec5bcbf093"
_SETTINGS_OLD = ("{%- if ns.reasoning_effort is not none -%}\n"
                 "    {{- '[MODEL_SETTINGS]{\"reasoning_effort\": \"' + ns.reasoning_effort + '\"}[/MODEL_SETTINGS]' -}}\n"
                 "{%- endif -%}")
_SETTINGS_NEW = ("{%- if model_settings is defined and model_settings is not none -%}\n"
                 "    {{- '[MODEL_SETTINGS]' + model_settings + '[/MODEL_SETTINGS]' -}}\n"
                 "{%- elif ns.reasoning_effort is not none -%}\n"
                 "    {{- '[MODEL_SETTINGS]{\"reasoning_effort\": \"' + ns.reasoning_effort + '\"}[/MODEL_SETTINGS]' -}}\n"
                 "{%- endif -%}")
_TOOL_OLD = ("    {%- elif msg[\"role\"] == \"tool\" -%}\n"
             "        {{- \"[TOOL_RESULTS]\" -}}\n"
             "        {%- if msg[\"content\"] is string -%}\n"
             "            {{- msg[\"content\"] -}}\n"
             "        {%- else -%}\n"
             "            {{- msg[\"content\"] | tojson -}}\n"
             "        {%- endif -%}\n"
             "        {{- \"[/TOOL_RESULTS]\" -}}")
_TOOL_NEW = ("    {%- elif msg[\"role\"] == \"tool\" -%}\n"
             "        {{- \"[TOOL_RESULTS]\" -}}\n"
             "        {%- if msg[\"content\"] is string -%}\n"
             "            {{- msg[\"content\"] -}}\n"
             "        {%- elif msg[\"content\"] is iterable and msg[\"content\"] is not mapping -%}\n"
             "            {%- set has_img = namespace(v=false) -%}\n"
             "            {%- for part in msg[\"content\"] -%}\n"
             "                {%- if part is mapping and part.get(\"type\") in (\"image\", \"image_url\", \"input_image\") -%}\n"
             "                    {%- set has_img.v = true -%}\n"
             "                {%- endif -%}\n"
             "            {%- endfor -%}\n"
             "            {%- if has_img.v -%}\n"
             "                {%- for part in msg[\"content\"] -%}\n"
             "                    {%- if part is mapping and part.get(\"type\") in (\"text\", \"input_text\") -%}\n"
             "                        {{- part.get(\"text\", \"\") -}}\n"
             "                    {%- elif part is mapping and part.get(\"type\") in (\"image\", \"image_url\", \"input_image\") -%}\n"
             "                        {{- \"[IMG]\" -}}\n"
             "                    {%- endif -%}\n"
             "                {%- endfor -%}\n"
             "            {%- else -%}\n"
             "                {{- msg[\"content\"] | tojson -}}\n"
             "            {%- endif -%}\n"
             "        {%- else -%}\n"
             "            {{- msg[\"content\"] | tojson -}}\n"
             "        {%- endif -%}\n"
             "        {{- \"[/TOOL_RESULTS]\" -}}")
#: what `response_format: {"type": "json_object"}` puts in the settings (mistral_common's own constant)
JSON_OBJECT_SCHEMA = {"anyOf": [{"type": "object"}, {"type": "array"}]}


#: the SHA-256 of the chat template inside the Contour C2-Lite GGUF (llama.cpp's mistralai-NemoChonk.jinja, LF text).  It is used as it is, as llama.cpp does: it merges consecutive turns, writes
#: the settings and the response schema, and leaves a system message where the client put it, all by itself.
GGUF_TEMPLATE_SHA256 = "4cd6d842cba2a13e460a2049cc8ced4a0dfcae4daf37648e20240170dc368986"


def is_gguf_template(source: str) -> bool:
    import hashlib
    return hashlib.sha256(str(source or "").replace("\r\n", "\n").encode("utf-8")).hexdigest() == GGUF_TEMPLATE_SHA256


def gguf_tools(tools) -> list | None:
    """Tools in the form that template reads (`tool.function`, which serve unwraps for the Qwen templates).  Unlike canonical_tools, a tool with no `parameters` keeps `{}`, as in llama.cpp."""
    if not tools:
        return tools
    fns = [t["function"] if isinstance(t.get("function"), dict) else t for t in tools]
    return [{"type": "function", "function": {"name": f.get("name", ""), "description": f.get("description") or "", "parameters": f.get("parameters") or {}}} for f in fns]


def pinned_template(source: str) -> str | None:
    """The pack's template extended to accept `model_settings` and render `[IMG]` placeholders for images inside tool
    results (#10650), or None when `source` is not the pinned template. Text-only tool results render unchanged."""
    import hashlib
    text = str(source or "").replace("\r\n", "\n")
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != PINNED_TEMPLATE_SHA256 or text.count(_SETTINGS_OLD) != 1:
        return None
    out = text.replace(_SETTINGS_OLD, _SETTINGS_NEW)
    if out.count(_TOOL_OLD) == 1:
        out = out.replace(_TOOL_OLD, _TOOL_NEW)
    return out


def canonical_tools(tools) -> list | None:
    """Tools in the form mistral_common writes into `[AVAILABLE_TOOLS]`: `{"type": "function", "function": {"name", "description", "parameters"}}` in that key order, `description` "" when missing,
    `strict` and any other key dropped.  serve hands the template the bare function dicts (frontend.openai_to_messages unwraps them for the Qwen templates), so this wraps them again; a wrapped tool is
    taken as it is.  A tool with no `parameters` gets an empty object schema (mistral_common refuses it)."""
    if not tools:
        return tools
    out = []
    for t in tools:
        if not isinstance(t, dict):
            out.append(t)
            continue
        fn = t["function"] if isinstance(t.get("function"), dict) else t
        params = fn.get("parameters")
        out.append({"type": "function", "function": {"name": fn.get("name", ""), "description": fn.get("description") or "",
                                                     "parameters": params if isinstance(params, dict) else {"type": "object", "properties": {}}}})
    return out


_TEXT_TYPES = (None, "text", "input_text")


def _parts_of(content) -> list[dict]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list):
        return [p if isinstance(p, dict) else {"type": "text", "text": str(p)} for p in content]
    return [{"type": "text", "text": str(content)}]


def _merge_users(run: list[dict]) -> dict:
    """Consecutive user messages are ONE `[INST]..[/INST]` turn in mistral_common's Tekken v15: their texts are joined with a blank line, a message with no text adds nothing, and a picture ends the
    text run (A [IMG] then B is A[IMG]B, not A[IMG]\\n\\nB).  The text blocks of one message follow each other as they are."""
    parts, had_text = [], False
    for m in run:
        first_text = True
        for p in _parts_of(m.get("content")):
            if p.get("type") in _TEXT_TYPES:
                text = p.get("text") if isinstance(p.get("text"), str) else str(p.get("text") or "")
                if not text:
                    continue
                if first_text and had_text:
                    text = "\n\n" + text
                first_text, had_text = False, True
                parts.append({"type": "text", "text": text})
            else:
                parts.append(p)
                had_text = False
    return {**run[0], "content": parts}


def _merge_assistants(run: list[dict]) -> dict:
    """Consecutive assistant messages are ONE turn: each message's `[THINK]..[/THINK]` stays in front of its own text (`[THINK]R1[/THINK]A1[THINK]R2[/THINK]A2`), a text that follows a text is
    separated by a blank line, and every tool call of the run is written after all the text, before the one `</s>`."""
    parts, calls, had_text = [], [], False
    for m in run:
        reasoning = m.get("reasoning_content") or m.get("thinking")
        if reasoning:
            parts.append({"type": "thinking", "thinking": str(reasoning)})
            had_text = False
        first_text = True
        for p in _parts_of(m.get("content")):
            if p.get("type") == "thinking":
                parts.append({"type": "thinking", "thinking": str(p.get("thinking") or "")})
                had_text = False
            elif p.get("type") in _TEXT_TYPES:
                text = p.get("text") if isinstance(p.get("text"), str) else str(p.get("text") or "")
                if not text:
                    continue
                if first_text and had_text:
                    text = "\n\n" + text
                first_text, had_text = False, True
                parts.append({"type": "text", "text": text})
        calls.extend(m.get("tool_calls") or [])
    merged = {k: v for k, v in run[0].items() if k not in ("reasoning_content", "thinking", "tool_calls")}
    merged["content"] = parts
    if calls:
        merged["tool_calls"] = calls
    return merged


def merge_turns(messages):
    """The messages as mistral_common's Tekken v15 reads them: a run of consecutive user messages becomes one, a run of consecutive assistant messages becomes one (see _merge_users,
    _merge_assistants).  Tool messages stay one `[TOOL_RESULTS]` each.  The same list object comes back when no run is longer than one: the pack template renders it as it always did."""
    if not isinstance(messages, list) or len(messages) < 2:
        return messages
    out, i, changed = [], 0, False
    while i < len(messages):
        m = messages[i]
        role = m.get("role") if isinstance(m, dict) else None
        j = i + 1
        if role in ("user", "assistant"):
            while j < len(messages) and isinstance(messages[j], dict) and messages[j].get("role") == role:
                j += 1
        if j - i > 1:
            out.append((_merge_users if role == "user" else _merge_assistants)(messages[i:j]))
            changed = True
        else:
            out.append(m)
        i = j
    return out if changed else messages


def canonical_arguments(arguments) -> str:
    """The text mistral_common writes after `[ARGS]` for a call kept in the history, whatever form the client sent it in: a JSON string is parsed and written again with json.dumps's own
    separators (", " and ": ") and UTF-8 kept (`{"a":1}` becomes `{"a": 1}`, `\\u00e9` becomes é); a dict the same; a string that is not JSON becomes a JSON string of itself (`"not json"`, with
    the quotes: that is what the model was trained on); nothing or an empty string is `{}`.  The model reads these from the history and writes the next call in the form it sees there: compact or
    re-ordered JSON made it invent names (a fork's BFCL run: 26/40 and prefixed tool names with compact JSON, 33/40 and none with this form)."""
    if arguments is None or arguments == "":
        return "{}"
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            pass
    return json.dumps(arguments, ensure_ascii=False)


def canonicalize_calls(messages):
    """The messages with every assistant tool call's `arguments` as canonical_arguments writes it (a string, so the template writes it as it is).  The same list comes back when nothing changes."""
    if not isinstance(messages, list):
        return messages
    out, changed = [], False
    for m in messages:
        calls = m.get("tool_calls") if isinstance(m, dict) and m.get("role") == "assistant" else None
        if not calls:
            out.append(m)
            continue
        new_calls = []
        for tc in calls:
            if not isinstance(tc, dict):
                new_calls.append(tc)
                continue
            fn = tc["function"] if isinstance(tc.get("function"), dict) else tc
            args = canonical_arguments(fn.get("arguments"))
            if fn.get("arguments") == args:
                new_calls.append(tc)
                continue
            changed = True
            new_calls.append({**tc, "function": {**fn, "arguments": args}} if fn is tc.get("function") else {**tc, "arguments": args})
        out.append({**m, "tool_calls": new_calls} if new_calls != calls else m)
    return out if changed else messages


def prepare_messages(messages):
    """What the pinned template is given: consecutive turns merged (merge_turns), call arguments in mistral_common's form (canonicalize_calls)."""
    return canonicalize_calls(merge_turns(messages))


def settings_json(effort: str | None, json_schema) -> str | None:
    """The text between `[MODEL_SETTINGS]` and `[/MODEL_SETTINGS]` when a response schema is given: top-level keys sorted (`json_schema` before `reasoning_effort`), the schema as the client
    wrote it (its property order is the order the model writes them in), `json.dumps` defaults, no ASCII escaping.  None when there is no schema (the template writes its own block)."""
    if json_schema is None:
        return None
    settings = {"json_schema": json_schema}
    if effort is not None:
        settings["reasoning_effort"] = effort
    return json.dumps({k: settings[k] for k in sorted(settings)}, ensure_ascii=False)


def template_kwargs(kwargs: dict | None) -> dict:
    """The variables the pack's template reads, from the ones the frontends build: `reasoning_effort` (low / high / max; None leaves the block out) and the two control texts (the template writes
    `bos_token` and `eos_token`, serve does not define them).  The words the template does not read are dropped."""
    out = dict(kwargs or {})
    out["reasoning_effort"] = effort_of(out)
    out.pop("enable_thinking", None)
    out.pop("thinking_mode", None)
    out["bos_token"], out["eos_token"] = "<s>", "</s>"
    return out
