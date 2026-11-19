"""Text (spoken or typed) -> what the organiser should do."""
import re
from dataclasses import dataclass, field

from rapidfuzz import fuzz

FETCH, RETURN, TIDY, WHERE, LIST, STOP, HELP, UNKNOWN = (
    "fetch", "return", "tidy", "where", "list", "stop", "help", "unknown")
CANCEL, YES, NO, LEARN_HOME, TEACH, EMPTY_TABLE, THANKS, NEGATED = (
    "cancel", "yes", "no", "learn_home", "teach", "empty_table", "thanks", "negated")

STOP_PATTERN = r"\b(stop|halt|freeze|emergency)\b"
# A leading answer word. Only a BARE answer ("yes", "no", "no, the cutter") is an answer to a question;
# "okay, put the pliers back" is an ordinary command with a filler word in front.
_ANSWER = re.compile(r"^(?P<word>yes|yeah|yep|yup|correct|right|sure|ok|okay|please do|do it|go ahead|that's it"
                     r"|that is it|no|nope|nah|wrong|negative)\b\s*(?P<rest>.*)$")
_NO_WORDS = {"no", "nope", "nah", "wrong", "negative"}
_NEGATION = re.compile(r"\b(don't|dont|do not|never|no longer|not now|leave (it|them|the [a-z ]+) (alone|there))\b")

# Order matters: the first pattern that matches wins.
_PATTERNS = (
    (STOP, STOP_PATTERN),
    (CANCEL, r"\b(cancel|never ?mind|forget it|scratch that)\b"),
    (HELP, r"\b(help|what can you do)\b"),
    (THANKS, r"^(thanks|thank you|cheers|ta)\b"),
    (EMPTY_TABLE, r"\btable is (empty|clear|cleared)\b|\b(learn|remember|memori[sz]e) the (empty |clear )?table\b"
                  r"|\bempty table\b"),
    # Anchored on "here": "put the pliers in its home" is a put-away request, not a new home.
    (LEARN_HOME, r"\bthis is where\b|\b(lives?|belongs?|go|goes|stays?|should (go|live|be)) here\b"
                 r"|\bhome (is|spot is) here\b|\bremember (this|that|the) (spot|place|position)\b"
                 r"|\bthis is (its|their|the [a-z ]+'s) (home|place|spot)\b"),
    (TEACH, r"^(this|that|it|here)(?: is|'s) (a|an|the|my) (?P<name>[a-z0-9' ]+)$"
            r"|\bcall (this|that|it) (a |an |the )?(?P<name2>[a-z0-9' ]+)$"
            r"|\b(learn|remember|new item|teach you) (a |an |the |this |that )?(new )?(item |tool |thing )?"
            r"(called |named )?(?P<name3>[a-z0-9' ]+)$"),
    (LIST, r"\bwhat('s| is)? on the table\b|\bwhat do you see\b|\blist\b|\binventory\b"),
    (WHERE, r"\bwhere\b|\bfind\b|\blocate\b"),
    (TIDY, r"\b(clean|tidy|organi[sz]e|arrange|sort)\b"),
    (RETURN, r"\b(put|place|keep|return|store)\b|\bdone with\b|\b(take|move)\b.*\b(back|away)\b"),
    (FETCH, r"\b(give|bring|pass|hand|get|fetch|need|want)\b"),
)
_VERB_KINDS = (RETURN, FETCH, WHERE)        # verbs that can differ between clauses ("bring X and put Y back")
_NOT_NAMES = {"this", "that", "it", "these", "those", "them", "here", "there", "thing", "one", "something",
              "the", "a", "an", "spot", "place", "position", "table", "item", "tool"}
_POLITE = {"please", "now", "thanks", "thank", "you", "ta", "again", "too", "as", "well", "quickly", "piper"}
_IT = re.compile(r"\b(it|that|this|them)\b")
_AND = re.compile(r"\b(and|then|plus|also|with)\b|,|&")
FUZZY_ACCEPT = 85       # a fuzzy match this good is taken as said
FUZZY_ASK = 68          # between ASK and ACCEPT the organiser asks "did you mean ...?"


@dataclass
class Intent:
    kind: str
    item: str = None               # first item named (items.yaml name)
    items: list = field(default_factory=list)   # every item named, in the order spoken
    candidate: str = None          # an uncertain fuzzy match the organiser should confirm first
    name: str = None               # for TEACH: what the person called the new thing
    refers_to_it: bool = False
    text: str = ""
    clauses: list = field(default_factory=list)   # [(kind, [items])] when clauses have different verbs


def build_vocab(cfg):
    """[(phrase, item_name)] for everything people may call an item."""
    vocab = []
    for name, spec in cfg.items.items():
        for phrase in {spec.spoken, spec.prompt, *spec.aliases}:
            if phrase:
                vocab.append((phrase.lower(), name))
    return vocab


def normalise(text):
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower()).strip()


def match_items(text, vocab):
    """Every item named in the text (exact phrases, longest first so 'wire cutter' beats 'cutter'),
    in the order they were said. Also returns an uncertain fuzzy candidate when nothing matched exactly."""
    text = normalise(text)
    hits = []      # (position, item)
    covered = []   # spans already claimed by a longer phrase
    for phrase, name in sorted(vocab, key=lambda pn: -len(pn[0])):
        for m in re.finditer(rf"\b{re.escape(phrase)}s?\b", text):
            if any(a <= m.start() < b or a < m.end() <= b for a, b in covered):
                continue
            covered.append((m.start(), m.end()))
            hits.append((m.start(), name))
    items = []
    for _pos, name in sorted(hits):
        if name not in items:
            items.append(name)
    if items:
        return items, None, 100
    best, best_score = _fuzzy_best(text, vocab)
    if best_score >= FUZZY_ACCEPT:
        return [best], None, best_score
    if best_score >= FUZZY_ASK:
        return [], best, best_score
    return [], None, best_score


_FILLER = {"the", "a", "an", "me", "my", "please", "to", "of", "it", "that", "this", "and", "you", "can", "i",
           "piper", "pyper", "viper", "hey"}      # the wake word must never fuzzy-match "pliers"


def _fuzzy_best(text, vocab):
    """(item, score) of the closest name, comparing each phrase with runs of whole words of about the
    same length. (Matching a phrase against any substring would score "no" as 100% "nose pliers".)"""
    tokens = [t for t in text.split() if t not in _FILLER]
    best, best_score = None, 0.0
    for phrase, name in vocab:
        if len(phrase) < 5:
            continue  # short words fuzzy-match too much
        n = len(phrase.split())
        for size in sorted({max(1, n - 1), n, n + 1}):
            for i in range(0, len(tokens) - size + 1):
                window = " ".join(tokens[i:i + size])
                if len(window) < 0.7 * len(phrase) or len(window) > 1.5 * len(phrase):
                    continue
                score = fuzz.ratio(phrase, window)
                if score > best_score:
                    best, best_score = name, score
    return best, best_score


def match_item(text, vocab):
    """Item named in the text, or None (kept for callers that want just one)."""
    items, _candidate, _score = match_items(text, vocab)
    return items[0] if items else None


def _kind_of(clean):
    for label, pattern in _PATTERNS:
        m = re.search(pattern, clean)
        if m:
            name = next((v for v in m.groupdict().values() if v), None) if label == TEACH else None
            return label, name
    return UNKNOWN, None


def _negated_items(clean, vocab):
    """Items named right after 'not' ("not the pliers, the cutter")."""
    out = []
    for m in re.finditer(r"\bnot (?:the |a |an |my )?(?P<rest>[a-z' ]+?)(?=,|\bbut\b|\bthe\b|$)", clean):
        found, _c, _s = match_items(m.group("rest"), vocab)
        out += [f for f in found if f not in out]
    return out


def _only_items(clean, vocab):
    """True when the text is nothing but item names and politeness ("the pliers please", "pliers and tape")."""
    rest = clean
    for phrase, _name in sorted(vocab, key=lambda pn: -len(pn[0])):
        rest = re.sub(rf"\b{re.escape(phrase)}s?\b", " ", rest)
    words = [w for w in re.split(r"[\s,&]+", rest) if w]
    return all(w in _FILLER or w in _POLITE or _AND.fullmatch(w) for w in words)


def _clauses(clean, vocab, overall):
    """[(kind, [items])] per clause: "bring the pliers and put the tape back" -> fetch pliers, return tape.
    A clause without its own verb keeps the previous clause's."""
    parts = [p.strip() for p in _AND.split(clean) if p and p.strip() and not _AND.fullmatch(p.strip())]
    out, current = [], overall
    for part in parts:
        kind, _ = _kind_of(part)
        if kind in _VERB_KINDS:
            current = kind
        found, _c, _s = match_items(part, vocab)
        for item in found:
            if out and out[-1][0] == current:
                if item not in out[-1][1]:
                    out[-1][1].append(item)
            else:
                out.append((current, [item]))
    return out


def parse(text, vocab):
    clean = normalise(text)
    if re.search(STOP_PATTERN, clean):
        return Intent(STOP, text=text)
    m = _ANSWER.match(clean)
    if m:
        answer = NO if m.group("word") in _NO_WORDS else YES
        rest = m.group("rest").strip(" ,")
        rest_kind, _ = _kind_of(rest) if rest else (UNKNOWN, None)
        rest_words = [w for w in rest.split() if w not in _POLITE and w not in _FILLER]
        if not rest_words or rest_kind == UNKNOWN or (answer == NO and rest.startswith("not")):
            # a bare answer, maybe naming an item: "no, the wire cutter", "no, not the pliers, the cutter"
            negated = _negated_items(rest, vocab)
            found, candidate, _s = match_items(rest, vocab) if rest else ([], None, 0)
            items = [i for i in found if i not in negated]
            return Intent(answer, items[0] if items else None, items, candidate, None, text=text)
        clean = rest          # "okay, put the pliers back": an ordinary command after a filler word
    kind, name = _kind_of(clean)
    if kind in (FETCH, RETURN, TIDY, UNKNOWN) and _NEGATION.search(clean):
        return Intent(NEGATED, text=text)          # "don't bring the pliers", "leave the tape alone"
    items, candidate = [], None
    if kind in (FETCH, RETURN, WHERE, UNKNOWN, LEARN_HOME):
        items, candidate, _score = match_items(clean, vocab)
        negated = _negated_items(clean, vocab)
        items = [i for i in items if i not in negated]
    clauses = []
    if kind == TEACH:
        name = _clean_name(name) if name else None
        known, _c, _s = match_items(name or "", vocab)
        if name and known and _only_items(name, vocab):
            # "this is a screwdriver": naming a known thing, not teaching a new one
            kind, items, name = LEARN_HOME, known, None
        elif not name or all(w in _NOT_NAMES or w in _FILLER for w in name.split()) or len(name) < 3:
            name = None                            # "remember this": no usable name -> app asks for one
    elif kind in (FETCH, RETURN) and len(items) > 1:
        clauses = _clauses(clean, vocab, kind)
    if kind == UNKNOWN and items:
        if _only_items(clean, vocab):
            kind = FETCH                           # "Piper, screwdriver" -> bring it
        else:
            candidate, items = items[0], []        # "the pliers are broken": ask, never just move
    return Intent(kind, items[0] if items else None, items, candidate, name,
                  refers_to_it=bool(_IT.search(clean)) and not items, text=text, clauses=clauses)


def _clean_name(name):
    name = re.sub(r"\b(please|now|here|there|piper)\b", " ", name)
    return re.sub(r"\s+", " ", name).strip(" '")


def strip_wake_word(text, wake_words):
    """(addressed, rest): whether the text contains the wake word at its start (allowing a word or two before
    it, as in "okay piper ..." or "cancel, piper"), and the command with only the wake word removed."""
    clean = normalise(text)
    for wake in sorted(wake_words, key=len, reverse=True):
        wake = wake.lower()
        if clean.startswith(wake):
            return True, clean[len(wake):].strip(" ,")
        m = re.match(rf"^(?P<lead>(\S+\s+){{1,2}}){re.escape(wake)}\b", clean)
        if m:
            lead = m.group("lead").strip(" ,")
            rest = clean[m.end():].strip(" ,")
            if lead in ("okay", "ok", "hey", "hi", "hello", "so", "um", "uh", "oh"):
                return True, rest
            return True, f"{lead} {rest}".strip()
    return False, clean


HELP_TEXT = (
    "Say Piper, then: give me the pliers. Give me the pliers and the cutter. Put the pliers back. "
    "Clean up the table. Where is the screwdriver? What's on the table? "
    "This is where the pliers live. This is a hex key, to teach me a new tool. "
    "Cancel, to forget what is queued. Say stop at any time."
)
