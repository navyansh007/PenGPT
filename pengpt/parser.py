"""Rule-based parser that turns a chat message into drawing instructions.

Example:
    >>> parse('draw two cats, a big house and write "home"', ["cat", "house"]).items
    [Request(kind='sketch', value='cat', count=2, size=1.0), ...]
"""
import difflib
import re
from dataclasses import dataclass, field
from functools import lru_cache

NUMBERS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "couple": 2, "few": 3, "some": 3,
    "several": 4, "many": 6, "lots": 6,
}
SIZES = {"tiny": 0.6, "small": 0.75, "little": 0.75, "big": 1.35, "large": 1.35,
         "huge": 1.6, "giant": 1.6}
ALIASES = {
    "kitty": "cat", "kitten": "cat", "puppy": "dog", "doggy": "dog", "plane": "airplane",
    "aeroplane": "airplane", "jet": "airplane", "boat": "sailboat", "ship": "sailboat",
    "smiley": "smiley face", "smile": "smiley face", "face": "smiley face", "emoji": "smiley face",
    "mug": "cup", "flowers": "flower", "rose": "flower", "sunshine": "sun", "bolt": "lightning",
    "thunder": "lightning", "hill": "mountain", "peak": "mountain", "home": "house",
    "automobile": "car", "rhombus": "diamond", "box": "square", "rectangle": "square",
    "ring": "circle", "ellipse": "circle", "oval": "circle", "wave": "squiggle",
    "curve": "squiggle", "wiggle": "squiggle", "squiggly": "squiggle", "zig": "zigzag",
    "stroke": "line", "straight": "line", "crescent": "moon", "watch": "clock",
    "brolly": "umbrella", "fishes": "fish", "bike": "bicycle", "teddy": "teddy-bear",
    "teddy bear": "teddy-bear", "tshirt": "t-shirt", "shirt": "t-shirt", "eiffel": "The Eiffel Tower",
    "eiffel tower": "The Eiffel Tower", "great wall": "The Great Wall of China",
    "mona lisa": "The Mona Lisa", "ufo": "flying saucer", "glasses": "eyeglasses",
    "spectacles": "eyeglasses", "tv": "television", "bunny": "rabbit", "phone": "cell phone",
    "mobile": "cell phone", "lamp": "floor lamp", "bulb": "light bulb", "ball": "soccer ball",
    "football": "soccer ball", "hotdog": "hot dog", "icecream": "ice cream", "burger": "hamburger",
    "balloon": "hot air balloon", "chopper": "helicopter", "spaceship": "flying saucer",
    "lightbulb": "light bulb", "kangaroos": "kangaroo", "mice": "mouse",
    "sheeps": "sheep", "octopi": "octopus", "cactuses": "cactus",
    "cacti": "cactus", "leaves": "leaf", "knives": "knife",
}
STOPWORDS = set("""
draw sketch make create show give paint doodle me please can you could would i want like
and with the of on in at to for some also add plus next beside then it its them that this
picture image drawing one more another again please thanks thank hi hello hey
under over above below near behind front top bottom between inside around left right side
""".split())
SUFFIX_WORDS = ("line", "lines", "shape", "shapes")
ADD_WORDS = ("add", "also", "and", "plus", "another", "more")
TEXT_VERBS = r"(?:write|text|say|spell|label|caption|sign)"
MAX_COUNT = 12


@dataclass
class Request:
    """A single thing to put on the canvas.

    Attributes:
        kind: ``"sketch"`` or ``"text"``.
        value: Category name or the text to write.
        count: How many copies to draw.
        size: Relative size multiplier.
    """

    kind: str
    value: str
    count: int = 1
    size: float = 1.0


@dataclass
class Parsed:
    """Result of parsing one message.

    Attributes:
        items: Requests in message order.
        append: True if the message adds to the current canvas.
        unknown: Words that looked like objects but could not be matched.
    """

    items: list = field(default_factory=list)
    append: bool = False
    unknown: list = field(default_factory=list)


def _singular(word):
    """Strips a simple English plural.

    Args:
        word: Lowercase word.

    Returns:
        Candidate singular forms, the word itself first.
    """
    out = [word]
    if word.endswith("ies"):
        out.append(word[:-3] + "y")
    if word.endswith("es"):
        out.append(word[:-2])
    if word.endswith("s"):
        out.append(word[:-1])
    return out


def normalize(name):
    """Turns a category name into lowercase words without punctuation.

    A leading "the" is dropped, so "The Eiffel Tower" becomes "eiffel tower"
    and "teddy-bear" becomes "teddy bear".

    Args:
        name: Category name or user phrase.

    Returns:
        Normalized string.
    """
    words = re.findall(r"[a-z0-9]+", name.lower())
    if len(words) > 1 and words[0] == "the":
        words = words[1:]
    return " ".join(words)


@lru_cache(maxsize=8)
def _index(categories):
    """Maps normalized names to category names.

    Args:
        categories: Tuple of category names.

    Returns:
        Dictionary from normalized name to the original name.
    """
    return {normalize(c): c for c in categories}


def _lookup(phrase, index):
    """Resolves a phrase to a category name.

    Args:
        phrase: One to five lowercase words.
        index: Mapping from :func:`_index`.

    Returns:
        The category name, or None.
    """
    for cand in _singular(phrase):
        if cand in index:
            return index[cand]
        alias = ALIASES.get(cand)
        if alias and normalize(alias) in index:
            return index[normalize(alias)]
    return None


def parse(message, categories):
    """Parses a chat message into drawing requests.

    Quoted text, or text after a verb such as "write", becomes a text request.
    Category names, aliases and plurals become sketch requests; a number word
    or a size word right before a name applies to it. Misspelled names are
    fixed with fuzzy matching.

    Args:
        message: The user's message.
        categories: Category names the model can draw.

    Returns:
        A :class:`Parsed` result.
    """
    index = _index(tuple(categories))
    result = Parsed()
    msg = message.strip()
    low = msg.lower()
    result.append = low.split(" ", 1)[0] in ADD_WORDS if low else False

    texts = []
    pattern = r'"([^"]+)"|“([^”]+)”|(?<![a-z])\'([^\']+)\''
    for m in re.finditer(pattern, msg, flags=re.I):
        texts.append((m.start(), next(g for g in m.groups() if g)))
    rest = re.sub(pattern, " ", msg, flags=re.I)
    if not texts:
        m = re.search(rf"\b{TEXT_VERBS}\b\s+(?:the\s+)?(?:words?\s+|text\s+)?(.+)$", rest, flags=re.I)
        if m:
            texts.append((m.start(), m.group(1).strip(" .!?")))
            rest = rest[:m.start()]
    rest = re.sub(rf"\b{TEXT_VERBS}\b", " ", rest, flags=re.I)

    sketches = []
    words = re.findall(r"[a-z0-9]+", rest.lower())
    i, count, size = 0, None, 1.0
    while i < len(words):
        w = words[i]
        if w.isdigit():
            count = int(w)
            i += 1
            continue
        if w in NUMBERS and not (w in ("a", "an") and count):
            count = NUMBERS[w]
            i += 1
            continue
        if w in SIZES:
            size = SIZES[w]
            i += 1
            continue
        match, used = None, 1
        for n in (5, 4, 3, 2, 1):
            if i + n <= len(words):
                match = _lookup(" ".join(words[i:i + n]), index)
                if match:
                    used = n
                    break
        if match is None and w not in STOPWORDS and len(w) > 2:
            close = difflib.get_close_matches(w, list(index), n=1, cutoff=0.8)
            if close:
                match = index[close[0]]
            elif w not in SIZES and w not in NUMBERS:
                result.unknown.append(w)
        if match and match != "line" and i + used < len(words) and words[i + used] in SUFFIX_WORDS:
            used += 1
        if match:
            sketches.append(Request("sketch", match, min(count or 1, MAX_COUNT), size))
            count, size = None, 1.0
        i += used

    result.items = sketches + [Request("text", t) for _, t in sorted(texts)]
    return result
