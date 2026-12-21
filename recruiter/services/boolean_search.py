"""
Boolean resume search: tokenizer -> parser (syntax tree) -> evaluator. No eval().

Syntax
  Operators (UPPERCASE only; lowercase "and"/"or"/"not" are ordinary words):
      NOT a          a is absent
      a AND b        both                    a NAND b   not both
      a XOR b        exactly one             a XNOR b   both or neither
      a OR b         either                  a NOR b    neither
  Precedence (tightest first): NOT  >  AND, NAND  >  XOR, XNOR  >  OR, NOR
      python OR java AND aws   ==   python OR (java AND aws)
  Exact phrase: words typed side by side are ONE phrase, no quotes needed:
               patient care  ==  "patient care"        CNA OR patient care  ==  CNA OR "patient care"
               research and development  ==  "research and development"  (lowercase and/or/not are words)
               Use AND for separate words anywhere:  python AND django
  Implied AND: between a phrase and a bracket, a quoted phrase or NOT:
               python NOT java  ==  python AND NOT java       icu (cna OR rn)  ==  icu AND (cna OR rn)
  Wildcard:     dev*  ->  dev, devops, developer
  Grouping:     any nesting of ( ... )
"""
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Tuple, Union

from recruiter.utils.phrase_match import clean_term, collapse_text, contains, mongo_word_regex

MAX_QUERY_LENGTH = 1000
MAX_TERMS = 100
MAX_DEPTH = 30

BINARY_PRECEDENCE = {"OR": 1, "NOR": 1, "XOR": 2, "XNOR": 2, "AND": 3, "NAND": 3}
OPERATORS = set(BINARY_PRECEDENCE) | {"NOT"}

# Lowercase operator-like words are not operators; they are ordinary words inside a phrase:
#   research and development -> "research and development"
LOWERCASE_OPERATOR_WORDS = {"and", "or", "not"}


class BooleanQueryError(ValueError):
    """Invalid boolean query. `position` is a 1-based character position (or None)."""

    def __init__(self, message: str, position: Optional[int] = None):
        super().__init__(message)
        self.message = message
        self.position = position

    def to_dict(self) -> Dict:
        return {"error": "invalid_boolean_query", "message": self.message, "position": self.position}


# ---------------- Tokens & tree ----------------

@dataclass(frozen=True)
class Token:
    kind: str      # TERM, OP, LPAREN, RPAREN
    value: str
    pos: int       # 1-based position in the query
    quoted: bool = False


@dataclass(frozen=True)
class Term:
    text: str
    quoted: bool = False

    @property
    def wildcard(self) -> bool:
        return self.text.endswith("*")


@dataclass(frozen=True)
class Not:
    child: "Node"


@dataclass(frozen=True)
class BinOp:
    op: str
    left: "Node"
    right: "Node"


Node = Union[Term, Not, BinOp]


@dataclass
class ParsedQuery:
    query: str
    tree: Node
    warnings: List[str] = field(default_factory=list)

    @property
    def canonical(self) -> str:
        return to_string(self.tree)


# ---------------- Tokenizer ----------------

_OPEN_QUOTES = {'"': '"', "“": "”"}


def tokenize(query: str) -> Tuple[List[Token], List[str]]:
    tokens: List[Token] = []
    warnings: List[str] = []
    i, n = 0, len(query)
    while i < n:
        ch = query[i]
        if ch.isspace():
            i += 1
        elif ch == "(":
            tokens.append(Token("LPAREN", "(", i + 1)); i += 1
        elif ch == ")":
            tokens.append(Token("RPAREN", ")", i + 1)); i += 1
        elif ch in _OPEN_QUOTES:
            close = query.find(_OPEN_QUOTES[ch], i + 1)
            if close == -1:
                raise BooleanQueryError(f"Missing closing quote for the quote at position {i + 1}.", i + 1)
            text = clean_term(query[i + 1:close])
            if not text or text == "*":
                raise BooleanQueryError(f"Empty quotes at position {i + 1}.", i + 1)
            tokens.append(Token("TERM", text, i + 1, quoted=True))
            i = close + 1
        else:
            start = i
            while i < n and not query[i].isspace() and query[i] not in '()"“”':
                i += 1
            word = query[start:i]
            if word in OPERATORS:                       # case-sensitive: only UPPERCASE is an operator
                tokens.append(Token("OP", word, start + 1))
                continue
            text = clean_term(word)
            if not text:
                continue
            if text == "*":
                raise BooleanQueryError(f"'*' at position {start + 1} needs letters before it, e.g. dev*.", start + 1)
            if text in LOWERCASE_OPERATOR_WORDS and word.upper() in OPERATORS:
                warnings.append(
                    f"'{word}' at position {start + 1} is lowercase, so it is part of the phrase, not an operator. "
                    f"Write {word.upper()} to use it as an operator."
                )
            prev = tokens[-1] if tokens else None
            if prev is not None and prev.kind == "TERM" and not prev.quoted and not prev.value.endswith("*"):
                # Words typed side by side form ONE exact phrase: patient care -> "patient care".
                # (A wildcard word ends the phrase: "project manag*" works, "manag* skills" = manag* AND skills.)
                tokens[-1] = Token("TERM", f"{prev.value} {text}", prev.pos)
            else:
                tokens.append(Token("TERM", text, start + 1))
    # Lowercase operator words at the edge of a phrase ("python or") would be meaningless: drop them.
    cleaned = []
    for t in tokens:
        if t.kind == "TERM" and not t.quoted:
            words = t.value.split()
            while words and words[0] in LOWERCASE_OPERATOR_WORDS and len(words) > 1:
                words.pop(0)
            while words and words[-1] in LOWERCASE_OPERATOR_WORDS and len(words) > 1:
                words.pop()
            t = Token("TERM", " ".join(words), t.pos)
        cleaned.append(t)
    return cleaned, warnings


# ---------------- Parser (precedence climbing) ----------------

class _Parser:
    def __init__(self, tokens: List[Token]):
        self.tokens = tokens
        self.i = 0
        self.depth = 0
        self.terms = 0

    def peek(self) -> Optional[Token]:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def prev(self) -> Optional[Token]:
        return self.tokens[self.i - 1] if self.i > 0 else None

    def parse(self) -> Node:
        if not self.tokens:
            raise BooleanQueryError("Search query is empty.")
        node = self.expression(1)
        tok = self.peek()
        if tok is not None:  # only a stray ')' can be left over
            raise BooleanQueryError(f"Unexpected ')' at position {tok.pos}: there is no matching '('.", tok.pos)
        return node

    def expression(self, min_prec: int) -> Node:
        left = self.unary()
        while True:
            tok = self.peek()
            if tok is None or tok.kind == "RPAREN":
                return left
            explicit = tok.kind == "OP" and tok.value != "NOT"
            op = tok.value if explicit else "AND"  # implied AND before a term, '(' or NOT
            prec = BINARY_PRECEDENCE[op]
            if prec < min_prec:
                return left
            if explicit:
                self.i += 1
            right = self.expression(prec + 1)  # left-associative
            left = BinOp(op, left, right)

    def unary(self) -> Node:
        tok = self.peek()
        if tok is not None and tok.kind == "OP" and tok.value == "NOT":
            self.i += 1
            return Not(self.unary())
        return self.primary()

    def primary(self) -> Node:
        tok = self.peek()
        before = self.prev()

        if tok is None:
            if before is None:
                raise BooleanQueryError("Search query is empty.")
            if before.kind == "LPAREN":
                raise BooleanQueryError(f"Missing ')' for the '(' at position {before.pos}.", before.pos)
            raise BooleanQueryError(f"The query ends with '{before.value}'. Add a term after it.", before.pos)

        if tok.kind == "TERM":
            self.i += 1
            self.terms += 1
            if self.terms > MAX_TERMS:
                raise BooleanQueryError(f"Too many search terms (max {MAX_TERMS}).", tok.pos)
            return Term(tok.value, tok.quoted)

        if tok.kind == "LPAREN":
            self.i += 1
            self.depth += 1
            if self.depth > MAX_DEPTH:
                raise BooleanQueryError(f"Brackets are nested too deeply (max {MAX_DEPTH}).", tok.pos)
            nxt = self.peek()
            if nxt is not None and nxt.kind == "RPAREN":
                raise BooleanQueryError(f"Empty brackets '()' at position {tok.pos}.", tok.pos)
            node = self.expression(1)
            close = self.peek()
            if close is None or close.kind != "RPAREN":
                raise BooleanQueryError(f"Missing ')' for the '(' at position {tok.pos}.", tok.pos)
            self.i += 1
            self.depth -= 1
            return node

        if tok.kind == "RPAREN":
            if before is not None and before.kind == "OP":
                raise BooleanQueryError(f"'{before.value}' at position {before.pos} needs a term after it.", before.pos)
            raise BooleanQueryError(f"Unexpected ')' at position {tok.pos}: there is no matching '('.", tok.pos)

        # A binary operator where a term was expected
        if before is None or before.kind == "LPAREN":
            raise BooleanQueryError(f"'{tok.value}' at position {tok.pos} needs a term before it.", tok.pos)
        raise BooleanQueryError(
            f"'{before.value}' is followed by '{tok.value}' at position {tok.pos}. Remove one, or add a term between them.",
            tok.pos,
        )


@lru_cache(maxsize=256)
def parse(query: str) -> ParsedQuery:
    """Parses a boolean query. Raises BooleanQueryError with a readable message if it is invalid."""
    if query is None or not query.strip():
        raise BooleanQueryError("Search query is empty.")
    if len(query) > MAX_QUERY_LENGTH:
        raise BooleanQueryError(f"Query is too long (max {MAX_QUERY_LENGTH} characters).")
    tokens, warnings = tokenize(query)
    if not tokens:
        raise BooleanQueryError("Search query has no search terms.")
    return ParsedQuery(query, _Parser(tokens).parse(), warnings)


# ---------------- Tree helpers ----------------

def to_string(node: Node) -> str:
    if isinstance(node, Term):
        return f'"{node.text}"' if (node.quoted or " " in node.text) else node.text
    if isinstance(node, Not):
        return f"NOT {to_string(node.child)}"
    return f"({to_string(node.left)} {node.op} {to_string(node.right)})"


def iter_terms(node: Node, positive: bool = True):
    """Yields (Term, wanted). wanted=False for terms the query wants absent (under NOT / NOR / NAND)."""
    if isinstance(node, Term):
        yield node, positive
    elif isinstance(node, Not):
        yield from iter_terms(node.child, not positive)
    else:
        child_positive = (not positive) if node.op in ("NOR", "NAND") else positive
        yield from iter_terms(node.left, child_positive)
        yield from iter_terms(node.right, child_positive)


def _term_condition(term: Term) -> Dict:
    cond = {"raw_content": {"$regex": mongo_word_regex(term.text), "$options": "i"}}
    if " " in term.text and not term.wildcard:
        compact = {"raw_content": {"$regex": mongo_word_regex(term.text.replace(" ", "")), "$options": "i"}}
        return {"$or": [cond, compact]}
    return cond


def _required(node: Node) -> Optional[Dict]:
    """
    A MongoDB condition every matching resume must satisfy (a safe pre-filter), or None if there is none.
    Negations are left to the exact evaluator, so this never drops a real match.
    """
    if isinstance(node, Term):
        return _term_condition(node)
    if isinstance(node, Not):
        return None
    left, right = _required(node.left), _required(node.right)
    if node.op == "AND":
        parts = [c for c in (left, right) if c is not None]
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else {"$and": parts}
    if node.op in ("OR", "XOR"):  # XOR also needs at least one side present
        return {"$or": [left, right]} if left is not None and right is not None else None
    return None  # NOR, NAND, XNOR can match with every term absent


def _evaluate(node: Node, text: str, cache: Dict[str, bool]) -> bool:
    if isinstance(node, Term):
        if node.text not in cache:
            cache[node.text] = BooleanSearchEngine.phrase_exists(node.text, text)
        return cache[node.text]
    if isinstance(node, Not):
        return not _evaluate(node.child, text, cache)
    op = node.op
    left = _evaluate(node.left, text, cache)
    # Short-circuit where the answer is already known
    if op == "AND" and not left:
        return False
    if op == "OR" and left:
        return True
    if op == "NAND" and not left:
        return True
    if op == "NOR" and left:
        return False
    right = _evaluate(node.right, text, cache)
    return {
        "AND": left and right,
        "OR": left or right,
        "NAND": not (left and right),
        "NOR": not (left or right),
        "XOR": left != right,
        "XNOR": left == right,
    }[op]


# ---------------- Public engine ----------------

class BooleanSearchEngine:
    operators = OPERATORS

    @staticmethod
    def preprocess_text(text: str) -> str:
        """Standardizes text for strict phrase matching (curly apostrophes count as straight ones)."""
        return collapse_text(text)

    @staticmethod
    def phrase_exists(phrase: str, text: str) -> bool:
        """
        Checks for the COMPLETE phrase or word with whole-word boundaries (wildcard 'dev*' supported).
        'patient care' matches 'patient care', 'patient-care' and 'patientcare',
        but never 'outpatient careers'; 'java' never matches 'javascript' (use 'java*' for that).
        """
        phrase = clean_term(phrase)
        if not phrase or phrase == "*":
            return False
        if contains(phrase, text):
            return True
        if " " in phrase and not phrase.endswith("*"):
            return contains(phrase.replace(" ", ""), text)
        return False

    def parse(self, query: Union[str, ParsedQuery]) -> ParsedQuery:
        return query if isinstance(query, ParsedQuery) else parse(query)

    def evaluate_query(self, query: Union[str, ParsedQuery], resume_text: str, preprocessed: bool = False) -> Dict:
        """
        Evaluates the query against a resume. Invalid queries return matched=False plus the error.
        preprocessed=True: resume_text already went through preprocess_text (skips doing it again).
        """
        try:
            parsed = self.parse(query)
        except BooleanQueryError as e:
            return {"matched": False, "error": e.message, "position": e.position}
        text = resume_text if preprocessed else self.preprocess_text(resume_text)
        cache: Dict[str, bool] = {}
        matched = _evaluate(parsed.tree, text, cache)
        return {
            "matched": matched,
            "expression": parsed.canonical,
            "matched_terms": [t for t, found in cache.items() if found],
        }

    def phrase_condition(self, phrase: str) -> Dict:
        """
        MongoDB condition: the complete phrase appears anywhere in the resume text.
        Identical to how Boolean search matches a term, so Normal search can use it and both modes agree.
        """
        return _term_condition(Term(clean_term(phrase)))

    def mongo_prefilter(self, query: Union[str, ParsedQuery]) -> Optional[Dict]:
        """MongoDB filter that narrows candidates without ever excluding a true match."""
        return _required(self.parse(query).tree)

    def extract_keywords(self, query: Union[str, ParsedQuery]) -> List[str]:
        """Every term in the query (wanted or not), in order, without duplicates."""
        return list(dict.fromkeys(t.text for t, _ in iter_terms(self.parse(query).tree)))

    def extract_positive_terms(self, query: Union[str, ParsedQuery]) -> List[str]:
        """Terms the query wants present (not under NOT / NOR / NAND) - used for ranking and embeddings."""
        return list(dict.fromkeys(t.text for t, wanted in iter_terms(self.parse(query).tree) if wanted))

    # Backwards-compatible name
    extract_positive_keywords = extract_positive_terms


boolean_engine = BooleanSearchEngine()
