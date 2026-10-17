import re
import unicodedata
import warnings

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
ASCII = {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-", "\u2022": "*", "\u2026": "..."}
# some documents carry cp1252 bytes as C1 control characters
FIX = {i: ASCII.get(c, c) for i, c in {i: bytes([i]).decode("cp1252", "ignore") for i in range(0x80, 0xa0)}.items()} | {ord(k): v for k, v in ASCII.items()}


def text_of(b):
    s = BeautifulSoup(b, "lxml")
    for t in s.find_all(["script", "style", "ix:header"]) + s.find_all(style=re.compile(r"display:\s*none", re.I)):
        t.extract()
    return " ".join(unicodedata.normalize("NFKC", s.get_text(" ")).translate(FIX).split())


def documents(index_html):
    rows = []
    for tr in BeautifulSoup(index_html, "lxml").select("table[summary='Document Format Files'] tr")[1:]:
        td = tr.find_all("td")
        if len(td) == 5 and td[2].a:
            rows.append((td[3].get_text(strip=True), td[2].a["href"].split("?doc=")[-1]))
    return rows


def earnings_exhibit(docs):
    # EX-99.1 as in the original fetch, else the first exhibit 99 of any numbering (PFE, HON, NEE, VZ label the release EX-99)
    for kind, href in docs:
        if re.fullmatch(r"EX-99\.0?1", kind):
            return kind, href
    for kind, href in docs:
        if kind.startswith("EX-99"):
            return kind, href
    return None


def clean(text, primary=False):
    # older filings start with the edgar sgml header: document type, sequence number, file name
    text = re.sub(r"^[A-Z0-9][\w.()/-]* \d+ \S+\.(?:htm|html|txt) ", "", text)
    if primary:
        m = re.search(r"\bItem\s+\d\.\d\d\b", text, re.I)
        text = text[m.start():] if m else text
        # drop only the signature sentence, IBM put its release and cfo remarks after it until 2016
        text = " ".join(re.sub(r"\bSIGNATURES?\b\s*Pursuant to the requirements.*?duly authorized\.?", " ", text, flags=re.I).split())
    return text.strip()
