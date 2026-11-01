import hashlib
import re
import unicodedata
import warnings
from urllib.parse import urljoin, urlparse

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


# Match heading titles as well as numbers: a prose reference to "Item 2.02"
# must not start or end a section. Unsupported/combined headings fall back to
# the primary filing; selecting an exhibit by its sequence number is unsafe.
_TITLES = {
    "1.01": "Entry into a Material Definitive Agreement", "1.02": "Termination of a Material Definitive Agreement",
    "1.03": "Bankruptcy or Receivership", "1.04": "Mine Safety", "1.05": "Material Cybersecurity Incidents",
    "2.01": "Completion of Acquisition or Disposition of Assets", "2.02": "Results of Operations and Financial Condition",
    "2.03": "Creation of a Direct Financial Obligation", "2.04": "Triggering Events",
    "2.05": "Costs Associated with Exit or Disposal Activities", "2.06": "Material Impairments",
    "3.01": "Notice of Delisting", "3.02": "Unregistered Sales of Equity Securities",
    "3.03": "Material Modifications? to Rights of Security Holders", "4.01": "Changes in Registrant",
    "4.02": "Non-Reliance on Previously Issued Financial Statements", "5.01": "Changes in Control of Registrant",
    "5.02": "Departure of Directors", "5.03": "Amendments to Articles of Incorporation",
    "5.04": "Temporary Suspension of Trading", "5.05": "Amendments to the Registrant",
    "5.06": "Change in Shell Company Status", "5.07": "Submission of Matters to a Vote",
    "5.08": "Shareholder Director Nominations", "6.01": "ABS Informational and Computational Material",
    "6.02": "Change of Servicer or Trustee", "6.03": "Change in Credit Enhancement",
    "6.04": "Failure to Make a Required Distribution", "6.05": "Securities Act Updating Disclosure",
    "7.01": "Regulation FD Disclosure", "8.01": "Other Events", "9.01": "Financial Statements and Exhibits",
}
_HEADINGS = re.compile(r"\bItem\s+(?:" + "|".join(
    re.escape(number) + r"\s*[.:-]?\s*" + title.replace(" ", r"\s+")
    for number, title in _TITLES.items()) + r")\b", re.I)
_REFS = re.compile(r"\bExhibits?\s+(?:No\.?\s*)?(99(?:\.\d+)?(?:\s*(?:,\s*(?:and\s+)?|and\s+|&\s*)(?:Exhibit\s+)?99(?:\.\d+)?)*)\b(?!\d|\.\d)", re.I)
_MARKER = re.compile(r"SECEXHIBITLINK\d+END")
EXHIBIT_SELECTION_POLICY = "item_2_02_references_v1"


def _current_attachment(section, match):
    # Resolve only an attachment explicitly described as part of this filing.
    # A bare exhibit number (including an incorporation from a prior filing)
    # does not establish which accession supplied the document.
    boundaries = list(re.finditer(r"[.;!?]\s+(?=[A-Z])", section))
    start = max((b.end() for b in boundaries if b.end() <= match.start()), default=0)
    end = min((b.start() for b in boundaries if b.start() >= match.end()), default=len(section))
    clause = section[start:end]
    if re.search(r"\b(?:prior|previous|earlier)\s+(?:(?:Current|Annual|Quarterly)\s+)?(?:filing|report|Form)\b"
                 r"|\bpreviously\s+(?:filed|furnished|submitted)\b|\bForm\s+8-K\b.*\bfiled\s+on\b", clause, re.I):
        return False
    return bool(re.search(r"\battached\s+(?:(?:hereto|herewith)\s+)?(?:as|are|is)\s+Exhibits?\b", clause, re.I)
                or (re.search(r"\b(?:attached|filed|furnish(?:ed|ing)|included)\b", clause, re.I)
                    and re.search(r"\b(?:hereto|herewith|this\s+(?:Current\s+)?Report)\b", clause, re.I)))


def _number(value):
    match = re.fullmatch(r"(?:EX-)?(99)(?:\.(\d+))?", value.strip(), re.I)
    return ("99" + (f".{int(match[2])}" if match[2] is not None else "")) if match else None


def earnings_exhibit_selection(docs, primary=None, primary_url=None):
    """Select current-filing exhibits explicitly referenced by Item 2.02.

    This establishes document provenance, not whether financial information is
    a new quarterly earnings release. Recasts and other Item 2.02 disclosures
    remain eligible. Ambiguity returns no documents, so callers use the primary
    filing. Generic EX-99 labels can be resolved by an explicit document link.
    """
    result = {"policy": EXHIBIT_SELECTION_POLICY, "reason": "missing_primary",
              "references": [], "documents": [], "section_sha256": None}
    if not primary:
        return result
    soup = BeautifulSoup(primary, "lxml")
    links = {}
    for i, link in enumerate(soup.find_all("a", href=True)):
        marker = f"SECEXHIBITLINK{i}END"
        links[marker] = (link.get_text(" ", strip=True), link["href"])
        link.insert_after(" " + marker + " ")
    text = text_of(str(soup).encode("ascii", "xmlcharrefreplace"))
    headings = list(_HEADINGS.finditer(text))
    sections = []
    for i, heading in enumerate(headings):
        if not re.match(r"Item\s+2\.02\b", heading[0], re.I):
            continue
        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        section = re.split(r"\bSIGNATURES?\b", text[heading.end():end], maxsplit=1, flags=re.I)[0]
        # An unfamiliar later item heading must not make its exhibits look like
        # Item 2.02 attachments. A prose cross-reference to another item may
        # conservatively shorten this section; fallback retains primary text.
        section = re.split(r"\bItems?\s+(?!2\.02\b)\d\.\d\d\b", section, maxsplit=1, flags=re.I)[0]
        # Do not treat an entry containing only a TOC page number as disclosure.
        if re.search(r"[A-Za-z]", _MARKER.sub("", section)):
            sections.append(section)
    if len(sections) != 1:
        result["reason"] = "missing_item_2_02_section" if not sections else "ambiguous_item_2_02_section"
        return result
    section = sections[0]
    plain = " ".join(_MARKER.sub("", section).split())
    result["section_sha256"] = hashlib.sha256(plain.encode()).hexdigest()
    matches = list(_REFS.finditer(plain))
    refs = list(dict.fromkeys(_number(n) for m in matches for n in re.findall(r"99(?:\.\d+)?", m[1])))
    result["references"] = refs
    if not refs:
        result["reason"] = "no_explicit_exhibit_references"
        return result
    # Ranges are not a list of individually identified documents.
    if any(re.match(r"\s*(?:through\b|to\b|[-–])\s*99", plain[m.end():], re.I) for m in matches):
        result["reason"] = "ambiguous_exhibit_references"
        return result
    docs = list(dict.fromkeys(docs))
    selected = []
    for ref in refs:
        typed = [d for d in docs if _number(d[0]) == ref]
        # Older filings sometimes call a sole EX-99.1 "Exhibit 99" in the
        # body. A generic family reference resolves only when unique; a
        # numbered reference never falls back to a different numbered exhibit.
        if ref == "99" and not typed:
            typed = [d for d in docs if _number(d[0]) is not None]
        linked = []
        has_link = False
        for marker in _MARKER.findall(section):
            label, href = links[marker]
            # SEC HTML commonly links just the number, leaving "Exhibit"
            # outside the anchor. That link must still constrain provenance.
            linked_label = "Exhibit " + label if re.match(r"^99\b", label) else label
            if ref not in [_number(n) for m in _REFS.finditer(linked_label) for n in re.findall(r"99(?:\.\d+)?", m[1])]:
                continue
            has_link = True
            target = urlparse(urljoin(primary_url or "", href.split("?doc=")[-1]))
            if target.netloc.lower() not in ("", "www.sec.gov", "sec.gov"):
                continue
            linked.extend(d for d in docs if _number(d[0]) is not None and urlparse(d[1]).path == target.path)
        linked = list(dict.fromkeys(linked))
        candidates = linked if has_link else typed
        if (len(candidates) != 1 or (linked and typed and candidates[0] not in typed)
                or (linked and ref != "99" and _number(candidates[0][0]) not in (ref, "99"))):
            result["reason"] = "unresolved_or_ambiguous_exhibit_reference"
            return result
        if not linked and not any(ref in [_number(n) for n in re.findall(r"99(?:\.\d+)?", m[1])]
                                  and _current_attachment(plain, m) for m in matches):
            result["reason"] = "unverified_current_filing_reference"
            return result
        selected.append(candidates[0])
    result["documents"] = list(dict.fromkeys(selected))
    result["reason"] = "explicit_item_2_02_references"
    return result


def earnings_exhibit(docs, primary=None, primary_url=None):
    """Compatibility helper for callers that can consume exactly one exhibit."""
    selected = earnings_exhibit_selection(docs, primary, primary_url)["documents"]
    return selected[0] if len(selected) == 1 else None


def earnings_text(index_html, primary, primary_url, read_exhibit, min_chars):
    """Resolve text and auditable source hashes; read_exhibit(href) returns bytes.

    All explicitly referenced exhibits must be readable. A missing/unsupported
    document falls back to the primary, not a different exhibit. This helper has
    no network or filesystem effects; the builder supplies its cache reader.
    """
    selection = earnings_exhibit_selection(documents(index_html), primary, primary_url)
    primary = primary or b""
    primary_text = clean(text_of(primary), primary=True) if primary else ""
    parts, sources = [], []
    fallback = selection["reason"]
    for kind, href in selection["documents"]:
        content = read_exhibit(href)
        if not content:
            fallback = "missing_linked_exhibit"
            break
        if urlparse(href).path.lower().endswith(".pdf") or content.startswith(b"%PDF"):
            fallback = "unsupported_linked_exhibit_format"
            break
        text = clean(text_of(content))
        if not text:
            fallback = "empty_linked_exhibit"
            break
        parts.append(text)
        sources.append({"kind": kind, "href": href, "sha256": hashlib.sha256(content).hexdigest()})
    exhibit_text = "\n\n".join(parts)
    if selection["documents"] and len(parts) == len(selection["documents"]):
        if len(exhibit_text) >= min_chars:
            return {"text": exhibit_text, "source": "exhibit", "source_documents": sources,
                    "selection": selection, "text_reason": "linked_exhibits", "exhibit_chars": len(exhibit_text)}
        fallback = "short_linked_exhibits"
    source = "primary" if len(primary_text) >= min_chars else "missing"
    sources = [{"kind": "8-K", "href": primary_url, "sha256": hashlib.sha256(primary).hexdigest()}] if source == "primary" else []
    return {"text": primary_text, "source": source, "source_documents": sources,
            "selection": selection, "text_reason": fallback, "exhibit_chars": len(exhibit_text)}


def clean(text, primary=False):
    # older filings start with the edgar sgml header: document type, sequence number, file name
    text = re.sub(r"^[A-Z0-9][\w.()/-]* \d+ \S+\.(?:htm|html|txt) ", "", text)
    if primary:
        m = re.search(r"\bItem\s+\d\.\d\d\b", text, re.I)
        text = text[m.start():] if m else text
        # drop only the signature sentence, IBM put its release and cfo remarks after it until 2016
        text = " ".join(re.sub(r"\bSIGNATURES?\b\s*Pursuant to the requirements.*?duly authorized\.?", " ", text, flags=re.I).split())
    return text.strip()
