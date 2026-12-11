"""One spelling for search: any Uzbek input -> the old official Latin alphabet (oʻ gʻ sh ch).

The corpus and the embedding model use that spelling. Users also type Cyrillic, the new 2026
alphabet (O‘RQ-1184: ö ğ ş ç) and every kind of apostrophe.
"""
import re

_APOSTROPHES = "'`‘’ʻʼ´"
_OG_MARK = re.compile(r"(?<=[oOgG])[%s]" % re.escape(_APOSTROPHES))
_TUTUQ = re.compile(r"(?<=\w)[%s](?=\w)" % re.escape(_APOSTROPHES.replace("ʻ", "")))

_NEW_ALPHABET = str.maketrans({"ö": "oʻ", "Ö": "Oʻ", "ğ": "gʻ", "Ğ": "Gʻ",
                               "ş": "sh", "Ş": "Sh", "ç": "ch", "Ç": "Ch"})
_CAPS_SH_CH = re.compile(r"[ŞÇ](?=[A-ZÖĞŞÇ])|(?<=[A-ZÖĞŞÇ])[ŞÇ]")

_CYRILLIC = re.compile(r"[а-яёўқғҳА-ЯЁЎҚҒҲ]")
_CYR_VOWELS = set("аеёиоуэюяўАЕЁИОУЭЮЯЎ")
_CYR_TO_LAT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ё": "yo", "ж": "j", "з": "z", "и": "i",
    "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s",
    "т": "t", "у": "u", "ф": "f", "х": "x", "ч": "ch", "ш": "sh", "ъ": "ʼ", "ь": "", "э": "e",
    "ю": "yu", "я": "ya", "ў": "oʻ", "қ": "q", "ғ": "gʻ", "ҳ": "h",
}
# сентябрь / октябрь are written sentabr / oktabr in Latin.
_SENT_OKT = re.compile(r"(сент|окт)я(бр)", re.I)


def _cyrillic_to_latin(text: str) -> str:
    text = _SENT_OKT.sub(lambda m: f"{m.group(1)}{'А' if m.group(0)[len(m.group(1))].isupper() else 'а'}{m.group(2)}", text)
    out = []
    for i, ch in enumerate(text):
        low = ch.lower()
        prev = text[i - 1] if i else ""
        at_start = not prev.isalpha()
        if low == "е":
            lat = "ye" if at_start or prev in _CYR_VOWELS else "e"
        elif low == "ц":
            lat = "ts" if not at_start and prev in _CYR_VOWELS else "s"
        elif low in _CYR_TO_LAT:
            lat = _CYR_TO_LAT[low]
        else:
            out.append(ch)
            continue
        if ch.isupper() and lat:
            next_ch = text[i + 1] if i + 1 < len(text) else ""
            all_caps = next_ch.isupper() or (prev.isupper() and prev.isalpha())
            lat = lat.upper() if all_caps else lat[0].upper() + lat[1:]
        out.append(lat)
    return "".join(out)


def official_apostrophes(text: str) -> str:
    """to'g'ri -> toʻgʻri, ta'lim -> taʼlim."""
    return _TUTUQ.sub("ʼ", _OG_MARK.sub("ʻ", text))


def normalize_uz(text: str) -> str:
    """Any Uzbek spelling -> old official Latin. Used for articles and questions alike."""
    if _CYRILLIC.search(text):
        text = _cyrillic_to_latin(text)
    text = _CAPS_SH_CH.sub(lambda m: {"Ş": "SH", "Ç": "CH"}[m.group(0)], text)
    return official_apostrophes(text.translate(_NEW_ALPHABET))


def search_fold(text: str) -> str:
    """Form used by keyword search: lowercase, no apostrophes, so togri also matches toʻgʻri."""
    return re.sub("[ʻʼ]", "", normalize_uz(text).lower())


def keyword_tokens(text: str) -> list[str]:
    """Words of a question for keyword search; single letters only add noise."""
    return [t for t in re.findall(r"\w+", search_fold(text)) if len(t) > 1 or t.isdigit()]


_UZ_CYRILLIC_ONLY = re.compile(r"[ўқғҳЎҚҒҲ]")


def detect_language(text: str) -> str:
    """uz-Latn, uz-Cyrl or ru. Uzbek Cyrillic almost always has ў қ ғ ҳ; Russian never does."""
    letters = re.findall(r"[^\W\d_]", text)
    cyrillic = sum(1 for ch in letters if _CYRILLIC.match(ch))
    if not letters or cyrillic < len(letters) / 2:
        return "uz-Latn"
    return "uz-Cyrl" if _UZ_CYRILLIC_ONLY.search(text) else "ru"


def normalize_query(text: str) -> str:
    """Uzbek -> the corpus spelling. Russian stays Russian: bge-m3 matches it to Uzbek text by meaning,
    while transliterating it would produce Latin gibberish."""
    if detect_language(text) == "ru":
        return re.sub(r"\s+", " ", text).strip()
    return normalize_uz(text)
