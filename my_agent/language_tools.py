"""Neutral political glossary used before translating.

STARTER LIST. Every translation here still needs review by native speakers,
ideally reviewers with different political views, before real use.
"""

from __future__ import annotations

import re

SUPPORTED = {"es": "Spanish"}

GLOSSARY = [
    {
        "term": "bill (proposed law)",
        "match": ["bill"],
        "es": "proyecto de ley",
        "note": "A bill is a PROPOSED law. Use 'proyecto de ley', not 'ley', which means a law that has already passed. Does not apply to money, as in 'a $5 bill'.",
    },
    {
        "term": "gerrymandering",
        "match": ["gerrymander"],
        "es": "gerrymandering (manipulación de los límites de los distritos electorales)",
        "note": "Keep the English word and add the short explanation the first time it appears.",
    },
    {
        "term": "filibuster",
        "match": ["filibuster"],
        "es": "filibusterismo (táctica para retrasar o bloquear una votación en el Senado)",
        "note": "Explain briefly. There is no exact everyday equivalent.",
    },
    {
        "term": "ballot measure",
        "match": ["ballot initiative", "ballot measure", "proposition"],
        "es": "iniciativa o medida electoral (propuesta que los votantes deciden directamente en las urnas)",
        "note": "Official ballot materials in a state may use their own wording. Prefer that.",
    },
    {
        "term": "referendum",
        "match": ["referendum"],
        "es": "referéndum",
        "note": "",
    },
    {
        "term": "appropriation",
        "match": ["appropriation"],
        "es": "asignación de fondos (appropriation)",
        "note": "Different from an authorization, which only permits spending. Do not merge the two.",
    },
    {
        "term": "caucus",
        "match": ["caucus"],
        "es": "caucus (reunión de miembros de un partido o grupo)",
        "note": "Keep the English word and explain it.",
    },
    {
        "term": "primary election",
        "match": ["primary election"],
        "es": "elección primaria",
        "note": "",
    },
    {
        "term": "general election",
        "match": ["general election"],
        "es": "elección general",
        "note": "",
    },
    {
        "term": "incumbent",
        "match": ["incumbent"],
        "es": "titular del cargo (quien ya ocupa el puesto)",
        "note": "",
    },
    {
        "term": "amendment",
        "match": ["amendment"],
        "es": "enmienda",
        "note": "",
    },
    {
        "term": "veto",
        "match": ["veto"],
        "es": "veto",
        "note": "",
    },
    {
        "term": "executive order",
        "match": ["executive order"],
        "es": "orden ejecutiva",
        "note": "",
    },
    {
        "term": "earmark",
        "match": ["earmark"],
        "es": "partida designada (earmark): fondos reservados para un proyecto específico",
        "note": "",
    },
    {
        "term": "lobbying",
        "match": ["lobbying", "lobbyist"],
        "es": "cabildeo (lobbying)",
        "note": "",
    },
    {
        "term": "subpoena",
        "match": ["subpoena"],
        "es": "citación judicial (subpoena)",
        "note": "A legal order to testify or hand over documents.",
    },
    {
        "term": "impeachment",
        "match": ["impeach"],
        "es": "juicio político (impeachment)",
        "note": "In the US, the House brings the charges and the Senate holds the trial. Keep that distinction.",
    },
    {
        "term": "quorum",
        "match": ["quorum"],
        "es": "quórum",
        "note": "",
    },
    {
        "term": "absentee ballot",
        "match": ["absentee ballot", "mail-in ballot", "vote by mail"],
        "es": "voto por correo (voto en ausencia)",
        "note": "For real voting rules and deadlines, point to the state's official translated materials.",
    },
    {
        "term": "Social Security",
        "match": ["social security"],
        "es": "Seguro Social",
        "note": "Medicare and Medicaid keep their English names.",
    },
    # Contested terms: neutral wording for the agent's own voice. If a source uses a
    # loaded label, translate it as a quote attributed to that source.
    {
        "term": "undocumented immigrant",
        "match": ["undocumented", "illegal alien", "illegal immigrant", "unauthorized immigrant"],
        "es": "persona que vive en el país sin estatus migratorio legal",
        "note": "CONTESTED. Use neutral wording in your own voice. If the source text uses a label, translate it faithfully in quotation marks and attribute it to the source.",
    },
    {
        "term": "abortion positions",
        "match": ["pro-life", "pro-choice", "anti-abortion", "abortion rights"],
        "es": "a favor de / en contra del acceso legal al aborto",
        "note": "CONTESTED. In your own voice, describe the position. When attributing, use the label a group uses for itself, in quotation marks, and say who uses it.",
    },
    {
        "term": "estate tax",
        "match": ["estate tax", "death tax", "inheritance tax"],
        "es": "impuesto sobre sucesiones (estate tax)",
        "note": "CONTESTED. Use the neutral name in your own voice. If a source says 'death tax', quote it and attribute it.",
    },
    {
        "term": "right-to-work laws",
        "match": ["right-to-work", "right to work"],
        "es": "leyes de «derecho al trabajo» (right-to-work)",
        "note": "CONTESTED name. Also describe what the law does: it bars requiring union membership or fees as a condition of a job.",
    },
    {
        "term": "gun laws",
        "match": ["gun control", "gun rights", "gun safety", "second amendment"],
        "es": "leyes sobre armas de fuego",
        "note": "CONTESTED. Describe what a law does instead of adopting either side's label. Quote and attribute labels from sources.",
    },
]


def get_translation_glossary(text: str, target_language: str = "es") -> dict:
    """Look up approved, neutral wordings for political terms before translating.

    Call this with the English text you plan to translate, then use the
    approved renderings it returns.

    Args:
        text: The English text that will be translated.
        target_language: Two-letter code of the target language, e.g. "es" for Spanish.
    """
    lang = target_language.strip().lower()[:2]
    if lang not in SUPPORTED:
        return {
            "status": "success",
            "language": target_language,
            "entries": [],
            "message": (
                "No reviewed political glossary exists for this language yet. "
                "Translate carefully, keep the same neutral tone, and tell the user "
                "the translation has not been checked against a glossary."
            ),
        }
    lowered = text.lower()
    entries = []
    for e in GLOSSARY:
        keys = [e["term"].lower()] + [m.lower() for m in e["match"]]
        hit = next((k for k in keys if re.search(r"\b" + re.escape(k) + r"s?\b", lowered)), None)
        if hit:
            entries.append(
                {
                    "english_term": e["term"],
                    "found_in_text_as": hit,
                    "use_this_rendering": e[lang],
                    "guidance": e["note"],
                }
            )
    return {
        "status": "success",
        "language": SUPPORTED[lang],
        "entries": entries,
        "message": "Use these renderings. Translate everything else faithfully.",
    }


def collect_glossary_guidance(texts: list[str], target_language: str) -> list[dict]:
    """Collect matching glossary entries across a batch of English strings."""
    if not texts:
        return []
    combined = "\n".join(texts)
    result = get_translation_glossary(combined, target_language)
    return result.get("entries", [])
