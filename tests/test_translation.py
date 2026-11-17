from app.translation.engine import GlossaryEntry, translate
from app.translation.normalizer import comparison_key, normalize_surface
from app.translation.tokenizer import tokenize


def test_normalization_is_idempotent_and_folds_comparison_marks():
    text = "  a\u0301'  e\u00b4  "
    normalized = normalize_surface(text)
    assert normalize_surface(normalized) == normalized
    assert normalized == "á' e'"
    assert comparison_key("Caléndula") == comparison_key("calendula")


def test_tokenizer_keeps_apostrophized_words_and_digraphs_whole():
    assert [token.value for token in tokenize("txh, cxa'cy y hoja")] == [
        "txh",
        "cxa'cy",
        "y",
        "hoja",
    ]


def test_translation_uses_longest_validated_matches_and_registered_rule():
    entries = [
        GlossaryEntry("planta", "nasa planta", "glossary_entry", "herb-1"),
        GlossaryEntry("manzanilla", "mansanilla", "glossary_entry", "herb-2"),
        GlossaryEntry(
            "manzanilla blanca", "mansanilla blanca", "term", "term-1",
            herb_id="herb-1",
        ),
        GlossaryEntry("paico", "paiku", "term", "term-2", herb_id="herb-2"),
    ]

    result = translate(
        "Manzanilla blanca y paico desconocido",
        entries,
        allow_derived=True,
    )

    assert result["text_nsy"] == "mansanilla blanca vyte paiku desconocido"
    assert [(segment["tier"], segment["source"]["kind"]) for segment in result["segments"]] == [
        (1, "term"),
        (2, "rule"),
        (1, "term"),
        (3, "none"),
    ]
    assert sum(result["coverage"].values()) == 1


def test_unvalidated_nasa_looking_token_is_removed_but_spanish_is_preserved():
    result = translate(
        "Tomar txwaja con mucho cuidado",
        [GlossaryEntry("cuidado", "cuidado", "term", "term-1")],
        allow_derived=False,
        trusted_nasa_terms=["cuidado"],
    )

    assert result["text_es"] == "Tomar con mucho cuidado"
    assert "txwaja" not in result["text_nsy"]
    assert result["removed_unknown_tokens"] == 1
    assert result["removed_unknown_token_spans"][0]["status"] == (
        "eliminado_no_verificado"
    )
    assert result["text_nsy"].endswith("cuidado")


def test_unknown_span_is_kept_verbatim_and_derived_rule_can_be_disabled():
    text = "fiebre y tos"
    entries = [
        GlossaryEntry("fiebre", "cuecuej sek", "term", "term-1", herb_id="herb-1"),
        GlossaryEntry("tos", "tus", "term", "term-2", herb_id="herb-2"),
    ]

    result = translate(text, entries, allow_derived=False)

    assert result["text_nsy"] == "cuecuej sek y tus"
    assert all(segment["tier"] != 2 for segment in result["segments"])


def test_reviewed_correction_is_used_without_losing_spacing():
    entries = [
        GlossaryEntry("fiebre", "cuecuej sek", "term", "term-1", herb_id="herb-1"),
        GlossaryEntry("tos", "tus", "term", "term-2", herb_id="herb-2"),
    ]

    result = translate(
        "fiebre y tos",
        entries,
        allow_derived=True,
        rule_corrections=[("R-CONJUNCTION", " y ", " vyte ", "vite")],
    )

    assert result["text_nsy"] == "cuecuej sek vite tus"


def test_conflicting_validated_variants_are_not_chosen_arbitrarily():
    result = translate(
        "fiebre",
        [
            GlossaryEntry("fiebre", "cuecuej sek", "term", "term-1"),
            GlossaryEntry("fiebre", "kwekwe sektewes", "term", "term-2"),
        ],
        allow_derived=True,
    )

    assert result["text_nsy"] == "fiebre"
    assert result["segments"][0]["tier"] == 3


def test_known_nasa_input_is_retained_with_a_glossary_trace():
    result = translate(
        "a'thus",
        [GlossaryEntry("Ajo", "a'thus", "glossary_entry", "entry-1")],
        allow_derived=False,
    )

    assert result["text_nsy"] == "a'thus"
    assert result["segments"][0]["tier"] == 1
    assert result["segments"][0]["source"]["id"] == "entry-1"


def test_derived_conjunction_requires_independent_herb_evidence():
    result = translate(
        "fiebre y tos",
        [
            GlossaryEntry("fiebre", "cuecuej sek", "term", "term-1", herb_id="herb-1"),
            GlossaryEntry("tos", "tus", "term", "term-2", herb_id="herb-1"),
        ],
        allow_derived=True,
    )

    assert result["text_nsy"] == "cuecuej sek y tus"
    assert all(segment["tier"] != 2 for segment in result["segments"])


def test_nasa_variants_that_differ_by_diacritics_are_ambiguous():
    result = translate(
        "maíz",
        [
            GlossaryEntry("maíz", "pêw", "term", "term-1"),
            GlossaryEntry("maíz", "pew", "term", "term-2"),
        ],
        allow_derived=False,
    )

    assert result["text_nsy"] == "maíz"
    assert result["segments"][0]["tier"] == 3
