from app.services.grounding import check_sentence, ground, tokens

SRC = {"RTI-1": "TRAI monitors the performance of service providers against the prescribed benchmark for various "
                "Quality of Service parameters on Licensed Service Area (LSA) basis. The information sought is not available with TRAI.",
       "Excel #2": "Tariff order 1999 forbearance."}


def test_supported_sentence_passes_even_with_a_link_and_different_case_or_punctuation():
    ok, _ = check_sentence("TRAI monitors performance of service providers against the prescribed benchmark: https://x.gov.in/a",
                           "RTI-1", "monitors the performance of service providers against the PRESCRIBED benchmark", SRC)
    assert ok


def test_invented_quote_is_rejected():
    ok, why = check_sentence("TRAI publishes complaints data.", "RTI-1", "TRAI publishes all complaints data monthly", SRC)
    assert not ok and "not found" in why


def test_real_quote_but_sentence_claims_more_is_rejected():
    ok, why = check_sentence("TRAI monitors providers and also penalises Airtel heavily every single quarter in rural circles.",
                             "RTI-1", "TRAI monitors the performance of service providers", SRC)
    assert not ok and "beyond" in why


def test_quote_must_come_from_the_cited_source_and_be_long_enough():
    assert not check_sentence("Tariff order 1999 forbearance.", "RTI-1", "Tariff order 1999 forbearance", SRC)[0]
    assert not check_sentence("TRAI.", "RTI-1", "TRAI", SRC)[0]
    assert check_sentence("Tariff order 1999 forbearance.", "excel #2", "Tariff order 1999 forbearance", SRC)[0]   # id match is case-insensitive


def test_placeholder_sentences_make_no_claim_and_pass():
    assert check_sentence("The number is [●].", "", "", SRC)[0]


def test_ground_splits_kept_and_dropped():
    kept, dropped = ground([
        {"text": "The information sought is not available with TRAI.", "source": "RTI-1", "quote": "The information sought is not available with TRAI"},
        {"text": "Everything is online.", "source": "RTI-1", "quote": "everything is online for everyone"},
        {"text": "", "source": "", "quote": ""}], SRC)
    assert kept == ["The information sought is not available with TRAI."]
    assert len(dropped) == 1 and "Everything is online." in dropped[0]


def test_hindi_text_is_tokenised_without_splitting_on_vowel_signs():
    t = tokens("सूचना का अधिकार अधिनियम, 2005")
    assert t == ["सूचना", "का", "अधिकार", "अधिनियम", "2005"]


def test_stray_spaces_and_line_wraps_in_the_source_do_not_reject_a_true_quote():
    src = {"RTI-21": "regulated by TCPR(6 th Amendment),2013 available at https://www.trai.gov.in/release-\npublication/x"}
    assert check_sentence("It is regulated by TCPR(6th Amendment), 2013.", "RTI-21", "regulated by TCPR(6th Amendment),2013", src)[0]


def test_link_in_the_source_sentence_is_reattached_when_the_draft_drops_it():
    src = {"RTI-1": "TRAI monitors the performance of service providers on LSA basis. Performance is being published on TRAI website-: "
                    "https://www.trai.gov.in/release-\npublication/qos-reports/pmr-reports \n2. Other text. The tariffs are available at "
                    "https://tariff.trai.gov.in/consumerview/index.aspx"}
    allowed = {"https://www.trai.gov.in/release-publication/qos-reports/pmr-reports", "https://tariff.trai.gov.in/consumerview/index.aspx"}
    kept, dropped = ground([{"text": "TRAI publishes the performance of service providers on its website.", "source": "RTI-1",
                             "quote": "monitors the performance of service providers on LSA basis. Performance is being published on TRAI website"}], src, allowed)
    assert kept == ["TRAI publishes the performance of service providers on its website at https://www.trai.gov.in/release-publication/qos-reports/pmr-reports"]
    # a sentence that already has a link, or whose link is not approved, is left alone
    k2, _ = ground([{"text": "Tariffs are at https://tariff.trai.gov.in/consumerview/index.aspx.", "source": "RTI-1",
                     "quote": "The tariffs are available at"}], src, allowed)
    assert k2 == ["Tariffs are at https://tariff.trai.gov.in/consumerview/index.aspx."]
    k3, _ = ground([{"text": "TRAI publishes the performance of service providers on its website.", "source": "RTI-1",
                     "quote": "monitors the performance of service providers on LSA basis. Performance is being published on TRAI website"}], src, set())
    assert "http" not in k3[0]
