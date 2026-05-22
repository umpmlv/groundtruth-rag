"""Hand-authored required-field templates and rule-first query extraction."""

from groundtruth.query import extract_query
from groundtruth.required_input import missing_for_offer


def test_substation_custom_requires_engineering_fields():
    template_known = {
        "product_type",
        "rated_power_kva_each",
        "installation",
        "avr_required",
    }
    missing = missing_for_offer(
        product_family="substation",
        product_type="packaged",
        config_mode="custom_by_spec",
        extracted=template_known,
        confirmed_by_catalog=set(),
    )
    assert "hv_voltage_kv" in missing
    assert "single_line_diagram" in missing
    # already extracted from the request -> not asked again
    assert "rated_power_kva_each" not in missing


def test_substation_standard_card_falls_back_to_family_template():
    # a "standard" substation card still needs engineering params -> family fallback
    missing = missing_for_offer(
        product_family="substation",
        product_type="packaged",
        config_mode="standard",
        extracted=set(),
        confirmed_by_catalog=set(),
    )
    assert "hv_voltage_kv" in missing
    assert "single_line_diagram" in missing


def test_switchgear_any_mode_gets_engineering_fields():
    missing = missing_for_offer(
        product_family="switchgear",
        product_type="main_board",
        config_mode="standard",
        extracted=set(),
        confirmed_by_catalog=set(),
    )
    assert "load_list" in missing and "rated_current_a" in missing


def test_standard_transformer_minimal_missing():
    missing = missing_for_offer(
        product_family="transformer",
        product_type="cast_resin",
        config_mode="standard",
        extracted={"rated_power_kva", "hv_voltage_kv"},
        confirmed_by_catalog={"rated_power_kva"},
    )
    assert "quantity" in missing  # quantity is needed for a complete offer


# --- query extraction ---


def test_extract_packaged_substation_2x630_outdoor_ats():
    q = extract_query("Packaged substation 2x630 kVA outdoor with ATS")
    assert q["attrs"]["product_family"] == "substation"
    assert q["attrs"]["product_type"] == "packaged"
    assert q["attrs"]["transformer_count"] == 2
    assert q["attrs"]["rated_power_kva_each"] == 630
    assert q["attrs"]["installation"] == "outdoor"
    assert q["attrs"]["avr_required"] is True


def test_extract_standard_transformer():
    q = extract_query("Cast-resin transformer 630 kVA 10 kV")
    assert q["attrs"]["product_family"] == "transformer"
    assert q["attrs"]["product_type"] == "cast_resin"
    assert q["attrs"]["rated_power_kva"] == 630
    assert q["attrs"]["hv_voltage_kv"] == [10]
