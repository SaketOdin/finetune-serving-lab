from __future__ import annotations

from pathlib import Path

from ftl.data.build import build, load_split, main, render_files
from ftl.data.clean import clean_rows, dedup_key, normalize_text, split_rows, ungrounded_fields
from ftl.data.templated import TEMPLATES, generate_raw
from ftl.schema import CATEGORIES, TicketFields

GOOD_LABEL = {
    "customer_name": "Ava Patel", "order_id": "ORD-123456", "product": "Orbit router",
    "issue_category": "shipping", "priority": "medium", "refund_requested": False, "contact_email": None,
}
GOOD_TEXT = "My Orbit router (order ORD-123456) never arrived. Ava Patel"


def test_generator_is_deterministic() -> None:
    assert generate_raw(seed=7, n_per_template=3) == generate_raw(seed=7, n_per_template=3)
    assert generate_raw(seed=7, n_per_template=3) != generate_raw(seed=8, n_per_template=3)


def test_templates_cover_every_category_evenly() -> None:
    per_cat = {c: sum(t.category == c for t in TEMPLATES) for c in CATEGORIES}
    assert set(per_cat.values()) == {5}


def test_generated_labels_are_valid_and_grounded() -> None:
    clean = [r for r in generate_raw(seed=3, n_per_template=5) if "defect" not in r]
    for row in clean:
        TicketFields.model_validate(row["label"])
        assert ungrounded_fields(row["text"], row["label"]) == []


def test_normalize_text_handles_html_nbsp_and_whitespace() -> None:
    assert normalize_text("  It&#39;s\u00a0broken \t\n\n\n  again  ") == "It's broken\n\nagain"


def test_dedup_key_ignores_case_whitespace_punctuation() -> None:
    assert dedup_key("Hello, World!") == dedup_key("  hello   world ")
    assert dedup_key("Hello world") != dedup_key("Hello world 2")


def test_clean_rows_drops_each_defect_kind() -> None:
    rows = [
        {"id": "1", "text": GOOD_TEXT, "label": GOOD_LABEL},
        {"id": "2", "text": "  " + GOOD_TEXT.upper() + " ", "label": GOOD_LABEL},  # ungrounded (case)
        {"id": "3", "text": GOOD_TEXT + "!!", "label": GOOD_LABEL},  # near-duplicate
        {"id": "4", "text": "   ", "label": GOOD_LABEL},  # too short
        {"id": "5", "text": GOOD_TEXT + " again", "label": {**GOOD_LABEL, "priority": "URGENT!!"}},
        # hallucinated: label values not present in the text
        {"id": "6", "text": "My router never arrived, order ORD-999999.", "label": GOOD_LABEL},
    ]
    kept, report = clean_rows(rows)
    assert [r["id"] for r in kept] == ["1"]
    assert report.dropped == {"ungrounded_label": 2, "duplicate": 1, "too_short": 1, "invalid_label": 1}
    assert report.output_rows == 1


def test_template_split_has_no_template_or_text_leakage() -> None:
    rows, _ = clean_rows(generate_raw(seed=13, n_per_template=10))
    splits = split_rows(rows, strategy="template")
    templates = {k: {r["template_id"] for r in v} for k, v in splits.items()}
    assert templates["train"].isdisjoint(templates["test"])
    assert templates["train"].isdisjoint(templates["val"])
    assert templates["val"].isdisjoint(templates["test"])
    # one held-out template per category in val and in test
    for name in ("val", "test"):
        cats = sorted({r["label"]["issue_category"] for r in splits[name]})
        assert cats == sorted(CATEGORIES)
    keys = {k: {dedup_key(r["text"]) for r in v} for k, v in splits.items()}
    assert keys["train"].isdisjoint(keys["test"])
    assert sum(len(v) for v in splits.values()) == len(rows)


def test_random_split_sizes() -> None:
    rows, _ = clean_rows(generate_raw(seed=13, n_per_template=10))
    splits = split_rows(rows, strategy="random", val_frac=0.1, test_frac=0.2)
    assert len(splits["test"]) == round(len(rows) * 0.2)
    assert len(splits["val"]) == round(len(rows) * 0.1)


def test_committed_dataset_matches_a_fresh_build(data_dir: Path) -> None:
    """The shipped data is exactly reproducible from the generator (no API key, no drift)."""
    splits, stats = build()
    for name, content in render_files(splits, stats).items():
        assert (data_dir / name).read_text(encoding="utf-8") == content, f"{name} is stale"
    assert main(["--check", "--out", str(data_dir)]) == 0


def test_shipped_dataset_shape(data_dir: Path) -> None:
    sizes = {s: len(load_split(s, data_dir)) for s in ("train", "val", "test")}
    assert 300 <= sum(sizes.values()) <= 1000
    assert sizes["train"] > sizes["val"] > 0 and sizes["test"] > 0
