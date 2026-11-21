"""Generate ``inventory.json`` from the researcher's Apps Script ``Code.gs``.

``integrations/google_webapp/Code.gs`` is the single source of truth for the
50-item questionnaire. This module parses its ``BANK`` and version constant and
rebuilds the inventory used by the local server, the scoring code and the tests.
The generated file is never marked as approved; approval must come from a human.
"""

import argparse
import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_GS = PROJECT_ROOT / "integrations/google_webapp/Code.gs"
INVENTORY = Path(__file__).with_name("inventory.json")
SCALE = "1=کاملاً مخالفم؛ 5=کاملاً موافقم"
ITEMS_PER_TRAIT = 10

VERSION = re.compile(r'const\s+QUESTIONNAIRE_VERSION\s*=\s*"([^"]+)"')
TRAIT_BLOCK = re.compile(r"^\s{2}(\w+):\s*\[\s*$")
ITEM_LINE = re.compile(r'^\s*\[\s*"((?:[^"\\]|\\.)*)"\s*,\s*"(\w+)"\s*,\s*([01])\s*\]\s*,?\s*$')
TRAIT_ORDER = re.compile(r"const\s+TRAITS\s*=\s*\[([^\]]+)\]")


def parse_code_gs(source):
    """Return ``(version, ordered_traits, {trait: [(text, aspect, reverse)]})``."""
    version = VERSION.search(source)
    order = TRAIT_ORDER.search(source)
    if not version or not order:
        raise ValueError("Code.gs must define QUESTIONNAIRE_VERSION and TRAITS")
    traits = re.findall(r"'(\w+)'", order.group(1))
    bank, current = {}, None
    for line in source.splitlines():
        block = TRAIT_BLOCK.match(line)
        if block and block.group(1) in traits:
            current = block.group(1)
            bank[current] = []
            continue
        item = ITEM_LINE.match(line)
        if item and current:
            bank[current].append((json.loads('"' + item.group(1) + '"'),
                                  item.group(2), item.group(3) == "1"))
    return version.group(1), traits, bank


def build(source):
    version, traits, bank = parse_code_gs(source)
    if set(bank) != set(traits):
        raise ValueError("BANK must contain every trait listed in TRAITS")
    for trait in traits:
        rows = bank[trait]
        if len(rows) != ITEMS_PER_TRAIT:
            raise ValueError(f"{trait}: expected {ITEMS_PER_TRAIT} items, found {len(rows)}")
        if sum(reverse for _, _, reverse in rows) != ITEMS_PER_TRAIT // 2:
            raise ValueError(f"{trait}: expected half of the items to be reverse-keyed")
    items = []
    for position in range(ITEMS_PER_TRAIT):
        for trait in traits:
            text, aspect, reverse = bank[trait][position]
            items.append({"id": len(items) + 1, "text": text, "trait": trait,
                          "aspect": aspect, "reverse": reverse})
    return {"id": version, "approved": False, "approved_by": "", "approved_on": "",
            "min_items_per_trait": ITEMS_PER_TRAIT, "scale": SCALE,
            "source_file": "integrations/google_webapp/Code.gs",
            "wording_status": "Generated from Code.gs; expert review required",
            "items": items}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-gs", type=Path, default=CODE_GS)
    parser.add_argument("--output", type=Path, default=INVENTORY)
    args = parser.parse_args()
    inventory = build(args.code_gs.read_text(encoding="utf-8-sig"))
    args.output.write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(f"Wrote {len(inventory['items'])} items ({inventory['id']}) to {args.output}")


if __name__ == "__main__":
    main()