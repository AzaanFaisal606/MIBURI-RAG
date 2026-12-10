#!/usr/bin/env python
"""Write a small made-up company corpus as PDFs, for testing retrieval by voice.

Every fact is invented, so the model cannot know it from pre-training: if a
spoken reply contains one, it came through retrieval. Each sentence names its
subject in full ("The Sparrow costs ...", not "It costs ...") so any passage
BM25 returns is self-explanatory on its own.

    python scripts/make_demo_docs.py                # writes Corpus/bluebird_*.pdf
    python -m miburi.rag.backends.bm25 --rebuild    # then re-index

Ask things like "How much does the Sparrow cost?", "Who is the CEO of Bluebird
Bikes?" or "What is the discount code?" -- the answers are below, word for word.
"""

import os
from pathlib import Path

import pymupdf

# The corpus the BM25 backend reads: MIBURI_CORPUS_DIR, else Corpus/ at the repo root.
OUT_DIR = Path(os.environ.get("MIBURI_CORPUS_DIR") or Path(__file__).resolve().parents[1] / "Corpus")

DOCS = {
    "bluebird_company_overview.pdf": (
        "Bluebird Bikes - Company Overview",
        [
            "Bluebird Bikes is a small company that makes electric bicycles.",
            "Bluebird Bikes was founded in 2019 in Portland, Oregon.",
            "The CEO of Bluebird Bikes is Maya Lopez. Maya Lopez started the "
            "company in her garage.",
            "Bluebird Bikes has 42 employees.",
            "The office dog at Bluebird Bikes is a beagle named Pickles.",
            "The Bluebird Bikes slogan is: Ride lighter, go farther.",
            "The brand colour of Bluebird Bikes is bright orange.",
        ],
    ),
    "bluebird_products_and_prices.pdf": (
        "Bluebird Bikes - Products and Prices",
        [
            "Bluebird Bikes sells three bikes: the Sparrow, the Falcon and the Robin.",
            "The Sparrow is a city e-bike for commuters. The Sparrow costs 1,200 "
            "dollars. The Sparrow battery lasts 40 miles on one charge. The Sparrow "
            "comes in red and teal.",
            "The Falcon is a mountain e-bike. The Falcon costs 2,400 dollars. The "
            "Falcon battery lasts 60 miles on one charge. The Falcon comes in black.",
            "The Robin is a small bike for kids aged 6 to 10. The Robin costs 450 "
            "dollars. The Robin has no motor.",
            "Every Bluebird bike frame has a 3 year warranty. Every Bluebird "
            "battery has a 1 year warranty.",
        ],
    ),
    "bluebird_customer_faq.pdf": (
        "Bluebird Bikes - Customer FAQ",
        [
            "Shipping: Bluebird Bikes gives free shipping on orders over 500 dollars.",
            "Returns: customers can return a Bluebird bike within 30 days for a "
            "full refund.",
            "Support hours: the Bluebird support phone line is open 9 am to 5 pm, "
            "Monday to Friday. The Bluebird store is closed on Sundays.",
            "Discount code: the code SPRING20 gives 20 percent off any Bluebird bike.",
            "Test rides: free test rides are available every Saturday at the "
            "Portland store.",
            "Launch event: the next Bluebird launch event is on June 12 at the "
            "Portland waterfront.",
        ],
    ),
}


def write_pdf(path: Path, title: str, paragraphs: list[str]) -> None:
    doc = pymupdf.open()
    page = doc.new_page()  # A4
    rect = page.rect + (54, 54, -54, -54)
    body = "\n\n".join(paragraphs)
    page.insert_textbox(rect, f"{title}\n\n{body}", fontsize=12, fontname="helv")
    doc.save(path)
    doc.close()


def main() -> int:
    for name, (title, paragraphs) in DOCS.items():
        path = OUT_DIR / name
        write_pdf(path, title, paragraphs)
        print(f"wrote {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
