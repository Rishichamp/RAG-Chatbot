"""
create_sample_docx.py  —  builds data/test_docs/travel_policy.docx

A small Word file for trying the web app with a .docx upload. It has
headings (each one starts a new "section"), a table, and look-alike facts
(domestic vs. international allowances) so you can check that answers use
the right one.

Run with:
  python backend/create_sample_docx.py

Questions to try (expected answers in brackets):
  - What is the daily meal allowance for international trips?   [USD 75]
  - What is the daily meal allowance for domestic trips?         [USD 40]
  - When can employees fly business class?                       [flights over 8 hours, with director approval]
  - How many days do I have to submit an expense claim?          [30 days after the trip ends]
  - What is the hotel limit in London?                           [GBP 220 per night]
  - Who approves trips over USD 5,000?                           [the CFO]
  - What is the company's stock price?                           [not in the document]
"""

from pathlib import Path

from docx import Document

OUT = Path(__file__).resolve().parents[1] / "data" / "test_docs" / "travel_policy.docx"


def build(path: Path = OUT) -> Path:
    doc = Document()
    doc.add_heading("Northwind Analytics — Travel and Expense Policy", level=0)
    doc.add_paragraph("Version 2.1, effective 1 January 2026. Owner: Finance Department.")

    doc.add_heading("1. Booking travel", level=1)
    doc.add_paragraph(
        "All trips must be booked through the company travel portal at least 14 days "
        "before departure. Economy class is the default for all flights. Business class "
        "is allowed only for flights longer than 8 hours, and only with written approval "
        "from a director."
    )
    doc.add_paragraph(
        "Trips that cost more than USD 5,000 in total must also be approved by the CFO "
        "before booking."
    )

    doc.add_heading("2. Daily allowances", level=1)
    doc.add_paragraph(
        "Employees receive a daily meal allowance while travelling. The amount depends on "
        "whether the trip is domestic or international."
    )
    table = doc.add_table(rows=1, cols=3)
    table.style = "Table Grid"
    header = table.rows[0].cells
    header[0].text, header[1].text, header[2].text = "Trip type", "Meal allowance per day", "Incidentals per day"
    for row in (("Domestic", "USD 40", "USD 10"), ("International", "USD 75", "USD 20")):
        cells = table.add_row().cells
        for cell, value in zip(cells, row):
            cell.text = value

    doc.add_heading("3. Hotels", level=1)
    doc.add_paragraph(
        "Hotel costs are reimbursed up to a nightly limit per city: GBP 220 in London, "
        "USD 250 in New York, EUR 180 in Berlin, and USD 150 in any other city."
    )

    doc.add_heading("4. Expense claims", level=1)
    doc.add_paragraph(
        "Submit every expense claim within 30 days after the trip ends, with itemised "
        "receipts for any single cost above USD 25. Claims submitted later than 60 days "
        "after the trip are not reimbursed."
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    return path


if __name__ == "__main__":
    print(f"Saved {build()}")
