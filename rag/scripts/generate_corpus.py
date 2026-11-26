"""Generate the sample document corpus for the RAG application.

Creates PDF, HTML and Markdown documents under rag/corpus/.  These are the
documents used by the evaluation dataset and by manual smoke tests.
"""

from __future__ import annotations

import os

CORPUS_DIR = os.path.join(os.path.dirname(__file__), "..", "corpus")


def _write(path: str, content: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(content)


def generate() -> None:
    # --------------------------- Markdown --------------------------- #
    _write(
        os.path.join(CORPUS_DIR, "employee_handbook.md"),
        """# Acme Corp Employee Handbook

## Leave Policy
Employees are entitled to 20 days of paid annual leave per calendar year.
Leave requests must be submitted at least two weeks in advance through the
HR portal and approved by the line manager. Unused leave may be carried over,
up to a maximum of 5 days into the next year.

## Sick Leave
Employees receive 10 paid sick days per year. A medical certificate is
required for absences longer than three consecutive days.

## Remote Work
Eligible employees may work remotely up to 3 days per week. Remote work
requests must be approved by the department head. Employees working remotely
must be available during core hours (10:00-15:00) and maintain a secure
home workspace.

## Expenses
Business expenses up to $500 per month can be submitted without pre-approval.
Expenses above $500 require pre-approval from the finance department. All
receipts must be uploaded within 30 days of the expense.
""",
    )

    _write(
        os.path.join(CORPUS_DIR, "pricing.md"),
        """# Acme Product Pricing

## Tiers
- Starter: $29 per user per month. Includes up to 5 users, 10 GB storage,
  email support and basic analytics.
- Professional: $79 per user per month. Includes up to 50 users, 100 GB
  storage, priority email support, advanced analytics and SSO.
- Enterprise: $199 per user per month. Unlimited users, 1 TB storage,
  24/7 phone support, custom analytics, dedicated account manager and SLA.

## Discounts
Non-profit organisations receive a 20% discount on all tiers. Annual billing
receives a 15% discount compared to monthly billing.
""",
    )

    # ---------------------------- HTML ---------------------------- #
    _write(
        os.path.join(CORPUS_DIR, "security_policy.html"),
        """<!DOCTYPE html>
<html>
<head><title>Acme Security Policy</title></head>
<body>
<h1>Information Security Policy</h1>
<h2>Data Classification</h2>
<p>All company data is classified into three levels: Public, Internal and
Confidential. Confidential data includes customer records, financial
information and unreleased product designs.</p>
<h2>Access Control</h2>
<p>Access to Confidential data requires multi-factor authentication and
manager approval. Access rights are reviewed quarterly by the security team.</p>
<h2>Incident Response</h2>
<p>Security incidents must be reported to security@acme.example within one
hour of discovery. The incident response team will triage within four hours.</p>
<h2>Remote Work Security</h2>
<p>Devices used for remote work must have full-disk encryption, an updated
operating system and the company endpoint protection agent installed.</p>
</body>
</html>""",
    )

    _write(
        os.path.join(CORPUS_DIR, "faq.html"),
        """<!DOCTYPE html>
<html>
<head><title>Acme FAQ</title></head>
<body>
<h1>Frequently Asked Questions</h1>
<h2>How do I reset my password?</h2>
<p>Visit the self-service portal at https://portal.acme.example/reset or
contact the IT helpdesk.</p>
<h2>How many leave days do I get?</h2>
<p>Employees receive 20 days of paid annual leave per year. See the Employee
Handbook for carry-over rules.</p>
<h2>Is remote work available?</h2>
<p>Eligible employees may work remotely up to 3 days per week with department
head approval.</p>
<h2>What is the expense limit?</h2>
<p>Business expenses up to $500 per month can be submitted without
pre-approval.</p>
</body>
</html>""",
    )

    # ---------------------------- PDF ---------------------------- #
    import fitz  # PyMuPDF

    pdf_path = os.path.join(CORPUS_DIR, "product_overview.pdf")
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "Acme Product Overview\n",
        fontsize=18,
    )
    page.insert_text(
        (72, 110),
        "Acme Insights is a business intelligence platform that connects to "
        "your data sources, transforms raw data into dashboards, and delivers "
        "scheduled reports.\n",
        fontsize=11,
    )
    page.insert_text(
        (72, 150),
        "Key features:\n"
        "• Over 100 pre-built data connectors (SQL, SaaS, flat files).\n"
        "• Drag-and-drop dashboard builder with real-time refresh.\n"
        "• Scheduled email and Slack report delivery.\n"
        "• Role-based access control and audit logging.\n"
        "• SOC 2 Type II certified.\n",
        fontsize=11,
    )
    page.insert_text(
        (72, 260),
        "The Professional tier includes SSO and advanced analytics; the "
        "Enterprise tier adds a dedicated account manager and a 99.9% SLA.",
        fontsize=11,
    )
    doc.save(pdf_path)
    doc.close()
    print(f"Generated corpus in {CORPUS_DIR}")


if __name__ == "__main__":
    generate()
