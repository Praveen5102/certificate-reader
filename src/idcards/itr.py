"""Income Tax Return (ITR) reader for education-loan income checks.

Reads the e-filed return PDF (ITR-1..7, the ITR-U updated return and the ITR-V
acknowledgement) from its own text layer, or OCR for scans / photos.

Figures are taken by their printed item code (B5, C21, D18, E1a ...) or label, and every
total is re-added from its parts: a figure that does not add up is flagged, never fixed
silently. Nothing here guesses: a value that is not printed stays empty.
"""
from __future__ import annotations

import datetime as dt
import re
from typing import Any

from .common import field, finish

AMT = r"-?\d{1,3}(?:,\d{2,3})+(?:\.\d{1,2})?|-?\d+(?:\.\d{1,2})?"
_END = r"(?![\d,%]|/(?!-)|\.\d)"     # '5,00,000/-' is an amount; '12/05' is not
_MONTHS = {m: i + 1 for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"])}
FORM_NAMES = {"ITR1": "ITR-1 (Sahaj)", "ITR2": "ITR-2", "ITR3": "ITR-3", "ITR4": "ITR-4 (Sugam)", "ITR5": "ITR-5",
              "ITR6": "ITR-6", "ITR7": "ITR-7"}
FILED_UNDER = {"139(1)": "Original return, on or before the due date", "139(4)": "Belated return (after the due date)",
               "139(5)": "Revised return", "139(8A)": "Updated return (ITR-U)", "139(9)": "Defective return (in response to notice)",
               "142(1)": "In response to a tax notice", "148": "In response to a reassessment notice",
               "153C": "In response to a search notice", "119(2)(b)": "Filed with condonation of delay"}


def _num(s: str | None) -> float | None:
    if s is None:
        return None
    try:
        v = float(s.replace(",", ""))
    except ValueError:
        return None
    return int(v) if v == int(v) else v


def _date(s: str) -> str:
    """'29-Nov-2026' / '29/11/2026' / '29-11-2026' -> ISO date, '' if none."""
    m = re.search(r"(\d{1,2})[-/ ]([A-Za-z]{3})[A-Za-z]*[-/ ,]+(\d{4})", s or "")
    try:
        if m:
            return dt.date(int(m.group(3)), _MONTHS[m.group(2).upper()], int(m.group(1))).isoformat()
        m = re.search(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})", s or "")
        if m:
            return dt.date(int(m.group(3)), int(m.group(2)), int(m.group(1))).isoformat()
    except (ValueError, KeyError):
        pass
    return ""


class _Text:
    def __init__(self, lines: list[str]):
        t = " ".join(l.strip() for l in lines if l.strip())
        t = re.sub(r"[￾﻿–—]", "-", t).replace("：", ":")
        self.t = re.sub(r"\s+", " ", t)

    def code(self, c: str) -> float | None:
        """Value printed right after an item code ('B5 4,50,000'); the last one wins (codes repeat as labels)."""
        ms = re.findall(rf"(?<![\w(+\-]){re.escape(c)}\s+({AMT}){_END}", self.t)
        return _num(ms[-1]) if ms else None

    def label(self, pat: str, flags=re.I, rowno: bool = True) -> float | None:
        """First amount after a label, skipping a bracketed formula and (rowno) a short row number / code
        ('Total Income 1A 6,00,000', 'Net tax payable 4 0'). '(+) 1,000' / '(-) 500' carry their sign."""
        row = r"(?:(?:[A-Z]?[1-9]\d?[A-Za-z]{0,3}|[ivx]{1,4})\.?\s+(?=\(?[-+]?\)?\s*-?\d))?" if rowno else ""   # rows never number 0
        m = re.search(rf"{pat}(?:\s*\([^)]{{0,120}}\))?(?:\s*\[[^\]]{{0,120}}\])?\s*:?\s+{row}(?:Rs\.?\s*|₹\s*)?(\([+-]\)\s*)?({AMT}){_END}(?!\.\s+[A-Za-z(\[])",   # '8. Gross total' is the next row's number
                      self.t, flags)
        if not m:
            return None
        v = _num(m.group(2))
        return -abs(v) if v is not None and m.group(1) and "-" in m.group(1) else v

    def first(self, *getters) -> tuple[float | None, str]:
        for how, g in getters:
            v = g()
            if v is not None:
                return v, how
        return None, ""

    def find(self, pat: str, flags=re.I, group: int = 1) -> str:
        m = re.search(pat, self.t, flags)
        return m.group(group).strip() if m else ""


def _scrambled_row(t: str, label: str, row: str) -> float | None:
    """Scanned ITR-V: OCR can merge several rows into one line - 'Total Income Net tax payable ... 1A 5 4 6 6,10,000 0 0 0'.
    The row numbers and the values come out in the same order, so the value sits at the position of its row number."""
    m = re.search(rf"{label}[A-Za-z ,()+/-]{{0,160}}?\s((?:(?:\d{{1,2}}[A-Z]?)\s+){{2,8}})((?:(?:{AMT}){_END}\s*){{2,8}})", t)
    if not m:
        return None
    rows = m.group(1).split()
    vals = re.findall(rf"({AMT}){_END}", m.group(2))
    if row in rows and len(vals) >= len(rows):
        return _num(vals[rows.index(row)])
    return None


def _mask_account(n: str) -> str:
    return "X" * max(0, len(n) - 4) + n[-4:] if n else ""


def _other_document(T: _Text, checks: dict) -> dict[str, Any] | None:
    """Business papers that come with ITRs but are not returns: the GST registration certificate and the
    tax preparer's balance sheet. Read their key details so the officer still gets something useful."""
    t, up = T.t, T.t.upper()
    review = {"status": "manual_required", "fields_requiring_review": [], "reasons": {}}
    if re.search(r"ASSESSMENT\s*YEAR|ASST\.?\s*YEAR|ITR[-\s]?[1-7V]\b|RETURN\s+OF\s+INCOME|FORM\s*(?:NO\.?\s*)?16\b", up):
        return None      # a return (or Form 16) with business papers attached: read the return
    if re.search(r"GST\s*REG-?\s*06|REGISTRATION\s+CERTIFICATE.{0,200}GSTIN|FORM\s+GST\s+REG", up):
        d = {"gstin": T.find(r"(?:Registration Number|GSTIN)\s*:?\s*(\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z])"),
             "legal_name": T.find(r"Legal Name\s+(.+?)\s+(?:\d\.\s*)?Trade Name"),
             "trade_name": T.find(r"Trade Name,?\s*if any\s+(.+?)\s+(?:\d\.\s*Constitution|GSTIN|Annexure|Constitution)"),
             "constitution": T.find(r"Constitution of Business\s+([A-Za-z ]+?)\s+\d\.\s"),
             "registered_since": _date(T.find(r"Date of Liability\s+(\d{2}/\d{2}/\d{4})")),
             "registration_type": T.find(r"Type of Registration\s+([A-Za-z ]+?)\s+\d\.\s"),
             "address": T.find(r"Address of Principal Place of\s*Business\s+(.+?)\s+\d\.\s*Date of Liability"),
             "valid_to": T.find(r"Period of Validity\s+From\s+\S+\s+To\s+(\S+)")}
        d = {k: v for k, v in d.items() if v}
        bits = [f"GSTIN {d['gstin']}" if d.get("gstin") else "", d.get("trade_name") or d.get("legal_name", ""),
                d.get("constitution", ""), f"registered since {d['registered_since']}" if d.get("registered_since") else ""]
        return {"document_type": "gst_registration", "title": "GST registration certificate (not an income tax return)",
                "fields": {k: field(v, "printed text") for k, v in d.items()}, "checks": checks, "flags": [], "review": review,
                "notes": "GST registration certificate: " + ", ".join(b for b in bits if b) +
                         ". It proves the business is registered, not its income - upload the ITR for income."}
    if re.search(r"BALANCE\s+SHEET\s+AS\s+(?:ON|AT)", up):
        tot = re.findall(rf"\bTOTAL\s+({AMT}){_END}", t, re.I)
        loans = [_num(x) for x in re.findall(rf"(?:SECURED|UNSECURED|TERM|VEHICLE|BUSINESS|BANK)\s+LOANS?[A-Za-z ()]{{0,40}}?\s+({AMT}){_END}", t, re.I)]
        d = {"prepared_for": T.find(r"^(.+?)\s+(?:\S+\s+){0,12}?BALANCE\s+SHEET", re.I),
             "as_on": T.find(r"BALANCE\s+SHEET\s+AS\s+(?:ON|AT)\s+(\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]+,?\s+\d{4}|\d{1,2}[-/.]\d{1,2}[-/.]\d{4})", re.I),
             "balance_sheet_total": _num(tot[-1]) if tot else None,
             "loans_shown": sum(x for x in loans if x) if any(loans) else None,
             "sundry_debtors": T.label(r"SUNDRY DEBTORS"), "cash_at_bank": T.label(r"CASH AT BANK"),
             "cash_in_hand": T.label(r"CASH IN HAND(?:\s+CASH IN HAND)?")}
        d = {k: v for k, v in d.items() if v not in (None, "")}
        return {"document_type": "balance_sheet", "title": "Balance sheet (not an income tax return)",
                "fields": {k: field(v, "printed text") for k, v in d.items()}, "checks": checks, "flags": [], "review": review,
                "notes": "A balance sheet prepared by the tax preparer, not the filed return. Upload the ITR or its acknowledgement for income."}
    return None


def extract_itr_text(lines: list[str], source: str) -> dict[str, Any]:
    T = _Text(lines)
    t = T.t
    up = t.upper()
    fields: dict[str, dict] = {}
    flags: dict[str, str] = {}
    checks: dict[str, Any] = {"text_source": source}
    other = _other_document(T, checks)
    if other:
        return other
    if not re.search(r"INCOME\s*TAX|ITR[-\s]?[1-7V]|ASSESSMENT\s*YEAR|STATEMENT\s+OF\s+INCOME|COMPUTATION\s+OF|ASST\.?\s*YEAR|\bA\.Y\.", up):
        return {"document_type": "unknown", "fields": {}, "checks": checks, "flags": [],
                "review": {"status": "manual_required", "fields_requiring_review": [], "reasons": {}},
                "notes": "This does not look like an Income Tax Return. Upload the ITR PDF from the e-filing portal."}

    # ---------------------------------------------------------------- what return this is
    is_u = bool(re.search(r"UPDATED\s+RETURN|ITR[-\s]?U\b", up))
    is_ack = bool(re.search(r"ACKNOWLEDGEMENT", up) and re.search(r"ITR[-\s]?V\b|RETURN\s+ACKNOWLEDGEMENT|VERIFICATION\s+FORM", up))
    is_f16 = bool(re.search(r"FORM\s*NO\.?\s*16\b", up))
    # which ITR form: the form's own header / 'Form Number' first; the ITR-V lists every form in its heading
    m = re.search(r"Form Number\s*:?\s*ITR[-\s]?([1-7])", t, re.I) or re.search(r"\bFORM\s+ITR[-\s]?([1-7])\b", t) \
        or re.search(r"choose the ITR form.*?\bITR[-\s]?([1-7])\b", t, re.I) or re.search(r"Return\s+Form\s*:?\s*ITR[-\s]?([1-7])", t, re.I)
    if m:
        base = f"ITR{m.group(1)}"
    else:
        forms = re.findall(r"\bITR[-\s]?([1-7])\b", re.sub(r"\[Where the data.*?verified\]", " ", up))
        base = f"ITR{max(set(forms), key=forms.count)}" if forms else ""
    form = FORM_NAMES.get(base, base) or ("ITR-V acknowledgement" if is_ack else "")
    is_form = bool(re.search(r"PART\s*A\s*-?\s*GENERAL\s*INFORMATION|PART\s*B\s*-?\s*GROSS\s*TOTAL\s*INCOME", t, re.I))
    is_comp = bool(re.search(r"Statement\s+of\s+(?:Total\s+)?Income|Computation\s+of\s+(?:Total\s+|Taxable\s+)?Income", t, re.I)
                   or re.search(r"INCOME\s+FROM\s+(?:BUSINESS|SALARY|OTHER\s+SOURCES)\s*:.{0,400}?GROSS\s+TOTAL\s+INCOME", up))
    is_full = is_form or is_comp
    if is_u:
        form = f"{form} with ITR-U (updated return)" if form else "ITR-U (updated return)"
    if is_ack and not is_full:
        form = f"{form} - acknowledgement (ITR-V)" if form else "ITR-V acknowledgement"
    if is_comp and not is_form:
        form = f"{form} + computation of income (by tax preparer)" if form else "Computation of income (by tax preparer)"
    if is_f16:
        form = f"{form} + Form 16" if form else "Form 16 (salary TDS certificate)"
    is_challan = bool(re.search(r"CHALLAN\s+RECEIPT|ITNS\s*NO", up))
    if is_challan:
        form = f"{form} + tax payment challan" if form else "Income tax payment challan (not a return)"
    fields["itr_form"] = field(form, "printed text" if form else "not found")
    ay = (T.find(r"Assessment\s*Year\s*:?\s*(\d{4}\s*-\s*\d{2,4})") or T.find(r"Asst\.?\s*year\s*:?\s*(\d{4}\s*-\s*\d{2,4})")
          or T.find(r"\bA\.?\s?Y\.?\s*:?\s*(\d{4}\s*-\s*\d{2,4})")
          # scans: the year can land after the heading's list of forms ('Assessment Year ITR-4(SUGAM), ... ITR-7 2025-26')
          or T.find(r"Assessment\s*Year.{0,140}?\b(20\d{2}\s*-\s*\d{2}(?:\d{2})?)\b")
          or T.find(r"ACKNOWLEDGEMENT\s+Assessment\b.{0,240}?\bYear\b.{0,160}?\b(20\d{2}\s*-\s*\d{2})\b")
          # scans: '... ITR-7 filed and verified] 2026-27 Year' - the year lands before the word Year
          or T.find(r"ACKNOWLEDGEMENT\s+Assessment\b.{0,300}?\b(20\d{2}\s*-\s*\d{2})\s+Year\b")).replace(" ", "")
    if re.fullmatch(r"\d{4}-\d{4}", ay):
        ay = ay[:5] + ay[-2:]
    fields["assessment_year"] = field(ay, "printed text" if ay else "not found")
    years = sorted({f"{a}-{b[-2:]}" for a, b in re.findall(r"Assessment\s*Year\s*:?\s*(20\d{2})\s*-\s*(\d{2}(?:\d{2})?)\b", t, re.I)
                    if int(b[-2:]) == (int(a) + 1) % 100}, reverse=True)
    if ay and len(years) > 1:
        flags["assessment_year"] = (f"this file has returns for {len(years)} years ({', '.join(years)}) - the figures shown are "
                                    f"for AY {ay}; upload each year as a separate file to read every year")
    fy = ""
    if ay:
        y = int(ay[:4])
        fy = f"{y - 1}-{str(y)[2:]}"
    fields["financial_year"] = field(fy, "from the assessment year" if fy else "not found")
    u = re.search(r"(139\((?:1|4|5|8A|9)\)|142\(1\)|153C|119\(2\)\(b\)|\b148\b)\s*-\s*([A-Za-z ,]{3,40}?)(?=\s*\(|\s*$|\s+\()", t)
    if not u:
        u = re.search(r"(?:Filed\s*u/s|Filed\s+under\s+section)\s*:?\s*(139\((?:1|4|5|8A|9)\)|142\(1\)|148|153C)()", t, re.I)
    if u:
        sec = u.group(1)
    elif is_u:
        sec = "139(8A)"
    else:
        sec = ""
    fields["filed_under"] = field(f"u/s {sec} - {FILED_UNDER.get(sec, '')}".strip(" -") if sec else "",
                                  "printed text" if u else ("ITR-U form" if sec else "not found"))
    ack = T.find(r"Acknowledg(?:e)?ment\s*(?:Number|No\.?)\s*:?\s*(\d{12,16})")
    fields["acknowledgement_number"] = field(ack, "printed text" if ack else "not found")
    fd = _date(T.find(r"Date\s+of\s+filing\s*:?\s*([0-9]{1,2}[-/ ][A-Za-z0-9]{2,9}[-/ ,]+\d{4})"))
    fd_src = "printed text"
    if not fd:
        fd = _date(T.find(r"(?:submitted|transmitted)\s+electronically\s+on\s+(\d{1,2}-[A-Za-z]{3}-\s?\d{4})").replace(" ", ""))
        fd_src = "date the return was transmitted"
    if not fd:
        fd = _date(T.find(r"VERIFICATION.*?Date\s*:?\s*(\d{1,2}[-/][A-Za-z0-9]{2,3}[-/]\d{4})"))
        fd_src = "verification date"
    fields["filing_date"] = field(fd, fd_src if fd else "not found")
    prev = T.find(r"Whether return previously filed for this assessment year\?\s*(Yes|No)\b")
    if prev:
        fields["original_return_filed"] = field(prev, "printed text")
    ver = re.search(r"verified by\s+(.+?)\s+having PAN\s+([A-Z]{5}\d{4}[A-Z])\s+o\s?n\s+(\d{1,2}-[A-Za-z]{3}-\s?\d{4}).{0,160}?"
                    r"(?:generated through|using)\s+(.+?)\s+mode", t, re.I)
    if ver:
        fields["e_verified"] = field(f"Yes, on {_date(ver.group(3).replace(' ', ''))} via {ver.group(4).strip()}", "acknowledgement")
    elif is_ack:
        fields["e_verified"] = field("Not shown - check the return is verified (an unverified return is not valid)", "acknowledgement")
    reason = T.find(r"Reason for Updating Income\s*(?:1\s+2\s+)?1\s+(.+?)\s*\(A11\)")
    if reason:
        fields["reason_for_update"] = field(reason, "printed text")

    # ---------------------------------------------------------------- who
    pan = T.find(r"PAN of (?:the )?Employee(?:/Specified senior citizen)?\s*:?\s*([A-Z]{5}[0-9]{4}[A-Z])") \
        or T.find(r"(?:\bPAN|Permanent\s+Account\s+Number)\s*(?:\([^)]*\))?\s*:?\s*([A-Z]{5}[0-9]{4}[A-Z])\b") \
        or T.find(r"\b([A-Z]{3}P[A-Z]\s?[0-9]{4}\s?[A-Z])\b").replace(" ", "")
    # a person's PAN has P as its 4th letter; employers / banks in the file (C, F, T ...) are not the taxpayer
    people = sorted(set(re.findall(r"\b([A-Z]{3}P[A-Z][0-9]{4}[A-Z])\b", t)))
    fields["pan"] = field(pan.upper(), "printed text" if pan else "not found")
    if pan and len(people) > 1:
        flags["pan"] = f"more than one person's PAN in the file: {', '.join(people)} - check all pages are the same taxpayer's"
    if ver and pan and ver.group(2) != pan.upper():
        flags["pan"] = f"verified with PAN {ver.group(2)}, but the return is for {pan.upper()}"
    if pan and len(pan) == 10 and pan[3] != "P":
        flags.setdefault("pan", f"PAN {pan} is not an individual's PAN (4th letter {pan[3]})")
    name = ""
    m = re.search(r"First Name\s+(.+?)\s*\(A2\)\s*Middle Name\s*(.*?)\s*\(A3\)\s*Last Name\s+(.+?)\s*\(A4\)", t)
    if m:
        name = " ".join(x for x in m.groups() if x).strip()
    name = name or T.find(r"\(A2\)\s*Name\s+([A-Za-z .]+?)\s*\(A3\)") \
        or T.find(r"\bName\s*:?\s+([A-Za-z][A-Za-z .]{2,60}?)\s+(?:Address|PAN|Status|Flat|Assessment|Form)\b") \
        or T.find(r"Name and address of the Employee(?:/Specified senior citizen)?\s+([A-Z][A-Z .]{2,60}?)\s+(?=\d|[A-Z]-|,)")
    name = name or T.find(r"\bI,\s*([A-Za-z .]+?)\s+(?:son|daughter|s/o|d/o)")
    fields["name"] = field(re.sub(r"\s+", " ", name).strip(), "printed text" if name else "not found")
    father = T.find(r"\bI,\s*[A-Za-z .]+?\s+son\s*/?\s*daughter\s+of\s+([A-Za-z .]+?)\s+solemnly")
    if father:
        fields["father_name"] = field(father, "verification")
    dob = _date(T.find(r"Date of Birth(?:/Formation)?\s*(?:\(DD/MM/YYYY\))?\s*:?\s*(\d{1,2}/\d{1,2}/\d{4})"))
    if dob:
        fields["date_of_birth"] = field(dob, "printed text")
    aad = T.find(r"Aadhaar\s+(?:Number|No\.?)[^0-9x]{0,80}?([0-9x]{4}\s?[0-9x]{4}\s?(\d{4}))\b", re.I, 2)
    if aad:
        fields["aadhaar_last4"] = field(f"XXXX XXXX {aad}", "printed text (masked)")
    status = T.find(r"\(A15\)\s*Status\s+(\w+)") or T.find(r"\bStatus\s*:?\s+(Individual|HUF|Firm|Company|AOP|BOI)\b")
    if status:
        fields["taxpayer_status"] = field(status, "printed text")
    city = T.find(r"Town/City/District\s+([A-Za-z .]+?)\s*\(A11\)")
    state = T.find(r"\(A11\)\s*State\s+\d*-?\s*([A-Za-z ]+?)\s*\(A12\)")
    pin = T.find(r"PIN\s*Code(?:/ZIP\s*Code)?\s*:?\s*(\d{6})")
    addr = ", ".join(x for x in (city.title(), state.title(), pin) if x)
    if addr:
        fields["city_state_pin"] = field(addr, "printed text")
    emp = T.find(r"Nature of employment\s+([A-Za-z\- ]+?)(?=\s*\(A20\)|\s+\(|$)")
    if emp:
        fields["nature_of_employment"] = field(emp.strip(), "printed text")

    # ---------------------------------------------------------------- income
    itr4 = base == "ITR4"
    sal, _ = T.first(("B2", lambda: T.code("B2") if itr4 else None),
                     ("label", lambda: T.label(r"Income chargeable under the head ['‘’]?Salaries['‘’]?(?:\s*\([^)]*\))?\s*(?:B\d)?")),
                     ("label", lambda: T.label(r"Income from Salary")))
    hp, _ = T.first(("B3", lambda: T.code("B3") if itr4 else None),
                    ("B3", lambda: _num(T.find(rf"head\s*.House Property.{{0,320}}?ITR\s*-?\s*\d(?:/\d)?\s*\.\s*({AMT}){_END}"))),
                    ("label", lambda: T.label(r"Income chargeable under the head ['‘’]?House Property['‘’]?.{0,250}?(?=B3\s)")),
                    ("label", lambda: T.label(r"Income from house property")))
    bus, _ = T.first(("B1", lambda: T.code("B1") if itr4 else None), ("E8", lambda: T.code("E8") if itr4 else None),
                     ("label", lambda: T.label(r"Income from Business (?:&|or|and) Profession")),
                     ("label", lambda: T.label(r"Profits and gains (?:from|of) business or profession")),
                     # tax preparer's computation sheets
                     ("computation", lambda: T.label(r"Net Profit Declared u/s\.?\s*44AD(?:A)?(?: of the I\.?\s?T\.? Act,?\s*1961)?,?")),
                     ("computation", lambda: T.label(r"Net (?:Profit|Income)(?: from (?:the )?business)? as per (?:the )?Profit\s*(?:&|and)\s*Loss\s*(?:a/c|Account)\.?(?:\s*Enclosed)?")),
                     ("computation", lambda: _num(T.find(rf"PRESUMPTIVE INCOME DECLARED U/S\s*44AD\s+OF RS\.?\s*(?:{AMT}).{{0,120}}?\bTOTAL\s+({AMT}){_END}"))),
                     ("computation", lambda: T.label(r"Business Income Deemed To Be Declared? @\s*\d+(?:\.\d+)?\s*%\s*of Rs\.?\s*[\d,]+(?:/-)?", rowno=False)),
                     ("profit & loss account", lambda: T.label(r"\bTo Net Profit", rowno=False) if is_comp else None))
    cg, _ = T.first(("label", lambda: T.label(r"Income from Capital Gains")), ("label", lambda: T.label(r"Capital gains")))
    def _oth_subtotal():
        # 'INCOME FROM OTHER SOURCES : Interest Received: Savings Bank Interest 200 Interest on Loans 40,000 40,200 Gross Total Income'
        blk = T.find(r"INCOME FROM OTHER SOURCES\s*:\s*([A-Za-z][^:]{0,40}:.{0,260}?)Gross Total Income")
        vals = re.findall(rf"({AMT}){_END}", blk)
        return _num(vals[-1]) if vals else None
    oth, _ = T.first(("B4", lambda: T.code("B4") if itr4 else None), ("label", lambda: T.label(r"Income from Other Sources")),
                     ("computation", _oth_subtotal),
                     ("computation", lambda: T.label(r"Income chargeable under the head\s*[\"“”']?Other Sources[\"“”']?")),
                     ("computation", lambda: T.label(r"(?<!Accrued )Interest income(?=\s+\d)")),
                     # only inside the computation, right before its gross total (26AS / AIS pages list interest too)
                     ("computation", lambda: _num(T.find(rf"(?:Income from Savings Bank Interest|Interest (?:From|on) Savings? (?:banks?|Account)(?: Account)?)"
                                                         rf"\s*:?\s*({AMT}){_END}.{{0,160}}?GROSS TOTAL INCOME"))))
    if bus is None:
        bus = T.label(r"Income chargeable under the head\s*[\"“”']?Business (?:and|&) Profession[\"“”']?")
    gti, gti_how = T.first(("Part B (B5)", lambda: T.code("B5") if itr4 else None),
                           ("printed text", lambda: T.label(r"Gross Total Income")))
    ded, _ = T.first(("label", lambda: T.label(r"Total deductions(?:\s*\(Add items[^)]*\))")),
                     ("label", lambda: T.label(r"Less:?\s*Deductions(?:\s*\(Chapter VI-?A\))?(?:\s*u/s\s*\w+(?:\s*\([^)]*\))?)?(?=\s+-?\d)")),
                     ("label", lambda: T.label(r"Total Deductions(?: under Chapter VI-?A)?")))
    heads = {"salary": sal, "house_property": hp, "business_profession": bus, "capital_gains": cg, "other_sources": oth}

    # taxable total income. Full ITR-4: 'C21 Taxable Total Income (B5 - C20) 0 0 0 4,50,000' - other columns sit
    # in between, so take the one that equals B5 - deductions (rounded to 10 u/s 288A)
    want = round((gti - (ded or 0)) / 10) * 10 if gti is not None else None
    ti, ti_how, m_ti = None, "", []
    m = re.search(rf"Taxable Total Income\s*(?:\([^)]*\))?\s*(?:Note:.{{0,200}}?said income\.\s*)?((?:(?:{AMT}){_END}\s*)+)", t, re.I)
    if m:
        nums = [_num(x) for x in re.findall(rf"({AMT}){_END}", m.group(1))]
        ti = want if want is not None and want in nums else nums[-1]
        m_ti = nums[:-1]
        ti_how = "Part C (taxable total income)"
    if ti is None:
        ti, ti_how = T.first(
            ("ITR-U: total income as per updated return", lambda: T.label(r"Total income as per (?:Part C|Part-?\s?BTI)[^0-9]{0,120}?instruction\)\s*2", rowno=False)),
            ("ITR-U acknowledgement", lambda: T.label(r"Total Income as per Updated return")),
            ("computation: gross taxable income", lambda: T.label(r"Gross Taxable Income")),
            ("computation: rounded off u/s 288A", lambda: T.label(r"Round(?:ed)?\s*off\s*u/s\s*288\s?A", rowno=False)),
            ("Form 16: total taxable income", lambda: T.label(r"Total taxable income")),
            ("Form 16: net taxable income", lambda: T.label(r"Net Taxable Income\s*\(Total Income\)\s*(?:\([\d\s-]+\))?\s*(?:Rounded (?:off )?(?:to )?(?:the )?nearest 10 rupees)?", rowno=False)),
            ("ITR-V: total income", lambda: T.label(r"(?<!Adjusted )(?<!Gross )(?<!additional )(?<!Accreted )Total Income(?! as per)(?! under)(?! Field)(?!\s*\[)")),
            ("ITR-V scan: row 1A (rows merged by OCR - check)", lambda: _scrambled_row(t, r"Total Income", "1A")))
    if ti is None and gti is not None:
        ti, ti_how = want, "calculated: gross total income - deductions"
        flags["taxable_total_income"] = "not printed clearly - calculated from gross total income minus deductions"
    # an ITR-V followed by the full form in one PDF: both must show the same total income
    if is_ack and is_full and ti is not None:
        v_ack = T.label(r"(?<!Adjusted )(?<!Gross )(?<!additional )(?<!Accreted )Total Income(?! as per)(?! under)(?! Field)(?!\s*\[)") \
            if not is_u else T.label(r"Total Income as per Updated return")
        if v_ack is not None:
            checks["acknowledgement_matches_return"] = abs(v_ack - ti) <= 10
            if not checks["acknowledgement_matches_return"]:
                flags["taxable_total_income"] = f"the acknowledgement shows total income {v_ack:,} but the return shows {ti:,}"
    if gti is None and is_ack and not is_full:
        gti_how = "not printed on the ITR-V acknowledgement (it shows total income only)"
    fields["gross_total_income"] = field(gti, gti_how if gti is not None else (gti_how or "not found"))
    fields["total_deductions"] = field(ded, "printed text" if ded is not None else "not printed")
    fields["taxable_total_income"] = field(ti, ti_how or "not found")
    base_inc = gti if gti else ti
    fields["monthly_income"] = field(round(base_inc / 12) if base_inc else None,
                                     ("gross total income / 12" if gti else "total income / 12") if base_inc else "not found")

    # source of income from the heads that have income
    src = []
    if sal:
        src.append("Salaried")
    if bus:
        e4 = T.code("E4") if itr4 else None
        e2c = T.code("E2c") if itr4 else None
        e7 = T.code("E7") if itr4 else None
        if e4 and not e2c:
            src.append("Self-employed professional (44ADA)")
        elif e7 and not e2c:
            src.append("Transport business (44AE)")
        else:
            src.append("Self-employed business" + (" (44AD presumptive)" if e2c else ""))
    if hp:
        src.append("Rent (house property)")
    if cg:
        src.append("Capital gains")
    if oth:
        src.append("Other sources (interest etc.)")
    fields["source_of_income"] = field(", ".join(src), "income heads" if src else "not found")

    # ---------------------------------------------------------------- business (Schedule BP, ITR-4)
    business: dict[str, Any] = {}
    if itr4 or re.search(r"44AD|44ADA|Gross Turnover", t, re.I):
        bm = re.search(r"Name of Business Business code Description\s*\(1\)\s*\(2\)\s*\(3\)\s*\(4\)\s*1\s+(.+?)\s+(\d{5})\s*-\s*(.+?)\s+(?=E1\b|E3\b|E5\b|COMPUTATION)", t)
        if bm:
            business = {"business_name": bm.group(1).strip(), "business_code": bm.group(2), "nature_of_business": bm.group(3).strip()}
        e1 = T.label(r"Gross Turnover or Gross Receipts.{0,260}?\bE1\b[^0-9]{0,40}?\bi") or \
            _num(T.find(rf"Gross Turnover or Gross Receipts.{{0,300}}?\bi\s+({AMT}){_END}"))
        e1a, e1b, e1c = T.code("E1a"), T.code("E1b"), T.code("E1c")
        if e1 is None and e1a is None and e1b is None:
            # tax preparer's computation: 'Presumptive profits u/s 44AD ... A/c payee modes ... 1,00,000 28 30,000 / Cash 15,00,000 50.9 8,00,000'
            sch = T.find(r"Presumptive profits u/s 44AD\s+Turnover\s*/\s*%\s*Receipts(.{0,600}?)(?:Schedule\s+\d|$)")
            for mode, rec in re.findall(rf"(A/c payee modes.{{0,40}}?|Digital.{{0,30}}?|Bank.{{0,30}}?|Cash|Other)\s+({AMT}){_END}\s+\d{{1,3}}(?:\.\d+)?\s+{AMT}", sch, re.I):
                if not rec:
                    continue
                if mode.lower().startswith("cash"):
                    e1b = (e1b or 0) + _num(rec)
                else:
                    e1a = (e1a or 0) + _num(rec)
        parts = [x for x in (e1a, e1b, e1c) if x is not None]
        if e1 is None and parts:
            e1 = sum(parts)
        business |= {"turnover": e1, "turnover_bank": e1a, "turnover_cash": e1b, "turnover_other": e1c,
                     "presumptive_income_6pct": T.code("E2a"), "presumptive_income_8pct": T.code("E2b"),
                     "presumptive_income_44ad": T.code("E2c"), "professional_receipts_44ada": T.code("E3"),
                     "professional_income_44ada": T.code("E4"), "business_income": T.code("E8"),
                     "gst_turnover": T.code("E10")}
        gstin = T.find(r"\b(\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z])\b", 0)
        if gstin:
            business["gstin"] = gstin
        if e1 and parts and abs(sum(parts) - e1) > 2:
            flags["business_turnover"] = f"turnover {e1:,} is not bank + cash + other receipts ({sum(parts):,})"
        checks["turnover_adds_up"] = bool(e1 and parts and abs(sum(parts) - e1) <= 2) if parts else None
        if e1 and e1b is not None:
            business["cash_share_percent"] = round(100 * e1b / e1, 1)
        inc = business.get("presumptive_income_44ad") or business.get("business_income")
        if e1 and inc:
            business["profit_margin_percent"] = round(100 * inc / e1, 1)
        if e1a is not None and business.get("presumptive_income_6pct") is not None:
            ok = business["presumptive_income_6pct"] + 1 >= 0.06 * e1a and \
                (e1b is None or (business.get("presumptive_income_8pct") or 0) + 1 >= 0.08 * ((e1b or 0) + (e1c or 0)))
            checks["presumptive_minimum_met"] = ok
            if not ok:
                flags["business_income"] = "business income declared is below the 6% / 8% minimum of section 44AD"
        e2 = [business.get("presumptive_income_6pct"), business.get("presumptive_income_8pct"), business.get("presumptive_income_44ad")]
        if None not in e2:
            checks["presumptive_income_adds_up"] = abs(e2[0] + e2[1] - e2[2]) <= 2
    business = {k: v for k, v in business.items() if v not in (None, "")}
    turn_src = "Schedule BP (E1)"
    if business.get("turnover") is None and is_comp:
        # the tax preparer's profit & loss account: 'By Gross Receipts 15,00,000' / 'By Sales 12,00,000'
        pl = T.label(r"\bBy (?:Gross )?(?:Receipts|Sales|Turnover)(?: from (?:business|operations))?")
        if pl:
            business["turnover"], turn_src = pl, "profit & loss account (receipts)"
            inc = bus
            if inc:
                business["profit_margin_percent"] = round(100 * inc / pl, 1)
    fields["business_turnover"] = field(business.get("turnover"), turn_src if business.get("turnover") is not None else "not printed")

    # ---------------------------------------------------------------- balance sheet (ITR-4 E11-E25)
    bs = {}
    for k, c in [("own_capital", "E11"), ("secured_loans", "E12"), ("unsecured_loans", "E13"), ("advances", "E14"),
                 ("sundry_creditors", "E15"), ("other_liabilities", "E16"), ("total_liabilities", "E17"),
                 ("fixed_assets", "E18"), ("inventories", "E19"), ("sundry_debtors", "E20"), ("bank_balance", "E21"),
                 ("cash_in_hand", "E22"), ("loans_and_advances_given", "E23"), ("other_assets", "E24"), ("total_assets", "E25")]:
        v = T.code(c) if itr4 else None
        if v is not None:
            bs[k] = v
    loans = None
    if "secured_loans" in bs or "unsecured_loans" in bs:
        loans = bs.get("secured_loans", 0) + bs.get("unsecured_loans", 0)
    fields["existing_business_loans"] = field(loans, "balance sheet: secured + unsecured loans (E12 + E13)" if loans is not None else "not printed")
    if bs:
        liab = sum(bs.get(k, 0) for k in ("own_capital", "secured_loans", "unsecured_loans", "advances", "sundry_creditors", "other_liabilities"))
        assets = sum(bs.get(k, 0) for k in ("fixed_assets", "inventories", "sundry_debtors", "bank_balance", "cash_in_hand",
                                            "loans_and_advances_given", "other_assets"))
        checks["balance_sheet_balances"] = bs.get("total_liabilities") == bs.get("total_assets") and \
            abs(liab - bs.get("total_liabilities", liab)) <= 2 and abs(assets - bs.get("total_assets", assets)) <= 2
        if not checks["balance_sheet_balances"]:
            flags["balance_sheet"] = (f"the business balance sheet in this return does not balance: capital + liabilities "
                                      f"Rs {bs.get('total_liabilities', liab):,} vs assets Rs {bs.get('total_assets', assets):,} - "
                                      "figures may be filled in loosely; rely on the bank statement")

    # ---------------------------------------------------------------- tax (Part D in ITR-4; labels elsewhere)
    def tx(code: str, *labels: str):
        getters = [(code, lambda: T.code(code) if itr4 else None)] + [("label", (lambda p=p: T.label(p))) for p in labels]
        return T.first(*getters)[0]
    tax = {
        "tax_on_total_income": tx("D1", r"Tax payable on total income", r"(?<!Surcharge on )Tax on total income"),
        "rebate_87a": tx("D2", r"Rebate u/s 87A(?:\s*\([^)]*\))?"),
        "tax_after_rebate": tx("D3", r"Tax payable after Rebate", r"Tax after rebate"),
        "cess": tx("D4", r"Health and Education Cess.{0,30}?\(D3\)"),
        "total_tax_and_cess": tx("D5", r"Total Tax,? and Cess"),
        "interest_234a": tx("D8", r"Total Interest u/s 234A"), "interest_234b": tx("D9", r"Total Interest u/s 234B"),
        "interest_234c": tx("D10", r"Total Interest u/s 234C"),
        "late_filing_fee_234f": tx("D11", r"(?<!default in furnishing return of income )Fee u/s 234F",
                                   r"Fee for default in furnishing return of income u/s 234F"),
        "total_tax_fee_interest": tx("D12", r"Total Tax, Fee and Interest", r"Total tax,? interest and fee payable"),
        "advance_tax": tx("D13", r"Total Advance Tax Paid"), "self_assessment_tax": tx("D14", r"Total Self-Assessment Tax Paid"),
        "tds": tx("D15", r"Total TDS Claimed", r"TDS\s*/\s*TCS"), "tcs": tx("D16", r"Total TCS Collected"),
        "total_taxes_paid": tx("D17", r"Total Taxes Paid", r"(?<!Total )Taxes Paid"),
        "amount_payable": tx("D18", r"Amount payable(?=\s*\(D12)"),
        "refund": tx("D19", r"Refund(?=\s*\(D17)", r"Refund Due"),
        # ITR-V acknowledgement rows
        "net_tax_payable": T.label(r"(?<!Additional )Net tax payable(?!\s*\(17)"),
        "interest_and_fee": T.label(r"Interest and Fee Payable"),
        "itrv_payable_or_refund": T.label(r"\(\+\)\s*Tax Payable\s*/\s*\(-\)\s*Refundable"),
    }
    if is_u:     # updated return: the full ITR-U part B and its acknowledgement use different row numbers
        tax |= {"itr_u_additional_tax": T.label(r"Additional income-tax liability on updated income"),
                "itr_u_net_payable": T.label(r"(?<!Total )Net amount payable"),
                "itr_u_tax_paid_140b": T.label(r"Tax paid u/s 140B"),
                "itr_u_tax_due": T.label(r"Tax due(?=\s*\(\d+\s*-\s*\d+\))"),
                "itr_u_amount_payable": T.label(r"Amount payable \(\+\) / Refundable \(-\) as per Updated return")}
    tax = {k: v for k, v in tax.items() if v is not None}
    tar = tax.get("tax_after_rebate")
    fields["tax_after_rebate"] = field(tar, "tax after 87A rebate" if tar is not None else "not printed")
    if tar is None and "net_tax_payable" in tax:
        fields["tax_after_rebate"] = field(tax["net_tax_payable"], "ITR-V: net tax payable")
    fee = tax.get("late_filing_fee_234f")
    fields["late_filing_fee"] = field(fee, "fee u/s 234F" if fee is not None else "not printed")
    if fee is None and "interest_and_fee" in tax:
        fields["late_filing_fee"] = field(tax["interest_and_fee"], "ITR-V: interest and fee payable (234F fee + interest)")
    if is_u and "itr_u_tax_due" in tax:
        due, due_src = tax["itr_u_tax_due"], "ITR-U: net amount payable - tax paid u/s 140B"
    elif "amount_payable" in tax:
        due, due_src = tax["amount_payable"], "amount payable (D18)"
    elif "itrv_payable_or_refund" in tax:
        due, due_src = max(0, tax["itrv_payable_or_refund"]), "ITR-V: (+) tax payable / (-) refundable"
        if tax["itrv_payable_or_refund"] < 0:
            tax.setdefault("refund", -tax["itrv_payable_or_refund"])
    else:
        due, due_src = None, "not printed"
    fields["outstanding_tax_due"] = field(due, due_src)
    if tax.get("refund"):
        fields["refund_due"] = field(tax["refund"], "refund")

    # ---------------------------------------------------------------- Form 16 (salary TDS certificate from the employer)
    form16: dict[str, Any] = {}
    if is_f16:
        tot = re.search(rf"Total \(Rs\.\)\s+({AMT}){_END}\s+({AMT}){_END}\s+({AMT}){_END}", t)
        per = [_date(d) for d in re.findall(r"(\d{2}-[A-Za-z]{3}-\d{4})", T.find(r"Period with the Employer(.{0,60})"))]
        form16 = {
            "employer": re.sub(r"\s+", " ", T.find(r"Name and address of the Employer(?:/Specified Bank)?\s+(?:Name and address of the Employee(?:/Specified senior citizen)?\s+)?(.+?)\s+(?=[A-Z0-9/#,.-]*\d)")).strip(" ,"),
            "employer_tan": T.find(r"TAN of (?:the )?(?:Deductor|Employer)\s*:?\s*([A-Z]{4}\d{5}[A-Z])"),
            "period_from": min(per) if per else "", "period_to": max(per) if per else "",
            "salary_paid": _num(tot.group(1)) if tot else None, "tax_deducted": _num(tot.group(2)) if tot else None,
            "salary_17_1": T.label(r"Salary as per provisions contained in section 17\s*\(1\)", rowno=False),
            "gross_total_income": T.label(r"Gross total income(?=\s*\(\d+\s*\+\s*\d+\))"),
            "taxable_income": T.label(r"Total (?:taxable )?income(?=\s*\(\d+\s*-\s*\d+\))"),
            "net_tax_payable": T.label(r"Net tax payable(?=\s*\([\d\s-]+\))"),
        }
        if re.match(r"name and (?:address|designation)", form16.get("employer", ""), re.I):
            form16["employer"] = ""       # scan merged the employer / employee columns: better blank than wrong
        form16 = {k: v for k, v in form16.items() if v not in (None, "")}
        # Part B checks itself: taxable income (12) = gross total income (9) - Chapter VI-A deductions (11).
        # On scans OCR can shift a column of numbers by one row; take the figure that fits, or flag.
        agg = T.label(r"Aggregate of deductible amount under Chapter VI-?A", rowno=False)
        g16 = form16.get("gross_total_income")
        if g16 is not None and agg is not None:
            want16 = g16 - agg
            if form16.get("taxable_income") not in (None,) and abs(form16["taxable_income"] - want16) > 10:
                win = T.find(r"Aggregate of deductible amount under Chapter VI-?A(.{0,260}?)Tax on total income")
                if any(abs(_num(x) - want16) <= 10 for x in re.findall(rf"({AMT}){_END}", win) if _num(x) is not None):
                    form16["taxable_income"] = want16
                    flags["taxable_total_income"] = (f"scan: the numbers on the Form 16 tax page look shifted by a row - taxable income "
                                                     f"taken as gross total income - deductions (Rs {want16:,}); check it")
                else:
                    flags["taxable_total_income"] = (f"Form 16 taxable income Rs {form16['taxable_income']:,} is not gross total income "
                                                     f"Rs {g16:,} - deductions Rs {agg:,}")
            elif form16.get("taxable_income") is None:
                form16["taxable_income"] = want16
            form16["chapter_via_deductions"] = agg
        if not (form16.get("salary_paid") or form16.get("salary_17_1")):
            gs = T.label(r"Income from Gross Salary", rowno=False)     # older state-government Form 16 layout
            if gs:
                form16["gross_salary"] = gs
        # gross salary u/s 17(1) is the full year's pay; Part A's 'Total (Rs.)' only counts quarters where tax was deducted
        # and 17(1) leaves out perquisites (17(2)): the larger of the two is the year's salary
        salary = max([x for x in (form16.get("salary_17_1"), form16.get("salary_paid")) if x] or [form16.get("gross_salary") or 0]) or None
        if salary:
            if not sal:
                sal = heads["salary"] = salary
                fields["source_of_income"] = field("Salaried" + (f" ({form16['employer'].title()[:40]})" if form16.get("employer") else ""),
                                                   "Form 16")
            fields["annual_salary"] = field(salary, "Form 16: salary paid / credited")
            fields["monthly_income"] = field(round(salary / 12), "Form 16 salary / 12")
        if fields["gross_total_income"]["value"] is None and form16.get("gross_total_income"):
            fields["gross_total_income"] = field(form16["gross_total_income"], "Form 16")
        if (fields["taxable_total_income"]["value"] is None or ti_how.startswith("Form 16")) and form16.get("taxable_income"):
            fields["taxable_total_income"] = field(form16["taxable_income"], "Form 16")

    # ---------------------------------------------------------------- tax payment challan (receipt of tax paid)
    challan: dict[str, Any] = {}
    if is_challan:
        challan = {"amount": T.label(r"Amount \(in Rs\.\)", rowno=False) or T.label(r"Total \(A\+B\+C\+D\+E\+F\)", rowno=False),
                   "date_of_deposit": _date(T.find(r"Date of Deposit\s*:?\s*(\d{1,2}[-/][A-Za-z0-9]{2,3}[-/]\d{4})")),
                   "tax_type": T.find(r"Minor Head\s*:?\s*([A-Za-z\- ]+?(?:\(\d+\))?)(?=\s+Amount|\s+Major|$)"),
                   "cin": T.find(r"\bCIN\s*:?\s*([A-Z0-9]{15,25})")}
        challan = {k: v for k, v in challan.items() if v not in (None, "")}

    # ---------------------------------------------------------------- bank accounts declared (match with the bank statement)
    banks = []
    for ifsc, bank, acno, typ in re.findall(r"\b([A-Z]{4}0[A-Z0-9]{6})\s+([A-Z][A-Za-z .&]+?)\s+(\d{9,18})\s+(Savings|Current|Cash Credit|Overdraft|Other)", t):
        banks.append({"ifsc": ifsc, "bank": bank.strip().title(), "account_number": _mask_account(acno), "type": typ})

    # ---------------------------------------------------------------- arithmetic checks
    parts = [v for v in (bus, sal, hp, cg, oth) if v is not None]
    if gti is not None and (itr4 or is_full) and any(parts):    # all heads 0 / unread on a scan: nothing to check
        checks["gross_total_income_adds_up"] = abs(sum(parts) - gti) <= 2
        if not checks["gross_total_income_adds_up"]:
            flags["gross_total_income"] = f"gross total income {gti:,} is not the sum of the income heads ({sum(parts):,})"
    if gti is not None and ti is not None and "calculated" not in ti_how and ded is not None:
        want = round((gti - (ded or 0)) / 10) * 10
        ok = abs(want - ti) <= 10
        if not ok and m_ti:
            # Part C prints the deductions claimed and the deductions the system allowed; taxable income uses the allowed
            for n in m_ti:
                if n and abs(round((gti - n) / 10) * 10 - ti) <= 10:
                    ok = True
                    fields["deductions_allowed"] = field(n, "Part C: system-calculated deductions")
                    break
        checks["taxable_income_matches"] = ok
        if not ok:
            flags["taxable_total_income"] = f"taxable income {ti:,} is not gross total income - deductions ({want:,})"
    if {"tax_on_total_income", "rebate_87a", "tax_after_rebate"} <= tax.keys():
        checks["tax_after_rebate_adds_up"] = abs(tax["tax_on_total_income"] - tax["rebate_87a"] - tax["tax_after_rebate"]) <= 1
    if {"total_tax_fee_interest", "total_taxes_paid", "amount_payable"} <= tax.keys():
        checks["amount_payable_adds_up"] = abs(max(0, tax["total_tax_fee_interest"] - tax["total_taxes_paid"]) - tax["amount_payable"]) <= 1
    for k in ("tax_after_rebate_adds_up", "amount_payable_adds_up"):
        if checks.get(k) is False:
            flags.setdefault("tax_after_rebate", "tax figures in Part D do not add up")

    # ---------------------------------------------------------------- loan-officer notes
    notes: list[dict] = []
    if ay and fd:
        y = int(ay[:4])
        due_date = dt.date(y, 10, 31) if base in ("ITR3", "ITR5", "ITR6", "ITR7") else dt.date(y, 7, 31)
        filed = dt.date.fromisoformat(fd)
        late_days = (filed - due_date).days
        fields["filed_on_time"] = field("Yes" if late_days <= 0 else f"No - {late_days // 30} months after the {due_date:%d %b %Y} due date",
                                        "filing date vs due date")
        if late_days > 0:
            notes.append({"level": "high" if is_u else "medium",
                          "text": (f"updated return (ITR-U): the return for AY {ay} was filed only on {filed:%d %b %Y}, "
                                   f"{late_days // 30} months after the due date" if is_u else
                                   f"filed late, on {filed:%d %b %Y} ({late_days} days after the {due_date:%d %b %Y} due date)")
                                  + (f"; reason: {reason.lower()}" if reason else "")
                                  + ". Income shown in a late / updated return carries less weight - ask for earlier ITRs and bank proof."})
        recent = (dt.date.today() - filed).days
        if 0 <= recent <= 90:
            notes.append({"level": "medium", "text": f"filed only {recent} days ago - check it was not filed just for this loan"})
    if fee:
        notes.append({"level": "low", "text": f"late filing fee of Rs {fee:,} paid (section 234F)"})
    if due:
        notes.append({"level": "high", "text": f"Rs {due:,} income tax still due on this return"})
    if ti is not None:
        for lim in (250_000, 300_000, 500_000, 700_000, 1_200_000):
            if 0 <= lim - ti <= lim * 0.02:
                notes.append({"level": "medium", "text": f"taxable income Rs {ti:,} is just under Rs {lim:,}, where no tax is payable - "
                                                          "check it against the bank statement"})
                break
    if business.get("cash_share_percent", 0) >= 50:
        notes.append({"level": "medium", "text": f"{business['cash_share_percent']}% of the turnover is cash - harder to verify"})
    if business.get("turnover") and not business.get("gst_turnover") and business["turnover"] > 4_000_000:
        notes.append({"level": "low", "text": "turnover above Rs 40 lakh but no GST turnover reported"})
    if loans:
        notes.append({"level": "low", "text": f"business owes Rs {loans:,} in loans (balance sheet) - include in FOIR"})
    if tax.get("tds") and not sal and not bus:
        notes.append({"level": "low", "text": "TDS claimed with no salary or business income - check Form 26AS"})
    if is_ack and not is_full:
        notes.append({"level": "low", "text": "this is the ITR-V acknowledgement only: income heads, business and balance sheet need the full ITR form"})
    for k, v in flags.items():
        notes.insert(0, {"level": "medium", "text": v})

    only_challan = is_challan and not (base or is_ack or is_full or is_f16)
    if only_challan:
        notes.append({"level": "medium", "text": "this is a tax payment receipt (challan), not an income tax return - "
                                                 "ask for the ITR acknowledgement and the full return"})
    required = ["pan", "assessment_year"]
    if not only_challan:
        required.append("taxable_total_income" if not (is_f16 and not base) or not fields.get("annual_salary") else "annual_salary")
    if is_form:
        required.append("gross_total_income")
    if base or is_ack:
        required.append("filing_date")
    r = finish("itr", fields, flags, required, checks)
    r |= {"itr_type": base, "is_updated_return": is_u, "is_acknowledgement_only": is_ack and not is_full,
          "income_heads": {k: v for k, v in heads.items() if v is not None}, "business": business,
          "balance_sheet": bs, "tax": tax, "bank_accounts": banks, "form16": form16, "challan": challan, "flags": notes}
    return r


def lines_from_pdf(path) -> list[str] | None:
    """Text of an e-filed ITR PDF (pdfium keeps each item code next to its value), or None for a scan."""
    pages: list[str] = []
    try:
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(str(path))
        pages = [pdf[i].get_textpage().get_text_range() for i in range(len(pdf))]
    except Exception:
        from .sanction import lines_from_pdf as fallback
        return fallback(path)
    text = "\n".join(pages)
    return text.splitlines() if len(re.sub(r"\s", "", text)) > 200 else None


def extract_itr_files(paths: list, images_of, ocr_engine) -> dict[str, Any]:
    """paths: uploaded files; images_of(path) renders a file to page images (for scans / photos)."""
    from .common import ocr_upright
    from .sanction import lines_from_ocr
    all_lines: list[str] = []
    sources = set()
    for p in paths:
        lines = lines_from_pdf(p) if str(p).lower().endswith(".pdf") else None
        if lines:
            sources.add("PDF text")
        else:
            pages = [ocr_upright(img, ocr_engine, i + 1, ["INCOME", "TAX", "RETURN", "ASSESSMENT", "TOTAL"])
                     for i, img in enumerate(images_of(p))]
            lines = lines_from_ocr(pages)
            sources.add("OCR")
        all_lines += lines
    r = extract_itr_text(all_lines, " + ".join(sorted(sources)))
    r["pages"] = len(paths)
    return r


def flat(result: dict) -> dict:
    out = {k: v["value"] for k, v in result.get("fields", {}).items()} | {"document_type": result["document_type"]}
    for k in ("income_heads", "business", "balance_sheet", "tax", "bank_accounts"):
        out[k] = result.get(k)
    out["flags"] = [f["text"] for f in result.get("flags", [])]
    return out
