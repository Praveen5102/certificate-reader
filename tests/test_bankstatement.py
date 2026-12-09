"""Bank statement rules on a made-up statement (no real account)."""
from src.idcards.bankstatement import extract_statement_lines, money_tokens


def _statement():
    rows = ["Account Name : AMIT KUMAR TEST", "IFSC : SBIN0000001", "Account Number : 00000000001234",
            "Txn Date", "Description", "Debit", "Credit", "Balance", "OPENING BALANCE", "10,000.00"]
    bal = 10_000.0
    for m in range(1, 7):                       # six months: salary, EMI, rent, spending
        for day, desc, amt in [(1, "NEFT SALARY FOR THE MONTH ACME LTD", 50_000), (3, "ACH-DR-HDFC HOUSING EMI", -15_000),
                               (5, "UPI/DR/1234/ELECTRICITY TSSPDCL/Payment", -1_500),
                               (8, "UPI/DR/5678/ZOMATO/Payment", -2_000), (12, "ATM WDL CASH", -5_000)]:
            bal += amt
            rows += [f"{day:02d}/{m:02d}/2026", desc, f"{abs(amt):,.2f}", f"{bal:,.2f}"]
    return rows


def test_balance_chain_and_monthly_summary():
    r = extract_statement_lines(_statement(), "PDF text")
    c, s = r["checks"], r["summary"]
    assert c["transactions"] == 30 and c["balance_ok"] == c["balance_checked"] == 30
    assert r["account"]["bank"] == "State Bank of India" and r["account"]["holder"] == "AMIT KUMAR TEST"
    assert r["account"]["account_number"].endswith("1234") and r["account"]["account_number"].startswith("X")
    assert s["avg_monthly_income"] == 50_000 and s["avg_monthly_emi"] == 15_000
    assert s["avg_monthly_expenses"] == 8_500 and s["avg_monthly_surplus"] == 26_500
    assert s["foir"] == 0.3 and s["bounces"] == 0 and s["risk"] == "low"


def test_edited_row_is_caught():
    rows = _statement()
    i = rows.index("ATM WDL CASH")
    rows[i + 1] = "500.00"                       # amount changed, balance left as printed
    r = extract_statement_lines(rows, "PDF text")
    assert r["checks"]["balance_ok"] == 29
    assert any("do not add up" in f["text"] for f in r["flags"])


def test_bounce_and_betting_are_flagged():
    rows = _statement() + ["15/06/2026", "RTNCHG/ACH RETURN INSUFFICIENT FUNDS", "590.00", "1.00",
                           "16/06/2026", "UPI/DR/999/DREAM11/Payment", "1.00", "0.00"]
    rows[-5] = f"{float(_statement()[-1].replace(',', '')) - 590:,.2f}"
    rows[-1] = f"{float(rows[-5].replace(',', '')) - 1:,.2f}"
    r = extract_statement_lines(rows, "PDF text")
    texts = " ".join(f["text"] for f in r["flags"])
    assert "bounce" in texts and "betting" in texts and r["summary"]["risk"] == "high"


def test_emis_grouped_per_loan_with_type_and_salary_after_cuttings():
    rows, bal = ["IFSC : SBIN0000001", "OPENING BALANCE", "10,000.00"], 10_000.0
    for m in range(1, 7):
        pays = [(1, "NEFT SALARY FOR THE MONTH ACME LTD", 85_000), (3, "ACH-DR-LICHousingFinanceLtd- 700000000001", -21_500),
                (5, "ACHDr NACH0000001 KOTAKMAHPRIMEL", -9_800), (7, "UPI/DR/1/RENT TESTOWNER/Payment", -12_000),
                (9, "UPI/DR/2/ZOMATO/Payment", -3_500)]
        if m >= 3:
            pays.append((2, "UPI/P2M/3/BAJAJ FIN/HDFC BANK/Autopay", -4_200))
        if m == 4:
            pays.append((20, "UPI/P2M/4/BAJAJ FINANCE LIMITED/UPI", -30_000))     # part-payment, not an EMI
        for day, desc, amt in sorted(pays):
            bal += amt
            rows += [f"{day:02d}/{m:02d}/2026", desc, f"{abs(amt):,.2f}", f"{bal:,.2f}"]
    r = extract_statement_lines(rows, "PDF text")
    loans = {(l["lender"], l["monthly_emi"]): l for l in r["loans"]}
    assert loans[("LIC Housing Finance", 21_500)]["loan_type"] == "Home loan"
    assert loans[("Kotak Mahindra Prime", 9_800)]["loan_type"] == "Vehicle loan"
    assert loans[("Bajaj Finance", 4_200)]["status"].startswith("New")
    assert not loans[("Bajaj Finance", 30_000)]["counted"]
    s = r["summary"]
    assert s["monthly_emi_obligation"] == 35_500 and s["running_loans"] == 3
    assert s["income_after_emi"] == 49_500 and s["avg_monthly_surplus"] == 49_500 - s["avg_monthly_expenses"]
    assert r["income_sources"][0]["from"] == "Acme" and r["income_sources"][0]["monthly_amount"] == 85_000
    assert r["fixed_payments"][0]["amount"] == 12_000                               # rent-like, not an EMI


def test_mab_and_credit_types():
    rows, bal = ["Account Name : AMIT KUMAR TEST", "IFSC : SBIN0000001", "OPENING BALANCE", "10,000.00"], 10_000.0
    for m in range(1, 7):
        pays = [(1, "NEFT SALARY FOR THE MONTH ACME LTD", 60_000), (5, "ACH-DR-HDFC HOUSING EMI", -20_000),
                (15, "NEFT/UTR000111/SHREE TEST TRADERS PVT LTD/HDFC BANK/INV 12", 18_000),
                (18, "UPI/CR/000222/TEST FRIEND/SBIN/Payment", 5_000), (25, "ATM WDL CASH", -50_000)]
        if m == 4:
            pays.append((22, "RTGS/UTR999/TATA CAPITAL LIMITED/ICICI BANK", 200_000))
        for day, desc, amt in sorted(pays):
            bal += amt
            rows += [f"{day:02d}/{m:02d}/2026", desc, f"{abs(amt):,.2f}", f"{bal:,.2f}"]
    r = extract_statement_lines(rows, "PDF text")
    s, c = r["summary"], r["credits"]
    # January day-end balances: 70k on days 1-4, 50k on 5-14, 68k on 15-17, 73k on 18-24, 23k on 25-31
    jan = next(m for m in r["months"] if m["month"] == "2026-01")
    assert jan["mab"] == round((70_000 * 4 + 50_000 * 10 + 68_000 * 3 + 73_000 * 7 + 23_000 * 7) / 31, 2)
    assert jan["abb_fixed_dates"] == round((50_000 + 50_000 + 68_000 + 73_000 + 23_000 + 23_000) / 6, 2)
    assert s["mab"] is not None and s["avg_monthly_salary_credits"] == 60_000
    assert s["avg_monthly_business_credits"] == 18_000 and s["avg_monthly_third_party_credits"] == 5_000
    assert c["salary"]["employer"] == "Acme" and c["salary"]["months_received"] == 6
    assert c["business"]["top_payers"][0]["from"].startswith("Shree Test Traders")
    assert c["third_party"]["top_payers"][0]["from"] == "Test Friend"
    assert c["loan_disbursals"][0]["amount"] == 200_000 and c["loan_disbursals"][0]["from"] == "Tata Capital"
    assert any("loan amount" in f["text"] for f in r["flags"]) and r["cibil"]["score"] is None


def test_money_formats():
    vals = lambda s: [t["value"] for t in money_tokens(s)]
    assert vals("462.39(Dr) 0.00(Cr)") == [462.39, 0.0]
    assert vals("1,24,342.39CR") == [124342.39]
    assert vals("12.345.67CR") == [12345.67]          # OCR read the thousands comma as a dot
    assert vals("₹4,000") == [4000.0]
    assert vals("UPI/DR/000011112222/TESTSHOP") == []   # reference numbers are not amounts
