"""ITR reader on made-up returns (no real taxpayer)."""
from src.idcards.itr import extract_itr_text

FOOT = "Acknowledgement Number : 111122223333444 Date of Filing : 29-Nov-2026*"

ITR4_U = f"""FORM ITR-U INDIAN INCOME TAX UPDATED RETURN Assessment Year 2025-26
PART A GENERAL INFORMATION - 139(8A) (A1) PAN ABCPT1234K (A2) Name AMIT TEST (A3) Aadhaar Number 6xxx xxxx 1234
(A5) Whether return previously filed for this assessment year? No
(A9) Please choose the ITR form for updating your income (ITRs 1-7 to be selected) ITR4
(A10) Reasons for updating your income: Sl No. Reason for Updating Income 1 2 1 Return previously not filed (A11) Are you
7 Fee for default in furnishing return of income u/s 234F 7 1,000
11 Net amount payable (9+10) 11 1,000 12 Tax paid u/s 140B 12 1,000 13 Tax due (11-12) 13 0 14 Tax Payment details
{FOOT}
FORM ITR4 SUGAM INDIAN INCOME TAX RETURN Assessment Year 2025-26 PART A GENERAL INFORMATION
(A1) First Name AMIT (A2) Middle Name (A3) Last Name TEST (A4) Permanent Account Number ABCPT1234K
(A5) Date of Birth/Formation (DD/MM/YYYY) 05/11/1980 (A10) Town/City/District HYDERABAD (A11) State 36-Telangana (A12) Country
(A20)(a) Filed u/s (Tick) 139(8A)-Updated Return (A21) If revised
PART B GROSS TOTAL INCOME B1 Income from Business & Profession B1 4,98,000
v Income chargeable under the head 'Salaries' (iii - iv) B2 0 B3 0 B4 Income from Other Sources B4 0
B5 Gross Total Income (B1+B2+B3+B4) Note: use ITR-3 or ITR-5" B5 4,98,000
C20 Total deductions (Add items C1 to C19) 0 C21 Taxable Total Income (B5 - C20) 0 0 0 4,98,000
D1 Tax payable on total income D1 9,900 D2 Rebate u/s 87A (after Marginal Rebate, if any) D2 9,900 D3 Tax payable after Rebate (D1-D2) D3 0
D11 Fee u/s 234F D11 1,000 D12 Total Tax, Fee and Interest (D7 + D8 + D9 + D10 + D11) D12 1,000 D17 Total Taxes Paid (D13 + D14) D17 0
D18 Amount payable (D12 - D17, If D12 > D17) D18 1,000 D19 Refund (D17 - D12, If D17 > D12) D19 0
1 UTIB0000001 AXIS BANK 900000000001234 Savings Account
Sl. No. Name of Business Business code Description (1) (2) (3) (4) 1 TEST DAIRY 09028-Retail sale of milk E1 Gross Turnover
or Gross Receipts (E1 limited) i 17,00,000 a Through a/c payee cheque E1a 12,00,000 b Receipts in Cash E1b 5,00,000 c Any mode E1c 0
a 6% of E1a E2a 3,00,000 b 8% of (E1b+E1c) E2b 1,98,000 c Total (a + b) E2c 4,98,000 E8 Income chargeable E8 4,98,000
E11 Partners/ Members own capital E11 5,00,000 E12 Secured loans E12 0 E13 Unsecured loans E13 50,000 E14 Advances E14 0
E15 Sundry creditors E15 20,000 E16 Other liabilities E16 0 E17 Total capital and liabilities E17 5,70,000
E18 Fixed assets E18 2,00,000 E19 Inventories E19 2,00,000 E20 Sundry debtors E20 40,000 E21 Balance with banks E21 30,000
E22 Cash-in-hand E22 30,000 E23 Loans and advances E23 50,000 E24 Other assets E24 20,000 E25 Total assets E25 5,70,000
VERIFICATION I, AMIT TEST son/ daughter of KUMAR TEST solemnly declare Place: HYDERABAD Date: 29-Nov-2026
{FOOT}"""

ITRV = """Acknowledgement Number:555566667777888 Date of filing : 22-Jun-2026
INDIAN INCOME TAX RETURN ACKNOWLEDGEMENT [Where the data of the Return of Income in Form ITR-1(SAHAJ), ITR-2, ITR-3,
ITR-4(SUGAM), ITR-5, ITR-6, ITR-7 filed and verified] Assessment Year 2026-27 PAN ABCPT1234K Name AMIT TEST
Address 1-1, TEST ROAD, HYDERABAD, 36-Telangana, 500001 Status Individual Form Number ITR-4
Filed u/s 139(1)-On or before due date e-Filing Acknowledgement Number 555566667777888
Current Year business loss, if any 1 0 Total Income 1A 7,50,000 Book Profit under MAT, where applicable 2 0
Net tax payable 4 0 Interest and Fee Payable 5 0 Total tax, interest and Fee payable 6 0 Taxes Paid 7 0
(+) Tax Payable /(-) Refundable (6-7) 8 0
Income Tax Return electronically transmitted on 22-Jun-2026 14:40:33 and verified by AMIT TEST having PAN ABCPT1234K
on 22-Jun-2026 using paper ITR-Verification Form /Electronic Verification Code X generated through Aadhaar OTP mode"""


def test_full_itr4_with_itr_u():
    r = extract_itr_text(ITR4_U.splitlines(), "PDF text")
    F, B, C = r["fields"], r["business"], r["checks"]
    assert F["itr_form"]["value"].startswith("ITR-4") and r["is_updated_return"]
    assert F["assessment_year"]["value"] == "2025-26" and F["filing_date"]["value"] == "2026-11-29"
    assert F["pan"]["value"] == "ABCPT1234K" and F["name"]["value"] == "AMIT TEST"
    assert F["gross_total_income"]["value"] == 498000 and F["taxable_total_income"]["value"] == 498000
    assert F["source_of_income"]["value"].startswith("Self-employed business")
    assert B["turnover"] == 1700000 and B["turnover_cash"] == 500000 and B["business_name"] == "TEST DAIRY"
    assert F["existing_business_loans"]["value"] == 50000
    assert F["tax_after_rebate"]["value"] == 0 and F["late_filing_fee"]["value"] == 1000
    assert F["outstanding_tax_due"]["value"] == 0                       # ITR-U: paid u/s 140B
    assert C["gross_total_income_adds_up"] and C["taxable_income_matches"] and C["balance_sheet_balances"]
    assert C["turnover_adds_up"] and C["presumptive_minimum_met"]
    assert r["bank_accounts"][0]["account_number"].endswith("1234") and r["bank_accounts"][0]["account_number"].startswith("X")
    texts = " ".join(f["text"] for f in r["flags"])
    assert "updated return" in texts and "just under Rs 500,000" in texts


def test_itr_v_acknowledgement():
    r = extract_itr_text(ITRV.splitlines(), "PDF text")
    F = r["fields"]
    assert r["is_acknowledgement_only"] and F["itr_form"]["value"].startswith("ITR-4")
    assert F["taxable_total_income"]["value"] == 750000 and F["gross_total_income"]["value"] is None
    assert F["filed_under"]["value"].startswith("u/s 139(1)") and F["filed_on_time"]["value"] == "Yes"
    assert F["outstanding_tax_due"]["value"] == 0 and F["e_verified"]["value"].startswith("Yes")
    assert r["review"]["status"] != "manual_required"                   # gross total income is not on an ITR-V


def test_not_an_itr():
    r = extract_itr_text(["Some random letter", "with no tax words"], "PDF text")
    assert r["document_type"] == "unknown"


# made-up ITR-V followed by a tax preparer's computation sheet and P&L
ITRV_COMP = ITRV + """
COMPUTATION OF TAXABLE INCOME
INCOME FROM BUSINESS :
Net Income as per Profit & Loss Account Enclosed 4,20,000
INCOME FROM OTHER SOURCES :
Interest Received:
Savings Bank Interest 200
Interest on Loans and Advances 40,000 40,200
Gross Total Income 4,60,200
Taxable Income 4,60,200
" Administrative Expenses 30,000 By Receipts 5,30,000
"""

GST = """Government of India
Form GST REG-06
Registration Certificate
Registration Number : 36ABCPT1234K1Z5
1. Legal Name AMIT TEST
2. Trade Name, if any TEST TRAVELS
3. Constitution of Business Proprietorship
4. Address of Principal Place of
Business
1-2-3, TEST ROAD, HYDERABAD, 500001
5. Date of Liability 18/12/2017
6. Period of Validity From 18/12/2017 To NA
7. Type of Registration Regular
"""


def test_computation_sheet_with_acknowledgement():
    r = extract_itr_text(ITRV_COMP.splitlines(), "PDF text")
    F = r["fields"]
    assert r["income_heads"] == {"business_profession": 420000, "other_sources": 40200}
    assert F["gross_total_income"]["value"] == 460200 and r["checks"]["gross_total_income_adds_up"]
    assert F["business_turnover"]["value"] == 530000


def test_gst_certificate_is_read_not_called_an_itr():
    r = extract_itr_text(GST.splitlines(), "PDF text")
    F = r["fields"]
    assert r["document_type"] == "gst_registration"
    assert F["gstin"]["value"] == "36ABCPT1234K1Z5" and F["trade_name"]["value"] == "TEST TRAVELS"
    assert F["constitution"]["value"] == "Proprietorship" and F["registered_since"]["value"] == "2017-12-18"
