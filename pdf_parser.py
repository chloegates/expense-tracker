import re
from io import BytesIO

import pandas as pd
import pdfplumber
from pdfminer.high_level import extract_text

AMOUNT_RE = r"-?\$?\d{1,3}(?:,\d{3})*\.\d{2}-?"
DATE_MDY_RE = r"\d{1,2}/\s?\d{1,2}(?:/\d{2,4})?"
DATE_DMY_RE = r"\d{1,2}-\d{1,2}-\d{2,4}"

SKIP_LINE = re.compile(
    r"balance forward|ending balance|continued on|page \d|annual percentage|"
    r"dividends paid|based on average|statement from|direct inquiries|"
    r"posting effective|transaction description|new balance|finance charge|"
    r"send inquiries|notice:|www\.|joint owner:|^id \d",
    re.IGNORECASE,
)

MERCHANT_TAG = re.compile(r"^\[\*\]\s*(.+)$", re.IGNORECASE)


def clean_amount(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).replace("$", "").replace(",", "").strip()
    if not text or text.lower() in {"nan", "none", ""}:
        return None
    if "\n" in text:
        for part in text.split("\n"):
            parsed = clean_amount(part)
            if parsed is not None:
                return parsed
        return None
    try:
        if text.startswith("(") and text.endswith(")"):
            return -float(text[1:-1])
        if text.endswith("-"):
            return -float(text[:-1])
        return float(text)
    except ValueError:
        return None


def infer_statement_year(text):
    patterns = [
        r"statement\s+period\s+\d{2}/\d{2}/\d{2,4}\s+\d{2}/\d{2}/(\d{2,4})",
        r"from\s+\d{2}/\d{2}/(\d{2,4})\s+through",
        r"through\s+\d{2}/\d{2}/(\d{2,4})",
        r"\b(20\d{2})\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            year = int(match.group(1))
            if year < 100:
                year += 2000 if year < 50 else 1900
            return year
    return pd.Timestamp.today().year


def parse_dates(series, year):
    normalized = series.astype(str).str.replace(r"\s+", "", regex=True)
    needs_year = normalized.str.match(r"^\d{1,2}/\d{1,2}$")
    normalized = normalized.where(~needs_year, normalized + f"/{year}")
    return pd.to_datetime(normalized, errors="coerce")


def dedupe_rows(rows):
    seen = set()
    unique = []
    for row in rows:
        key = (
            str(row.get("date", "")),
            str(row.get("description", "")).lower().strip(),
            round(float(row.get("amount", 0)), 2),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique


def attach_merchant_tags(lines, rows):
    if not rows:
        return rows

    line_lookup = {}
    for line in lines:
        match = MERCHANT_TAG.match(line.strip())
        if match:
            line_lookup[match.group(1).strip().lower()] = match.group(1).strip()

    for row in rows:
        desc = row["description"].lower()
        for merchant_key, merchant in line_lookup.items():
            if merchant_key in desc or desc.endswith("share 0010") or desc.endswith("share 0000"):
                pass
        tag_match = re.search(r"\[\*\]\s*(\w+)", row.get("description", ""), re.IGNORECASE)
        if tag_match:
            continue

    tagged = {}
    pending_index = None
    for line in lines:
        stripped = line.strip()
        merchant_match = MERCHANT_TAG.match(stripped)
        if merchant_match and pending_index is not None:
            base_desc = rows[pending_index]["description"]
            merchant = merchant_match.group(1).strip()
            rows[pending_index]["description"] = f"{merchant} — {base_desc}"
            pending_index = None
            continue

        if re.search(DATE_MDY_RE, stripped) and re.search(AMOUNT_RE, stripped):
            pending_index = len(rows) - 1 if rows else None

    return rows


def extract_pdf_sources(uploaded_file):
    uploaded_file.seek(0)
    raw = uploaded_file.read()
    buffer = BytesIO(raw)

    text_parts = []
    tables = []

    with pdfplumber.open(buffer) as pdf:
        for page in pdf.pages:
            text_parts.append(page.extract_text() or "")
            for table in page.extract_tables() or []:
                tables.append(table)

    buffer.seek(0)
    text_parts.append(extract_text(buffer) or "")
    text = "\n".join(part for part in text_parts if part)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return text, lines, tables


def parse_credit_union_lines(lines, year):
    pattern = re.compile(
        rf"({DATE_MDY_RE})\s+"
        r"(.+?)\s+"
        rf"({AMOUNT_RE})\s*"
        rf"(?:({AMOUNT_RE}))?\s*$"
    )
    rows = []
    pending_idx = None

    for line in lines:
        if SKIP_LINE.search(line):
            continue

        merchant_match = MERCHANT_TAG.match(line)
        if merchant_match and rows:
            rows[-1]["description"] = (
                f"{merchant_match.group(1).strip()} — {rows[-1]['description']}"
            )
            continue

        match = pattern.search(line.replace("  ", " "))
        if not match:
            continue

        date_raw, description, amount_raw, balance_raw = match.groups()
        description = re.sub(r"\s+", " ", description).strip()
        if not description or SKIP_LINE.search(description):
            continue

        amount = clean_amount(amount_raw)
        if amount is None:
            continue

        rows.append(
            {
                "date": date_raw.replace(" ", ""),
                "description": description,
                "amount": amount,
                "balance": clean_amount(balance_raw),
            }
        )

    return rows


def parse_column_aligned_lines(lines, year):
    pattern = re.compile(
        rf"^\s*({DATE_MDY_RE})"
        rf"(?:\s+{DATE_MDY_RE})?"
        r"\s+(.+?)\s+"
        rf"({AMOUNT_RE})\s+"
        rf"(?:({AMOUNT_RE}))?\s*$"
    )
    rows = []

    for line in lines:
        if SKIP_LINE.search(line):
            continue
        match = pattern.match(line)
        if not match:
            continue

        date_raw, description, amount_raw, balance_raw = match.groups()
        description = re.sub(r"\s+", " ", description).strip()
        amount = clean_amount(amount_raw)
        if amount is None or SKIP_LINE.search(description):
            continue

        rows.append(
            {
                "date": date_raw.replace(" ", ""),
                "description": description,
                "amount": amount,
                "balance": clean_amount(balance_raw),
            }
        )

    return rows


def parse_split_debit_credit_lines(lines, year):
    pattern = re.compile(
        rf"({DATE_MDY_RE})\s+(.+?)\s+"
        rf"(?:({AMOUNT_RE}))?\s*(?:({AMOUNT_RE}))?\s*$"
    )
    rows = []

    for line in lines:
        if SKIP_LINE.search(line):
            continue
        amounts = re.findall(AMOUNT_RE, line)
        if len(amounts) < 1:
            continue

        date_match = re.search(DATE_MDY_RE, line)
        if not date_match:
            continue

        date_raw = date_match.group(0).replace(" ", "")
        before_amounts = line[: line.find(amounts[0])]
        description = re.sub(DATE_MDY_RE, "", before_amounts, count=1)
        description = re.sub(DATE_DMY_RE, "", description, count=1)
        description = re.sub(r"\s+", " ", description).strip(" -")
        if not description or SKIP_LINE.search(description):
            continue

        if len(amounts) >= 2:
            transaction_amount = clean_amount(amounts[-2])
            balance_amount = clean_amount(amounts[-1])
            amount = transaction_amount if transaction_amount is not None else balance_amount
        else:
            amount = clean_amount(amounts[-1])

        if amount is None:
            continue

        rows.append(
            {
                "date": date_raw,
                "description": description,
                "amount": amount,
            }
        )

    return rows


def parse_generic_money_lines(lines, year):
    rows = []
    pattern = re.compile(
        rf"({DATE_MDY_RE}|{DATE_DMY_RE})\s*(.+?)\s*({AMOUNT_RE})"
    )

    for line in lines:
        if SKIP_LINE.search(line) or len(line) < 12:
            continue
        for match in pattern.finditer(line):
            date_raw, description, amount_raw = match.groups()
            description = re.sub(r"\s+", " ", description).strip(" -|")
            amount = clean_amount(amount_raw)
            if not description or amount is None:
                continue
            rows.append(
                {
                    "date": date_raw.replace(" ", ""),
                    "description": description,
                    "amount": amount,
                }
            )

    return rows


def parse_pdf_tables(tables):
    rows = []
    for table in tables:
        if not table or len(table) < 2:
            continue

        header_idx = None
        for idx, row in enumerate(table[:6]):
            row_text = " ".join(str(cell or "") for cell in row).lower()
            if "date" in row_text and (
                "description" in row_text or "transaction" in row_text or "memo" in row_text
            ):
                header_idx = idx
                break

        if header_idx is None:
            continue

        headers = [re.sub(r"\s+", " ", str(cell or "").lower().strip()) for cell in table[header_idx]]
        date_i = next((i for i, h in enumerate(headers) if "date" in h), None)
        desc_i = next(
            (i for i, h in enumerate(headers) if any(k in h for k in ("description", "memo", "payee", "transaction"))),
            None,
        )
        amount_i = next(
            (i for i, h in enumerate(headers) if "amount" in h or "debit" in h or "credit" in h),
            None,
        )
        if date_i is None or desc_i is None or amount_i is None:
            continue

        for row in table[header_idx + 1 :]:
            if not row or len(row) <= max(date_i, desc_i, amount_i):
                continue
            date_val = str(row[date_i] or "").strip()
            desc_val = re.sub(r"\s+", " ", str(row[desc_i] or "").strip())
            amount_val = clean_amount(row[amount_i])
            if not date_val or not desc_val or amount_val is None:
                continue
            if not re.search(r"\d", date_val):
                continue
            if SKIP_LINE.search(desc_val):
                continue
            rows.append(
                {
                    "date": date_val,
                    "description": desc_val,
                    "amount": amount_val,
                }
            )

    return rows


def parse_words_by_position(uploaded_file):
    uploaded_file.seek(0)
    raw = uploaded_file.read()
    buffer = BytesIO(raw)
    rows = []

    with pdfplumber.open(buffer) as pdf:
        for page in pdf.pages:
            words = page.extract_words(use_text_flow=True, keep_blank_chars=False) or []
            if not words:
                continue

            lines = {}
            for word in words:
                key = round(word["top"], 0)
                lines.setdefault(key, []).append(word)

            for line_words in lines.values():
                line_words.sort(key=lambda w: w["x0"])
                line_text = " ".join(w["text"] for w in line_words)
                if SKIP_LINE.search(line_text):
                    continue
                if not re.search(DATE_MDY_RE, line_text) or not re.search(AMOUNT_RE, line_text):
                    continue

                date_match = re.search(DATE_MDY_RE, line_text)
                amounts = re.findall(AMOUNT_RE, line_text)
                if not date_match or not amounts:
                    continue

                date_raw = date_match.group(0).replace(" ", "")
                amount = clean_amount(amounts[0] if len(amounts) == 1 else amounts[-2])
                desc = line_text[date_match.end() : line_text.find(amounts[0])]
                desc = re.sub(r"\s+", " ", desc).strip(" -")
                if not desc:
                    continue

                rows.append(
                    {
                        "date": date_raw,
                        "description": desc,
                        "amount": amount,
                    }
                )

    return rows


def rows_to_dataframe(rows, year):
    rows = dedupe_rows(rows)
    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["date"] = parse_dates(df["date"], year)
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df = df.dropna(subset=["date", "amount"])
    return df.reset_index(drop=True)


def score_dataframe(df):
    if df.empty:
        return 0
    score = len(df) * 10
    score += df["date"].notna().sum() * 2
    score += df["description"].str.len().gt(5).sum()
    score += (df["amount"] < 0).sum() * 3
    score += (df["amount"] > 0).sum()
    score += df["description"].str.contains(" — ", regex=False).sum() * 5
    return score


def parse_pdf_transactions(uploaded_file):
    uploaded_file.seek(0)
    raw = uploaded_file.read()

    text, lines, tables = extract_pdf_sources(BytesIO(raw))
    year = infer_statement_year(text)

    strategies = [
        ("credit union layout", parse_credit_union_lines(lines, year)),
        ("column-aligned layout", parse_column_aligned_lines(lines, year)),
        ("split debit/credit layout", parse_split_debit_credit_lines(lines, year)),
        ("pdf table extraction", parse_pdf_tables(tables)),
        ("generic date/amount scan", parse_generic_money_lines(lines, year)),
        ("word-position layout", parse_words_by_position(BytesIO(raw))),
    ]

    best_df = pd.DataFrame()
    best_label = "none"
    best_score = 0

    for label, rows in strategies:
        df = rows_to_dataframe(rows, year)
        score = score_dataframe(df)
        if score > best_score:
            best_score = score
            best_df = df
            best_label = label

    return best_df, best_label
