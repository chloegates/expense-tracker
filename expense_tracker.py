import re

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from pdf_parser import parse_pdf_transactions

# --- Column mapping for Excel / CSV from different banks ---
DATE_ALIASES = (
    "date", "posting date", "posted date", "transaction date",
    "effective date", "trans date", "post date",
)
DESCRIPTION_ALIASES = (
    "description", "transaction description", "memo", "payee",
    "details", "merchant", "name", "narrative",
)
AMOUNT_ALIASES = (
    "amount", "transaction amount", "payment, credits or debits",
    "payment credits or debits", "debit/credit", "debit / credit",
)
DEBIT_ALIASES = ("debit", "debits", "withdrawal", "withdrawals", "payment")
CREDIT_ALIASES = ("credit", "credits", "deposit", "deposits")

TRANSFER_PATTERN = re.compile(
    r"transfer|xfer|between accounts|to savings|from savings|to checking|"
    r"from checking|internal transfer|online transfer|external transfer|"
    r"ach (transfer|withdrawal|deposit).*savings|ach (transfer|withdrawal|deposit).*checking|"
    r"mobile transfer|wire transfer|zelle transfer|payment to credit card|"
    r"credit card payment|loan payment|mortgage payment|"
    r"robinhood|acorns|investment transfer",
    re.IGNORECASE,
)

CATEGORY_RULES = {
    "Dining & Coffee": (
        r"starbucks|dunkin|mcdonald|chipotle|doordash|grubhub|uber eats|"
        r"restaurant|cafe|pizza|taco|subway|wendy|burger|dining",
    ),
    "Groceries": (
        r"kroger|safeway|whole foods|trader joe|aldi|costco|walmart grocery|"
        r"publix|heb|grocery|market basket|food lion",
    ),
    "Shopping": (
        r"amazon|amzn|target|walmart|best buy|ebay|etsy|shopify|mall|"
        r"clothing|nordstrom|macys|retail",
    ),
    "Subscriptions": (
        r"netflix|spotify|hulu|disney\+|apple\.com/bill|subscription|"
        r"adobe|microsoft 365|youtube premium|gym membership|planet fitness",
    ),
    "Transportation": (
        r"uber(?!\s*eats)|lyft|shell|chevron|exxon|bp gas|parking|transit|"
        r"metro|toll|auto|car wash|fuel",
    ),
    "Utilities & Bills": (
        r"electric|power company|water bill|gas bill|comcast|xfinity|verizon|"
        r"at&t|t-mobile|internet|utility|insurance premium",
    ),
    "Entertainment": (
        r"movie|cinema|theater|ticketmaster|concert|gaming|steam|playstation|"
        r"xbox|amc|entertainment",
    ),
    "Health": (
        r"pharmacy|cvs|walgreens|doctor|dental|medical|hospital|health",
    ),
    "Travel": (
        r"airline|hotel|airbnb|expedia|booking\.com|delta|united|southwest|"
        r"marriott|hilton|travel",
    ),
}

CATEGORY_PATTERNS = {
    name: re.compile(pattern, re.IGNORECASE)
    for name, (pattern,) in CATEGORY_RULES.items()
}


def clean_amount(value):
    if pd.isna(value):
        return None
    text = str(value).replace("$", "").replace(",", "").strip()
    if not text or text.lower() in {"nan", "none"}:
        return None
    if text.startswith("(") and text.endswith(")"):
        return -float(text[1:-1])
    if text.endswith("-"):
        return -float(text[:-1])
    return float(text)


def normalize_column_name(name):
    if pd.isna(name):
        return ""
    return re.sub(r"\s+", " ", str(name).lower().strip())


def find_column(columns, aliases):
    normalized = {normalize_column_name(col): col for col in columns}
    for alias in aliases:
        if alias in normalized:
            return normalized[alias]
    for col in columns:
        col_norm = normalize_column_name(col)
        if any(alias in col_norm for alias in aliases):
            return col
    return None


def load_statement(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        df, pdf_method = parse_pdf_transactions(uploaded_file)
        return df, f"PDF statement ({pdf_method})"
    normalized = load_excel_or_csv(uploaded_file)
    if normalized is not None:
        kind = "Excel statement" if name.endswith(".xlsx") else "CSV statement"
        return normalized, kind
    return None, "Unsupported format"


def normalize_tabular_dataframe(raw_df):
    raw_df = raw_df.copy()
    raw_df.columns = [normalize_column_name(col) for col in raw_df.columns]

    date_col = find_column(raw_df.columns, DATE_ALIASES)
    description_col = find_column(raw_df.columns, DESCRIPTION_ALIASES)
    amount_col = find_column(raw_df.columns, AMOUNT_ALIASES)
    debit_col = find_column(raw_df.columns, DEBIT_ALIASES)
    credit_col = find_column(raw_df.columns, CREDIT_ALIASES)

    if not date_col or not description_col:
        return None

    df = pd.DataFrame()
    df["date"] = pd.to_datetime(raw_df[date_col], errors="coerce")
    df["description"] = raw_df[description_col].astype(str)

    if amount_col:
        df["amount"] = raw_df[amount_col].apply(clean_amount)
    elif debit_col or credit_col:
        debits = raw_df[debit_col].apply(clean_amount) if debit_col else 0
        credits = raw_df[credit_col].apply(clean_amount) if credit_col else 0
        if isinstance(debits, int):
            debits = pd.Series([0] * len(df), index=df.index)
        if isinstance(credits, int):
            credits = pd.Series([0] * len(df), index=df.index)
        debits = debits.fillna(0)
        credits = credits.fillna(0)
        df["amount"] = credits - debits
    else:
        return None

    df = df.dropna(subset=["date", "amount"])
    df = df[df["description"].str.lower() != "nan"]
    return df.reset_index(drop=True)


def load_excel_or_csv(uploaded_file):
    uploaded_file.seek(0)
    name = uploaded_file.name.lower()

    if name.endswith(".csv"):
        attempts = [
            pd.read_csv(uploaded_file),
            pd.read_csv(uploaded_file, header=1),
            pd.read_csv(uploaded_file, header=2),
        ]
    else:
        attempts = []
        uploaded_file.seek(0)
        excel = pd.ExcelFile(uploaded_file)
        for sheet in excel.sheet_names:
            for header_row in range(5):
                uploaded_file.seek(0)
                sheet_df = pd.read_excel(uploaded_file, sheet_name=sheet, header=header_row)
                attempts.append(sheet_df)

    for attempt in attempts:
        normalized = normalize_tabular_dataframe(attempt)
        if normalized is not None and not normalized.empty:
            return normalized

    return None


def is_transfer(description):
    return bool(TRANSFER_PATTERN.search(str(description)))


def categorize_transaction(description):
    text = str(description)
    for category, pattern in CATEGORY_PATTERNS.items():
        if pattern.search(text):
            return category
    return "Other"


def build_spending_dataframe(df):
    df = df.copy()
    df["description"] = df["description"].astype(str)
    df["is_transfer"] = df["description"].apply(is_transfer)
    df["category"] = df["description"].apply(categorize_transaction)
    df["month"] = df["date"].dt.to_period("M").astype(str)

    spending = df[(~df["is_transfer"]) & (df["amount"] < 0)].copy()
    spending["spend"] = spending["amount"].abs()
    return df, spending


def spending_by_category(spending_df):
    if spending_df.empty:
        return pd.Series(dtype=float)
    return spending_df.groupby("category")["spend"].sum().sort_values(ascending=False)


def top_merchants(spending_df, limit=8):
    if spending_df.empty:
        return pd.Series(dtype=float)
    merchants = spending_df.groupby("description")["spend"].sum()
    return merchants.sort_values(ascending=False).head(limit)


def generate_savings_suggestions(spending_df, category_totals, total_spent):
    suggestions = []
    if spending_df.empty or total_spent <= 0:
        return ["Upload a statement with spending transactions to get personalized suggestions."]

    for category, amount in category_totals.head(3).items():
        share = amount / total_spent
        if share >= 0.25:
            suggestions.append(
                f"**{category}** is {share:.0%} of spending (${amount:,.2f}). "
                f"Try setting a monthly cap 10-15% below this amount."
            )
        elif share >= 0.15:
            suggestions.append(
                f"**{category}** is a major expense at ${amount:,.2f}. "
                f"Review recurring charges and cut one non-essential item."
            )

    dining = category_totals.get("Dining & Coffee", 0)
    if dining > 75:
        suggestions.append(
            f"You spent **${dining:,.2f}** on dining and coffee. "
            "Meal planning or brewing coffee at home could save $50-$150/month."
        )

    subscriptions = category_totals.get("Subscriptions", 0)
    if subscriptions > 30:
        suggestions.append(
            f"Subscriptions total **${subscriptions:,.2f}**. "
            "Audit monthly services and cancel anything unused for 30+ days."
        )

    shopping = category_totals.get("Shopping", 0)
    if shopping > 100:
        suggestions.append(
            f"Shopping is **${shopping:,.2f}**. "
            "Use a 48-hour rule before non-essential purchases."
        )

    small_purchases = spending_df[spending_df["spend"] < 15]["spend"].sum()
    if small_purchases > total_spent * 0.2:
        suggestions.append(
            f"Small purchases under $15 add up to **${small_purchases:,.2f}**. "
            "Track impulse buys for one week to find easy cuts."
        )

    if not suggestions:
        suggestions.append(
            "Spending looks balanced across categories. "
            "Keep tracking monthly to catch increases early."
        )

    return suggestions


def generate_financial_advice(df, spending_df, total_spent, total_income):
    advice = []

    if total_income > 0:
        savings_rate = (total_income - total_spent) / total_income
        if savings_rate < 0:
            advice.append(
                "You spent more than you deposited this period. "
                "Pause discretionary spending until cash flow is positive."
            )
        elif savings_rate < 0.1:
            advice.append(
                "Less than 10% of deposits were left unspent. "
                "Aim to save at least 10-20% of income for emergencies and goals."
            )
        else:
            advice.append(
                f"You kept about **{savings_rate:.0%}** of deposits after spending. "
                "Strong habit — consider directing part of that into savings automatically."
            )
    else:
        advice.append(
            "No clear deposits were detected. "
            "If this is a credit card statement, focus on category totals rather than savings rate."
        )

    transfer_count = df["is_transfer"].sum()
    if transfer_count:
        advice.append(
            f"Excluded **{transfer_count}** transfer(s) between accounts so totals reflect real spending."
        )

    if not spending_df.empty:
        busiest_day = spending_df.groupby(spending_df["date"].dt.day_name())["spend"].sum()
        if not busiest_day.empty:
            peak_day = busiest_day.idxmax()
            advice.append(
                f"Most spending happened on **{peak_day}s**. "
                "Planning purchases earlier in the week can reduce impulse spending."
            )

    advice.append(
        "Build or maintain an emergency fund with 3-6 months of essential expenses."
    )
    advice.append(
        "Review statements monthly. Even a 5% reduction in your top category adds up over time."
    )

    return advice


st.set_page_config(page_title="Expense Tracker", page_icon="💰", layout="wide")
st.title("Expense Tracker")
st.caption("Upload bank statements from different banks and formats to analyze spending.")

uploaded_file = st.file_uploader(
    "Upload a bank statement (PDF, Excel, or CSV)",
    type=["pdf", "xlsx", "csv"],
)

if uploaded_file:
    df, source_type = load_statement(uploaded_file)

    if df is None:
        st.error("Could not read this file. Try exporting as CSV or Excel from your bank.")
        st.stop()

    if df.empty:
        st.warning(
            "No transactions were detected. PDF layouts vary by bank — "
            "try downloading a CSV or Excel export if available."
        )
        st.stop()

    df, spending_df = build_spending_dataframe(df)
    category_totals = spending_by_category(spending_df)
    total_spent = spending_df["spend"].sum() if not spending_df.empty else 0
    total_income = df[(~df["is_transfer"]) & (df["amount"] > 0)]["amount"].sum()
    period_label = df["month"].iloc[0] if not df.empty else "Statement period"

    st.success(f"Loaded **{source_type}** with **{len(df)}** transactions.")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Spending", f"${total_spent:,.2f}")
    col2.metric("Deposits / Credits", f"${total_income:,.2f}")
    col3.metric("Net Cash Flow", f"${total_income - total_spent:,.2f}")
    col4.metric("Period", period_label)

    st.subheader("Spending by Category")
    if category_totals.empty:
        st.info("No spending transactions found after excluding transfers.")
    else:
        chart_col, table_col = st.columns([1.2, 1])
        with chart_col:
            fig, ax = plt.subplots(figsize=(6, 4))
            category_totals.plot(kind="barh", ax=ax, color="#4C78A8")
            ax.set_xlabel("Amount ($)")
            ax.set_ylabel("")
            ax.set_title("Where your money went")
            st.pyplot(fig)

        with table_col:
            summary = category_totals.reset_index()
            summary.columns = ["Category", "Amount"]
            summary["Share"] = (summary["Amount"] / total_spent * 100).round(1).astype(str) + "%"
            summary["Amount"] = summary["Amount"].map(lambda x: f"${x:,.2f}")
            st.dataframe(summary, use_container_width=True, hide_index=True)

    st.subheader("Where to Spend Less")
    for tip in generate_savings_suggestions(spending_df, category_totals, total_spent):
        st.markdown(f"- {tip}")

    st.subheader("Financial Advice")
    for tip in generate_financial_advice(df, spending_df, total_spent, total_income):
        st.markdown(f"- {tip}")

    with st.expander("Top merchants"):
        merchants = top_merchants(spending_df)
        if merchants.empty:
            st.write("No merchant data available.")
        else:
            merchant_df = merchants.reset_index()
            merchant_df.columns = ["Description", "Amount"]
            merchant_df["Amount"] = merchant_df["Amount"].map(lambda x: f"${x:,.2f}")
            st.dataframe(merchant_df, use_container_width=True, hide_index=True)

    with st.expander("All transactions"):
        display_df = df.copy()
        display_df["amount"] = display_df["amount"].map(lambda x: f"${x:,.2f}")
        st.dataframe(display_df, use_container_width=True, hide_index=True)

else:
    st.info(
        "Supported uploads: PDF, Excel (.xlsx), and CSV exports from most banks. "
        "Transfers between your own accounts are excluded from spending totals."
    )
