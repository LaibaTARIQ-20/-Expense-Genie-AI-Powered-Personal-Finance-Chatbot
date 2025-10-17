# =============================
# File: chatbot.py  (full drop-in with category + merchant + budgeting + trend + savings + investment + debt Q&A)
# =============================
from __future__ import annotations
import os
import re
import pandas as pd
from typing import Optional

RULE_HINT = "Ask me about total spent, largest expense, salary, category/merchant spend, budgeting splits, trends, savings goals, investments, or debts."


def _safe_float_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").fillna(0.0)


def _summarize_transactions(transactions: pd.DataFrame, max_rows: int = 200) -> dict:
    df = transactions.copy()
    if "amount" in df.columns:
        df["amount"] = _safe_float_series(df["amount"])
    keep_cols = [c for c in ["date", "description", "category", "amount"] if c in df.columns]
    df = df[keep_cols].tail(max_rows)

    summary = {}
    if "amount" in df.columns:
        summary["total_spent"] = float(df["amount"].sum())
        if not df.empty:
            row = df.loc[df["amount"].idxmax()]
            summary["largest_expense"] = {
                "description": str(row.get("description", "")),
                "amount": float(row.get("amount", 0.0)),
                "date": str(row.get("date", ""))
            }
    if "category" in df.columns:
        cat = df.groupby(df["category"].astype(str))["amount"].sum().sort_values(ascending=False).head(12)
        summary["by_category"] = cat.round(2).to_dict()
    summary["sample"] = df.tail(20).to_dict(orient="records")
    return summary


def _llm_answer(user_query: str, tx_context: dict, model: str, api_key: Optional[str]) -> Optional[str]:
    api_key = api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI  # type: ignore
        client = OpenAI(api_key=api_key)
        system = (
            "You are a helpful personal finance assistant. "
            "Use provided transaction data to compute and explain clearly. "
            "If data is insufficient, say so and suggest next steps. "
            "Amounts are in GBP unless specified."
        )
        user = f"User question: {user_query}\n\nTransaction summary (JSON):\n{tx_context}"
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.2,
        )
        return resp.choices[0].message.content
    except Exception:
        return None


def _extract_month(user_query: str) -> Optional[int]:
    months = {
        "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
        "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12
    }
    for name, num in months.items():
        if name in user_query:
            return num
    match = re.search(r"\b(\d{1,2})/(\d{4})\b", user_query)
    if match:
        return int(match.group(1))
    return None


def _parse_budgeting_request(uq: str) -> Optional[list[float]]:
    match = re.search(r"(\d{1,2})[ /-](\d{1,2})[ /-](\d{1,2})", uq)
    if match:
        parts = [int(match.group(i)) for i in range(1, 4)]
        if sum(parts) == 100:
            return [p / 100 for p in parts]
    return None


def _parse_savings_goal(uq: str) -> Optional[float]:
    match = re.search(r"save[ s]*£?(\d+[,.]?\d*)", uq)
    if match:
        try:
            return float(match.group(1).replace(",", ""))
        except ValueError:
            return None
    return None


def query_bot(user_query: str, transactions: pd.DataFrame, model: Optional[str] = None, api_key: Optional[str] = None) -> str:
    uq = (user_query or "").lower().strip()
    if transactions is None or transactions.empty:
        if model:
            ans = _llm_answer(user_query, {"note": "no transactions provided"}, model, api_key)
            if ans:
                return ans
        return "I don't have your transactions yet. Upload a CSV so I can analyse your spending."

    if "amount" in transactions.columns:
        transactions["amount"] = _safe_float_series(transactions["amount"])

    # --- Rule-based queries ---
    if "total spent" in uq:
        total = transactions["amount"].sum()
        return f"Total spent: £{total:,.2f}"

    if "largest expense" in uq or "biggest" in uq:
        row = transactions.loc[transactions["amount"].idxmax()]
        return f"Largest expense: {row.get('description','')} £{row['amount']:,.2f}"

    if "salary" in uq or "income" in uq:
        if "category" in transactions.columns:
            income = transactions[transactions["category"].str.lower() == "income"]
            if not income.empty:
                return f"Total income: £{income['amount'].sum():,.2f}"

    # --- Category spend queries ---
    if ("spend on" in uq or "spent on" in uq) and "category" in transactions.columns:
        match = re.search(r"spen[dt] on ([a-zA-Z ]+)", uq)
        if match:
            category = match.group(1).strip()
            month = _extract_month(uq)
            df = transactions.copy()
            if month and "date" in df.columns:
                df["month"] = pd.to_datetime(df["date"], errors="coerce").dt.month
                df = df[df["month"] == month]
            mask = df["category"].str.lower().str.contains(category.lower())
            total = df.loc[mask, "amount"].sum()
            if total > 0:
                return f"You spent £{total:,.2f} on {category}{' in month ' + str(month) if month else ''}."
            else:
                return f"I couldn’t find spending in category '{category}'."

    # --- Merchant spend queries ---
    if ("at " in uq or "with " in uq or "from " in uq) and "description" in transactions.columns:
        match = re.search(r"(?:at|with|from) ([a-zA-Z0-9 &]+)", uq)
        if match:
            merchant = match.group(1).strip()
            month = _extract_month(uq)
            df = transactions.copy()
            if month and "date" in df.columns:
                df["month"] = pd.to_datetime(df["date"], errors="coerce").dt.month
                df = df[df["month"] == month]
            mask = df["description"].str.lower().str.contains(merchant.lower())
            total = df.loc[mask, "amount"].sum()
            if total > 0:
                return f"You spent £{total:,.2f} at {merchant}{' in month ' + str(month) if month else ''}."
            else:
                return f"I couldn’t find spending at merchant '{merchant}'."

    # --- Budgeting queries ---
    if "split" in uq or "%" in uq or re.search(r"\d{1,2}/\d{1,2}/\d{1,2}", uq):
        ratios = _parse_budgeting_request(uq)
        if ratios and "amount" in transactions.columns:
            total_income = transactions["amount"].sum()
            essentials, wants, savings = [total_income * r for r in ratios]
            return (
                f"Budget suggestion based on {int(ratios[0]*100)}/{int(ratios[1]*100)}/{int(ratios[2]*100)} rule:\n"
                f"Essentials: £{essentials:,.2f}\n"
                f"Wants: £{wants:,.2f}\n"
                f"Savings: £{savings:,.2f}"
            )

    # --- Trend / Forecast queries ---
    if "trend" in uq or "compare" in uq or "forecast" in uq:
        if "date" in transactions.columns:
            df = transactions.copy()
            df["month"] = pd.to_datetime(df["date"], errors="coerce").dt.to_period("M")
            monthly = df.groupby("month")["amount"].sum().sort_index()
            if len(monthly) >= 2:
                last, prev = monthly.iloc[-1], monthly.iloc[-2]
                diff = last - prev
                pct = (diff / prev * 100) if prev != 0 else 0
                trend = "up" if diff > 0 else "down" if diff < 0 else "flat"
                return (
                    f"Spending trend: {trend}.\n"
                    f"Last month: £{last:,.2f}, Previous: £{prev:,.2f}.\n"
                    f"Change: £{diff:,.2f} ({pct:+.1f}%)."
                )
            else:
                return "Not enough monthly data to calculate trend."

    # --- Savings goal queries ---
    if "save" in uq or "savings goal" in uq:
        goal = _parse_savings_goal(uq)
        if goal and "category" in transactions.columns:
            income = transactions[transactions["category"].str.lower() == "income"]["amount"].sum()
            expenses = transactions[transactions["category"].str.lower() != "income"]["amount"].sum()
            savings = income - expenses
            status = "on track ✅" if savings >= goal else "behind ⚠️"
            return f"Your savings so far: £{savings:,.2f}. Goal: £{goal:,.2f}. You are {status}."

    # --- Investment queries ---
    if "invest" in uq or "investment" in uq:
        if "category" in transactions.columns:
            invest_txns = transactions[transactions["category"].str.lower().str.contains("invest")]
            if not invest_txns.empty:
                invested = invest_txns["amount"].sum()
                income = transactions[transactions["category"].str.lower() == "income"]["amount"].sum()
                pct = (invested / income * 100) if income > 0 else 0
                return f"You invested £{invested:,.2f}, which is {pct:.1f}% of your income."
            else:
                return "I couldn’t find any investment transactions."

    # --- Debt / Loan queries ---
    if "debt" in uq or "loan" in uq or "credit" in uq:
        if "category" in transactions.columns:
            debt_txns = transactions[transactions["category"].str.lower().str.contains("debt|loan|credit")]
            if not debt_txns.empty:
                owed = debt_txns["amount"].sum()
                return f"Your debt/loan related transactions total £{owed:,.2f}."
            else:
                return "I couldn’t find any debt or loan transactions."

    # --- Fall back to LLM ---
    if model:
        context = _summarize_transactions(transactions)
        ans = _llm_answer(user_query, context, model, api_key)
        if ans:
            return ans

    return RULE_HINT


# =============================
# File: streamlit_app.py  (patch snippet)
# =============================
CHATBOT_SNIPPET = r"""
st.write("### Finance Chatbot")
ai_enabled = st.checkbox("🤖 Enable AI answers (LLM)", value=True)
model = None
api_key = None
if ai_enabled:
    model = st.selectbox("LLM model", ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"], index=0)
    api_key = st.text_input("OpenAI API Key", type="password", help="Not stored; used only for this session")

user_query = st.text_input("Ask a finance question:")
if user_query:
    bot_response = query_bot(user_query, user_txns, model=model if ai_enabled else None, api_key=api_key)
    st.write(bot_response)
"""
