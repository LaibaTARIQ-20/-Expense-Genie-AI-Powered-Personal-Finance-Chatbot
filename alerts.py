import pandas as pd

# --- Budget-based alerts ---
def check_budget_alerts(transactions, recommendations):
    alerts = []
    if not recommendations:
        return alerts

    for rec in recommendations:
        rec_df = rec['categories'].copy()
        month = rec['month']
        
        # Actual spend by category for that month
        if 'date' in transactions.columns:
            transactions['month'] = pd.to_datetime(transactions['date']).dt.month
        actual_spend = transactions[transactions['month'] == month].groupby('category')['amount'].sum()

        for _, row in rec_df.iterrows():
            cat = row['category']
            budget = row['recommended_budget']
            spent = actual_spend.get(cat, 0)

            if spent > budget:
                alerts.append(f"⚠️ You have exceeded the budget for {cat} in {month}. Spent: £{spent:.2f}, Budget: £{budget:.2f}")
            elif spent > 0.8 * budget:
                alerts.append(f"⚠️ You are close to exceeding the budget for {cat} in {month}. Spent: £{spent:.2f}, Budget: £{budget:.2f}")
    return alerts


# --- Advanced alerts ---
def overspending_trend_alerts(transactions):
    alerts = []
    if 'date' in transactions.columns:
        transactions['date'] = pd.to_datetime(transactions['date'])
        weekly_spend = transactions.groupby(transactions['date'].dt.isocalendar().week)['amount'].sum()
        if len(weekly_spend) > 1:
            if weekly_spend.iloc[-1] > 1.3 * weekly_spend.mean():
                alerts.append("⚠️ Your spending last week was 30% higher than your average weekly spend.")
    return alerts


def income_drop_alerts(transactions):
    alerts = []
    income_txns = transactions[transactions['category'] == 'income']
    if not income_txns.empty:
        monthly_income = income_txns.groupby(pd.to_datetime(income_txns['date']).dt.month)['amount'].sum()
        if len(monthly_income) > 1:
            if monthly_income.iloc[-1] < 0.8 * monthly_income.mean():
                alerts.append("⚠️ Your income this month is 20% lower than your average monthly income.")
    return alerts


def savings_goal_alerts(transactions, savings_goal=500):
    alerts = []
    expenses = transactions[transactions['category'] != 'income']['amount'].sum()
    income = transactions[transactions['category'] == 'income']['amount'].sum()
    savings = income - expenses
    if savings < savings_goal:
        alerts.append(f"⚠️ You saved only £{savings:.2f} this month, below your goal of £{savings_goal}.")
    else:
        alerts.append(f"✅ Great job! You met your savings goal with £{savings:.2f}.")
    return alerts


def subscription_alerts(transactions):
    alerts = []
    recurring = transactions.groupby('description')['amount'].count()
    subs = recurring[recurring > 2].index.tolist()
    for sub in subs:
        amounts = transactions[transactions['description'] == sub]['amount']
        avg_payment = abs(amounts.mean())
        last_payment = abs(amounts.iloc[-1])

        if last_payment > 1.2 * avg_payment:
            alerts.append(f"⚠️ Your subscription '{sub}' has increased from ~£{avg_payment:.2f} to £{last_payment:.2f}.")
        elif last_payment < 0.8 * avg_payment:
            alerts.append(f"ℹ️ Your subscription '{sub}' has decreased from ~£{avg_payment:.2f} to £{last_payment:.2f}.")
    return alerts


def category_spike_alerts(transactions):
    alerts = []
    category_spend = transactions.groupby('category')['amount'].sum()
    for cat, spent in category_spend.items():
        avg = transactions[transactions['category'] == cat]['amount'].mean()
        if avg > 0 and spent > 2 * avg:
            alerts.append(f"⚠️ Your spending in '{cat}' is unusually high this month.")
    return alerts


# --- Master function to collect all alerts ---
def advanced_alerts(transactions, recommendations=None, savings_goal=500):
    alerts = []
    if recommendations:
        alerts.extend(check_budget_alerts(transactions, recommendations))
    alerts.extend(overspending_trend_alerts(transactions))
    alerts.extend(income_drop_alerts(transactions))
    alerts.extend(savings_goal_alerts(transactions, savings_goal))
    alerts.extend(subscription_alerts(transactions))
    alerts.extend(category_spike_alerts(transactions))
    return alerts
