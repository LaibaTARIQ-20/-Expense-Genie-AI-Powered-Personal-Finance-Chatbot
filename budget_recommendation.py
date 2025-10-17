import pandas as pd

def recommend_monthly_budget(transactions, saving_percentage=20):
    """
    Old method: Uses actual past month income/expenses and scales them 
    into a recommended budget.
    """
    transactions['amount'] = transactions['amount'].astype(float)
    transactions['date'] = pd.to_datetime(transactions['date'], errors='coerce')
    transactions['month'] = transactions['date'].dt.to_period('M')

    income_data = transactions[transactions['category'].str.lower() == 'income']
    expense_data = transactions[transactions['category'].str.lower() != 'income'].copy()
    expense_data['amount'] = expense_data['amount'].abs()

    monthly_income = income_data.groupby('month')['amount'].sum().reset_index()
    monthly_expenses = expense_data.groupby(['month','category'])['amount'].sum().reset_index()

    recommendations = []
    for _, row in monthly_income.iterrows():
        month = row['month']
        income = row['amount']
        saving_amount = income * (saving_percentage / 100)
        spending_budget = income - saving_amount

        month_expenses = monthly_expenses[monthly_expenses['month'] == month]
        total_spent = month_expenses['amount'].sum()

        if total_spent > 0:
            month_expenses = month_expenses.copy()
            month_expenses['recommended_budget'] = (month_expenses['amount'] / total_spent) * spending_budget
            recommendations.append({
                'month': str(month),
                'income': income,
                'savings': saving_amount,
                'categories': month_expenses[['category','amount','recommended_budget']]
            })
    return recommendations


def recommend_future_budget(transactions, next_month_income, saving_percentage=25):
    """
    Recommend a budget for the next month based on historical expense proportions.

    Parameters:
        transactions (DataFrame): Must contain ['date','category','amount']
        next_month_income (float): Projected income for next month
        saving_percentage (float): % of income to save

    Returns:
        dict: {income, savings, spending_budget, categories DataFrame}
    """
    transactions['amount'] = transactions['amount'].astype(float)
    transactions['date'] = pd.to_datetime(transactions['date'], errors='coerce')

    # Only expenses (exclude income rows)
    expenses = transactions[transactions['category'].str.lower() != 'income'].copy()
    expenses['amount'] = expenses['amount'].abs()

    # Historical proportions
    category_totals = expenses.groupby('category')['amount'].sum().reset_index()
    total_expenses = category_totals['amount'].sum()
    if total_expenses == 0:
        return None
    category_totals['proportion'] = category_totals['amount'] / total_expenses

    # Apply next month income + savings
    savings = next_month_income * (saving_percentage / 100)
    spending_budget = next_month_income - savings
    category_totals['recommended_budget'] = category_totals['proportion'] * spending_budget

    return {
        'income': next_month_income,
        'savings': savings,
        'spending_budget': spending_budget,
        'categories': category_totals[['category','proportion','recommended_budget']]
    }
