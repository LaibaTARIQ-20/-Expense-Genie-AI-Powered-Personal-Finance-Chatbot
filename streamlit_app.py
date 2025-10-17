# -*- coding: utf-8 -*-
"""streamlit_app.py"""

import sys, os
import pandas as pd
import streamlit as st
from datetime import datetime

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from pipeline.transaction_classification import classify_transaction
from pipeline.transaction_aggregation import aggregate_transactions
from pipeline.personality_classification import classify_personality
from pipeline.behaviour_analysis import analyze_behaviour
from pipeline.budget_recommendation import recommend_monthly_budget, recommend_future_budget
from pipeline.alerts import advanced_alerts
from pipeline.weekly_monthly_summary import generate_summary
from pipeline.chatbot import query_bot

st.set_page_config(page_title="Personalized Finance Assistant", layout="wide")
st.title("💰 Personalized Finance Assistant")

# --- Upload Transactions ---
uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])
if uploaded_file:
    transactions = pd.read_csv(uploaded_file)
    st.sidebar.success("File loaded successfully!")

    # --- Ask for user_id ---
    user_id = st.sidebar.text_input("Enter your User ID:")
    if user_id:
        user_txns = transactions[transactions['user_id'] == user_id]
        if user_txns.empty:
            st.warning("No transactions found for this User ID.")
        else:
            st.write(f"### Recent transactions for User {user_id}")
            st.write(user_txns.tail(5))

            # --- Transaction Classification ---
            if st.checkbox("Do you want to see Transaction Classification?"):
                user_txns['category'] = user_txns.apply(classify_transaction, axis=1)
                st.write(user_txns[['description', 'amount', 'category']])


            # --- Transaction Aggregation ---
            if st.checkbox("Do you want to see Transaction Aggregation?"):
                period = st.selectbox("Select period", ["daily", "weekly", "monthly"])
                if period == "monthly":
                    month = st.number_input("Enter month number (1-12)", min_value=1, max_value=12)
                    user_txns['month'] = pd.to_datetime(user_txns['date']).dt.month
                    filtered_txns = user_txns[user_txns['month'] == month]
                    aggregation = aggregate_transactions(filtered_txns)
                else:
                    aggregation = aggregate_transactions(user_txns)
                st.write(aggregation)

            # --- Personality Classification ---
            # --- Personality Classification ---
            st.write("### Personality Classification")
            period = st.selectbox("Select personality classification period", 
                                  ["overall", "monthly", "weekly", "monthly_user", "weekly_user", "whole_personality"])

            if period == "monthly":
                month = st.number_input("Enter month number (1-12)", min_value=1, max_value=12)
                user_txns['month'] = pd.to_datetime(user_txns['date']).dt.month
                filtered_txns = user_txns[user_txns['month'] == month]
                personality = classify_personality(filtered_txns, period="monthly")

            elif period == "weekly":
                personality = classify_personality(user_txns, period="weekly")

            elif period == "whole_personality":
                personality = classify_personality(user_txns)
                st.write(f"User’s overall personality: **{personality['whole_personality']}**")
                personality = None  # don’t dump all results

            else:
                personality = classify_personality(user_txns, period=period)

            if personality is not None:
                st.write(personality)


            # --- Behaviour Analysis ---
            st.write("### Behaviour Analysis")
            month_behav = st.number_input("Select month for behaviour analysis (1-12)", min_value=1, max_value=12)
            user_txns['month'] = pd.to_datetime(user_txns['date']).dt.month
            filtered_txns = user_txns[user_txns['month'] == month_behav]
            behaviour = analyze_behaviour(filtered_txns)
            st.write(behaviour)

            # --- Budget Recommendation ---
            if st.checkbox("Do you want Budget Recommendation?"):
                option = st.radio("Choose recommendation type:", 
                                  ["Based on Past Month (old)", "Future Projection (new)"])

                if option == "Based on Past Month (old)":
                    saving_percentage = st.slider("Select Savings Percentage", min_value=0, max_value=50, value=20, step=5)
                    recommendations = recommend_monthly_budget(user_txns, saving_percentage)

                    if recommendations:
                        for rec in recommendations:
                            st.subheader(f"📅 {rec['month']}")
                            st.write(f"**Income:** £{rec['income']:,.2f}")
                            st.write(f"**Savings ({saving_percentage}%):** £{rec['savings']:,.2f}")

                            df = rec['categories'].copy()
                            df['amount'] = df['amount'].apply(lambda x: f"£{x:,.2f}")
                            df['recommended_budget'] = df['recommended_budget'].apply(lambda x: f"£{x:,.2f}")
                            st.dataframe(df)

                            # Bar chart
                            st.bar_chart(rec['categories'].set_index('category')['recommended_budget'])

                            # Pie chart (Savings vs Expenses)
                            import matplotlib.pyplot as plt
                            fig, ax = plt.subplots()
                            ax.pie(
                                [rec['savings'], rec['income'] - rec['savings']],
                                labels=['Savings','Expenses'],
                                autopct='%1.1f%%',
                                startangle=90
                            )
                            ax.axis("equal")
                            st.pyplot(fig)

                else:  # Future Projection (new)
                    next_income = st.number_input("Enter expected income for next month", min_value=0, value=10000, step=500)
                    saving_percentage = st.slider("Select Savings Percentage", min_value=0, max_value=50, value=25, step=5)
                    rec = recommend_future_budget(user_txns, next_income, saving_percentage)

                    if rec:
                        st.subheader("📅 Next Month Projection")
                        st.write(f"**Income:** £{rec['income']:,.2f}")
                        st.write(f"**Savings ({saving_percentage}%):** £{rec['savings']:,.2f}")
                        st.write(f"**Spending Budget:** £{rec['spending_budget']:,.2f}")

                        df = rec['categories'].copy()
                        df['proportion'] = df['proportion'].apply(lambda x: f"{x:.1%}")
                        df['recommended_budget'] = df['recommended_budget'].apply(lambda x: f"£{x:,.2f}")
                        st.dataframe(df)

                        # Bar chart (per-category budget)
                        st.bar_chart(rec['categories'].set_index('category')['recommended_budget'])

                        import matplotlib.pyplot as plt

                        # Pie chart (Savings vs Expenses)
                        fig, ax = plt.subplots()
                        ax.pie(
                            [rec['savings'], rec['spending_budget']],
                            labels=['Savings','Expenses'],
                            autopct='%1.1f%%',
                            startangle=90
                        )
                        ax.axis("equal")
                        st.pyplot(fig)

                        # Pie chart (Expense breakdown by category)
                        fig2, ax2 = plt.subplots()
                        ax2.pie(
                            rec['categories']['recommended_budget'],
                            labels=rec['categories']['category'],
                            autopct='%1.1f%%',
                            startangle=90
                        )
                        ax2.axis("equal")
                        st.pyplot(fig2)

            # --- Alerts ---
            if st.checkbox("Do you want to set Alerts?"):
                all_alerts = advanced_alerts(user_txns, recommendations if 'recommendations' in locals() else None, savings_goal=500)

                if all_alerts:
                    for alert in all_alerts[:10]:  # show up to 10 alerts
                        if "✅" in alert:
                            st.success(alert)
                        else:
                            st.warning(alert)
                else:
                    st.success("✅ No alerts. You're on track with your budget!")

            # --- Chatbot ---
            st.write("### Finance Chatbot")
            user_query = st.text_input("Ask a finance question:")
            if user_query:
                bot_response = query_bot(user_query, user_txns)
                st.write(bot_response)
else:
    st.info("Upload your transactions CSV to get started.")
