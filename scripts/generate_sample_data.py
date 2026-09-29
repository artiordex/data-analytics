#!/usr/bin/env python3
"""Generate realistic startup business datasets for analytics, EDA, and reporting."""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from data_analytics.config import SAMPLES_DATA_DIR


def generate_datasets() -> None:
    random.seed(42)
    np.random.seed(42)

    print("[*] Generating realistic startup dataset...")
    start_date = datetime(2025, 1, 1)
    end_date = datetime(2026, 3, 31)
    total_days = (end_date - start_date).days

    # 1. User Signups (2,500 users)
    num_users = 2500
    channels = ["SEO 검색", "유료 광고(SNS)", "지인 추천(Referral)", "직접 유입(Direct)", "기술 블로그(Content)"]
    channel_weights = [0.35, 0.25, 0.15, 0.15, 0.10]
    initial_plans = ["Free", "Starter", "Pro"]
    plan_weights = [0.70, 0.20, 0.10]

    user_rows = []
    for uid in range(1, num_users + 1):
        signup_offset = random.randint(0, total_days)
        signup_dt = start_date + timedelta(days=signup_offset)
        channel = random.choices(channels, weights=channel_weights)[0]
        init_plan = random.choices(initial_plans, weights=plan_weights)[0]
        user_rows.append({
            "user_id": f"USR_{uid:05d}",
            "signup_date": signup_dt.strftime("%Y-%m-%d"),
            "channel": channel,
            "initial_plan": init_plan,
        })

    users_df = pd.DataFrame(user_rows).sort_values("signup_date").reset_index(drop=True)
    users_csv = SAMPLES_DATA_DIR / "user_signups.csv"
    users_parquet = SAMPLES_DATA_DIR / "user_signups.parquet"
    users_df.to_csv(users_csv, index=False, encoding="utf-8")
    users_df.to_parquet(users_parquet, index=False)
    print(f"  ✓ Created {users_csv.name} & {users_parquet.name} ({len(users_df)} users)")

    # 2. Monthly Recurring Billing Transactions (10,000 records)
    plan_prices = {"Starter": 29000, "Pro": 99000, "Enterprise": 390000}
    tx_rows = []
    tx_id = 1000

    for _, user in users_df.iterrows():
        uid = user["user_id"]
        signup_dt = datetime.strptime(user["signup_date"], "%Y-%m-%d")
        current_plan = user["initial_plan"]

        # Only users with paid plans generate billing transactions
        if current_plan == "Free":
            # 15% conversion probability to Starter within 60 days
            if random.random() < 0.15:
                signup_dt += timedelta(days=random.randint(5, 60))
                current_plan = "Starter"
            else:
                continue

        # Simulate monthly retention up to end_date
        sim_dt = signup_dt
        while sim_dt <= end_date:
            # Monthly churn probability: 4% for Pro, 8% for Starter
            churn_prob = 0.04 if current_plan == "Pro" else 0.08
            if random.random() < churn_prob and sim_dt > signup_dt:
                break

            # 5% chance of upgrade from Starter to Pro
            if current_plan == "Starter" and random.random() < 0.05:
                current_plan = "Pro"

            amount = plan_prices[current_plan]
            tx_rows.append({
                "transaction_id": f"TX_{tx_id}",
                "user_id": uid,
                "transaction_date": sim_dt.strftime("%Y-%m-%d"),
                "plan": current_plan,
                "amount": amount,
                "status": "PAID",
            })
            tx_id += 1
            # Advance 1 month (~30 days)
            sim_dt += timedelta(days=30)

    tx_df = pd.DataFrame(tx_rows).sort_values("transaction_date").reset_index(drop=True)
    tx_csv = SAMPLES_DATA_DIR / "transactions.csv"
    tx_parquet = SAMPLES_DATA_DIR / "transactions.parquet"
    tx_df.to_csv(tx_csv, index=False, encoding="utf-8")
    tx_df.to_parquet(tx_parquet, index=False)
    print(f"  ✓ Created {tx_csv.name} & {tx_parquet.name} ({len(tx_df)} transactions)")

    # 3. Product Funnel Events
    funnel_stages = [
        ("1. 방문(Visit)", 1.0),
        ("2. 가입(Signup)", 0.32),
        ("3. 온보딩(Onboarding)", 0.22),
        ("4. 활성 사용(Active)", 0.14),
        ("5. 유료 구독(Paid)", 0.065),
    ]

    funnel_rows = []
    base_visitors = 12000
    for stage_name, drop_rate in funnel_stages:
        stage_users = int(base_visitors * drop_rate)
        for u in range(stage_users):
            funnel_rows.append({
                "stage": stage_name,
                "user_id": f"VIS_{u:06d}",
            })

    funnel_df = pd.DataFrame(funnel_rows)
    funnel_csv = SAMPLES_DATA_DIR / "funnel_events.csv"
    funnel_df.to_csv(funnel_csv, index=False, encoding="utf-8")
    print(f"  ✓ Created {funnel_csv.name} ({len(funnel_df)} funnel events)")

    print("[*] Sample datasets successfully generated in data/samples/!\n")


if __name__ == "__main__":
    generate_datasets()
