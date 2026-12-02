# =============================================================================
# 파일명: generator.py
# 경로: src/data_analytics/generator.py
# 목적: 실무형 스타트업 비즈니스 합성 데이터셋을 생성함
# 작성자: 개발팀
# 작성일: 2026-09-30
# 수정일: 2026-09-30
# =============================================================================

"""스타트업 비즈니스 지표용 합성 데이터셋 생성기

기본 거래·가입·퍼널 데이터는 고정 지역 시드로 생성하며 프로세스 전역 Python 난수 상태를 변경하지 않음
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from data_analytics._numeric_validation import validate_integer_count
from data_analytics.config import SAMPLES_DATA_DIR


def generate_datasets() -> None:
    rng = random.Random(42)

    print("[*] Generating realistic startup dataset...")
    start_date = datetime(2025, 1, 1)
    end_date = datetime(2026, 3, 31)
    total_days = (end_date - start_date).days

    # 사용자 가입 데이터(2,500명)
    num_users = 2500
    channels = ["SEO 검색", "유료 광고(SNS)", "지인 추천(Referral)", "직접 유입(Direct)", "기술 블로그(Content)"]
    channel_weights = [0.35, 0.25, 0.15, 0.15, 0.10]
    initial_plans = ["Free", "Starter", "Pro"]
    plan_weights = [0.70, 0.20, 0.10]

    user_rows = []
    for uid in range(1, num_users + 1):
        signup_offset = rng.randint(0, total_days)
        signup_dt = start_date + timedelta(days=signup_offset)
        channel = rng.choices(channels, weights=channel_weights)[0]
        init_plan = rng.choices(initial_plans, weights=plan_weights)[0]
        user_rows.append(
            {
                "user_id": f"USR_{uid:05d}",
                "signup_date": signup_dt.strftime("%Y-%m-%d"),
                "channel": channel,
                "initial_plan": init_plan,
            }
        )

    users_df = pd.DataFrame(user_rows).sort_values("signup_date").reset_index(drop=True)
    users_csv = SAMPLES_DATA_DIR / "user_signups.csv"
    users_parquet = SAMPLES_DATA_DIR / "user_signups.parquet"
    users_df.to_csv(users_csv, index=False, encoding="utf-8")
    users_df.to_parquet(users_parquet, index=False)
    print(f"  ✓ Created {users_csv.name} & {users_parquet.name} ({len(users_df)} users)")

    # 월 반복 결제 거래(10,000건)
    plan_prices = {"Starter": 29000, "Pro": 99000, "Enterprise": 390000}
    tx_rows = []
    tx_id = 1000

    for _, user in users_df.iterrows():
        uid = user["user_id"]
        signup_dt = datetime.strptime(user["signup_date"], "%Y-%m-%d")
        current_plan = user["initial_plan"]

        if current_plan == "Free":
            if rng.random() < 0.15:
                signup_dt += timedelta(days=rng.randint(5, 60))
                current_plan = "Starter"
            else:
                continue

        sim_dt = signup_dt
        while sim_dt <= end_date:
            churn_prob = 0.04 if current_plan == "Pro" else 0.08
            if rng.random() < churn_prob and sim_dt > signup_dt:
                break

            if current_plan == "Starter" and rng.random() < 0.05:
                current_plan = "Pro"

            amount = plan_prices[current_plan]
            tx_rows.append(
                {
                    "transaction_id": f"TX_{tx_id}",
                    "user_id": uid,
                    "transaction_date": sim_dt.strftime("%Y-%m-%d"),
                    "plan": current_plan,
                    "amount": amount,
                    "status": "PAID",
                }
            )
            tx_id += 1
            sim_dt += timedelta(days=30)

    tx_df = pd.DataFrame(tx_rows).sort_values("transaction_date").reset_index(drop=True)
    tx_csv = SAMPLES_DATA_DIR / "transactions.csv"
    tx_parquet = SAMPLES_DATA_DIR / "transactions.parquet"
    tx_df.to_csv(tx_csv, index=False, encoding="utf-8")
    tx_df.to_parquet(tx_parquet, index=False)
    print(f"  ✓ Created {tx_csv.name} & {tx_parquet.name} ({len(tx_df)} transactions)")

    # 제품 퍼널 이벤트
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
            funnel_rows.append(
                {
                    "stage": stage_name,
                    "user_id": f"VIS_{u:06d}",
                }
            )

    funnel_df = pd.DataFrame(funnel_rows)
    funnel_csv = SAMPLES_DATA_DIR / "funnel_events.csv"
    funnel_df.to_csv(funnel_csv, index=False, encoding="utf-8")
    print(f"  ✓ Created {funnel_csv.name} ({len(funnel_df)} funnel events)")

    print("[*] Sample datasets successfully generated in data/samples/!\n")


def generate_high_volume_event_stream(
    n_events: int = 50000,
    output_path: Path | None = None,
    random_state: int = 42,
) -> Path:
    """열 지향 Parquet 형식으로 텔레메트리와 클릭스트림 이벤트를 생성함

`random_state`는 지역 NumPy 레거시 RNG의 시드이며 프로세스 전역 NumPy 난수 상태를 변경하지 않음 같은 시드는 같은 난수 스트림을 사용함
`n_events`는 0 이상의 정수이며 0이면 열 스키마를 유지한 빈 이벤트 Parquet를 생성함 `random_state`는 0부터 2**32 - 1까지의 정수임 `output_path`는 `Path` 또는 `None`이어야 함
이 인수 검증과 RNG 초기화는 파일시스템 변경 전에 수행함
행을 Python 목록·NumPy 배열·DataFrame으로 한 번에 구성하며 인위적인 최대 행 수나 chunk 처리는 없음 큰 입력의 할당 실패는 호출자에게 전파되고 그 전에 만든 부모 디렉터리는 남을 수 있음
출력 부모 디렉터리를 먼저 만들고 Parquet 직렬화 오류는 호출자에게 전파함 쓰기 실패 시 디렉터리나 부분 파일을 정리하거나 롤백하지 않으며 기존 대상 파일은 저장 과정에서 교체될 수 있음 상대 출력 경로는 절대 경로로 바꾸지 않고 그대로 반환함
"""
    import numpy as np

    n_events = validate_integer_count(n_events, parameter_name="n_events", allow_zero=True)
    random_state = validate_integer_count(random_state, parameter_name="random_state", allow_zero=True)
    if random_state > np.iinfo(np.uint32).max:
        raise ValueError("random_state must be at most 4294967295.")
    if output_path is not None and not isinstance(output_path, Path):
        raise TypeError("output_path must be a pathlib.Path or None.")

    rng = np.random.RandomState(random_state)
    out_file = output_path or (SAMPLES_DATA_DIR / "clickstream_events.parquet")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    n_users = max(100, n_events // 25)
    n_sessions = max(500, n_events // 8)

    user_ids = [f"USR_{rng.randint(1, n_users):05d}" for _ in range(n_events)]
    session_ids = [f"SES_{rng.randint(1, n_sessions):06d}" for _ in range(n_events)]

    event_types = [
        "page_view",
        "search",
        "view_item",
        "add_to_cart",
        "checkout_start",
        "payment_success",
        "payment_failed",
    ]
    event_weights = [0.45, 0.20, 0.18, 0.08, 0.04, 0.04, 0.01]
    chosen_events = rng.choice(event_types, size=n_events, p=event_weights)

    devices = ["iOS", "Android", "Web_Desktop", "Web_Mobile"]
    device_weights = [0.38, 0.32, 0.22, 0.08]
    chosen_devices = rng.choice(devices, size=n_events, p=device_weights)

    latencies = rng.lognormal(mean=3.8, sigma=0.5, size=n_events).round(1)  # 밀리초
    status_codes = rng.choice([200, 201, 400, 404, 500], size=n_events, p=[0.94, 0.03, 0.01, 0.015, 0.005])

    base_time = pd.Timestamp("2025-01-01 00:00:00")
    seconds = rng.randint(0, 90 * 24 * 3600, size=n_events)
    timestamps = base_time + pd.to_timedelta(seconds, unit="s")

    df = (
        pd.DataFrame(
            {
                "event_id": [f"EVT_{i:08d}" for i in range(1, n_events + 1)],
                "timestamp": timestamps,
                "user_id": user_ids,
                "session_id": session_ids,
                "event_type": chosen_events,
                "device": chosen_devices,
                "latency_ms": latencies,
                "status_code": status_codes,
            }
        )
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    df.to_parquet(out_file, index=False, compression="snappy")
    return out_file
