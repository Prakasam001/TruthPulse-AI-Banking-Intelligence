"""Deterministic synthetic banking review dataset generator for TruthPulse.

All generated records are clearly marked as synthetic (source_type='synthetic' or
'sample_synthetic') and are designed for reproducible ML training, evaluation,
and prototype testing without fabricating real customer data.
"""

from __future__ import annotations

import random
from datetime import date, timedelta
from pathlib import Path
from typing import List, Dict, Tuple

import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DATASETS_DIR, RANDOM_SEED, BANKING_ISSUE_CATEGORIES


# ---------------------------------------------------------------------------
# Compositional templates for banking issues, sentiments, and emotions
# ---------------------------------------------------------------------------

ISSUE_PHRASES: Dict[str, List[str]] = {
    "UPI Payments": [
        "UPI payment failed at the merchant counter",
        "cannot send money via UPI ID today",
        "UPI QR code scan keeps timing out",
        "my UPI transfer got stuck in processing",
        "UPI app is not linking with my bank account",
        "UPI PIN verification failed repeatedly",
        "instant UPI payment did not go through",
    ],
    "Failed Transactions": [
        "my transaction failed but the balance dropped",
        "online bill payment failed three times in a row",
        "transfer failed with an unknown server error",
        "payment was declined even with sufficient balance",
        "NEFT transfer failed without any clear reason",
        "IMPS transaction failed right after OTP entry",
        "checkout payment failed and showed timeout",
    ],
    "Duplicate Transactions": [
        "money was deducted twice for the same order",
        "charged twice for a single utility bill",
        "duplicate debit appeared on my statement",
        "amount debited two times for one UPI transfer",
        "double charge happened during card checkout",
        "two identical debits were posted for one purchase",
    ],
    "Refund Delays": [
        "refund is still pending after 10 business days",
        "have not received my refund for the cancelled order",
        "failed transaction refund has not been credited yet",
        "waiting over two weeks for my refund to arrive",
        "refund reversal is delayed without any update",
        "no refund received even after ticket closure",
    ],
    "ATM Withdrawals": [
        "ATM did not dispense cash but debited my account",
        "ATM cash withdrawal failed and money was cut",
        "nearby bank ATM is always out of cash",
        "ATM machine got stuck during cash withdrawal",
        "cardless ATM withdrawal failed at the kiosk",
        "ATM dispensed partial cash and charged full amount",
    ],
    "Debit Cards": [
        "my debit card was blocked without prior notice",
        "new debit card delivery has been delayed for weeks",
        "contactless debit card tap is not working at stores",
        "debit card PIN reset option throws an error",
        "international debit card transactions are failing",
        "debit card annual fee was charged unexpectedly",
    ],
    "Credit Cards": [
        "credit card reward points were not credited properly",
        "credit card statement shows wrong billing amount",
        "credit card limit increase request was rejected without reason",
        "unable to activate my new credit card online",
        "credit card auto-pay failed and added a late fee",
        "credit card EMI conversion is not working in the portal",
    ],
    "Loan Processing": [
        "personal loan approval is stuck in verification for weeks",
        "home loan disbursement is taking forever",
        "loan EMI auto-debit happened twice this month",
        "loan foreclosure statement was not generated on time",
        "education loan documents were lost during branch review",
        "car loan interest rate changed without clear intimation",
    ],
    "Hidden Charges": [
        "unexpected hidden charges were deducted from my savings account",
        "SMS alert fee and maintenance charges were cut without warning",
        "charged an undisclosed convenience fee on transfer",
        "minimum balance penalty was applied unfairly",
        "hidden foreign markup fee appeared on my statement",
        "unexplained service charge debited last night",
    ],
    "Account Access": [
        "unable to login to my account even with correct password",
        "account got locked after a single password mistype",
        "OTP for account login never arrives on my phone",
        "biometric fingerprint login stopped working after update",
        "session expires immediately when I access my account",
        "forgot password reset link is broken",
    ],
    "KYC Verification": [
        "video KYC verification keeps disconnecting midway",
        "KYC update was rejected despite uploading clear documents",
        "account restricted because re-KYC status is stuck pending",
        "e-KYC Aadhaar OTP verification failed repeatedly",
        "branch asked me to submit KYC papers three times",
        "KYC approval has been pending for over a month",
    ],
    "Mobile Banking": [
        "mobile banking app crashes every time I open statements",
        "the banking app is extremely slow after the latest update",
        "mobile app freezes on the fund transfer screen",
        "cannot download PDF passbook from the mobile app",
        "push notifications in the mobile banking app do not work",
        "mobile app shows blank screen on Android",
    ],
    "Internet Banking": [
        "internet banking web portal throws 502 error during login",
        "net banking website logs me out while adding a beneficiary",
        "internet banking portal is down for maintenance every weekend",
        "cannot download tax certificate from net banking website",
        "web banking dashboard fails to load account summary",
        "desktop internet banking CAPTCHA does not refresh",
    ],
    "Customer Support": [
        "customer support did not respond to my email for days",
        "customer care executives disconnect the call mid-conversation",
        "support chatbot is useless and never connects to an agent",
        "raised a complaint ticket last week with no resolution",
        "helpline kept me on hold for 45 minutes and hung up",
        "branch staff and customer service gave contradictory answers",
    ],
    "Other Banking Issues": [
        "cheque book request has been pending for three weeks",
        "passbook printing machine at the branch is always broken",
        "nominee update form was not processed by the bank",
        "fixed deposit premature closure option is missing",
        "address change request is still not reflected in records",
        "locker renewal receipt was not issued on time",
    ],
}

NEGATIVE_OPENERS = [
    "Terrible experience.",
    "Very disappointing service.",
    "Completely frustrated with this bank.",
    "Worst banking experience I have had.",
    "Unacceptable service quality.",
    "Really angry about what happened.",
    "Pathetic handling of my request.",
    "Not happy at all.",
    "This is ridiculous.",
    "Poor reliability.",
]

NEGATIVE_CLOSERS = [
    "Please fix this immediately.",
    "I am considering closing my account.",
    "Never expected such poor service.",
    "No one takes responsibility.",
    "This has caused me serious inconvenience.",
    "Total waste of time.",
    "Still waiting for a proper resolution.",
    "Would not recommend this bank.",
]

POSITIVE_TEMPLATES = [
    ("Excellent banking application. Very easy to use and transfers are instant.", "Happiness", 5),
    ("Good banking app with smooth UPI payments and fast transfers.", "Happiness", 5),
    ("Very good mobile banking experience every day.", "Happiness", 5),
    ("Customer support resolved my debit card issue within minutes. Very helpful staff.", "Satisfaction", 5),
    ("Great internet banking portal with clear statements and zero hidden charges.", "Satisfaction", 5),
    ("Quick loan processing and transparent communication from the branch team.", "Happiness", 5),
    ("Reliable ATM network and instant SMS alerts for every transaction.", "Satisfaction", 4),
    ("Video KYC verification was completed in under five minutes. Impressed!", "Happiness", 5),
    ("Love the clean interface of the mobile banking app. No lags at all.", "Happiness", 5),
    ("My failed transaction refund was credited automatically within two hours.", "Satisfaction", 4),
    ("Credit card reward redemption is simple and works smoothly.", "Satisfaction", 4),
    ("Very satisfied with the account access security and quick OTP delivery.", "Satisfaction", 5),
    ("Helpful customer care team and seamless online fund transfers.", "Happiness", 5),
    ("Not bad at all, everything works well for daily banking.", "Satisfaction", 4),
    ("Fast NEFT and IMPS transfers, very dependable banking service.", "Satisfaction", 5),
    ("Easy to manage my debit card limits directly from the mobile app.", "Satisfaction", 4),
    ("Excellent service and very good app stability.", "Happiness", 5),
]

NEUTRAL_TEMPLATES = [
    ("Standard banking app with basic features for checking balance and transfers.", "Satisfaction", 3),
    ("The mobile banking update changed the menu layout, takes time to get used to.", "Satisfaction", 3),
    ("ATM withdrawal worked normally today, nothing special to report.", "Satisfaction", 3),
    ("Account statement download works fine on desktop internet banking.", "Satisfaction", 3),
    ("Completed my KYC update at the branch. Average waiting time.", "Satisfaction", 3),
    ("Used UPI and net banking this month; both functioned as usual.", "Satisfaction", 3),
    ("Credit card bill was generated on the expected date.", "Satisfaction", 3),
    ("Customer support answered my query after a short wait.", "Satisfaction", 3),
    ("Loan EMI was debited on schedule as per the mandate.", "Satisfaction", 3),
    ("The app is okay for routine balance checks and utility payments.", "Satisfaction", 3),
    ("Visited the branch for a cheque book request; process was routine.", "Satisfaction", 3),
    ("Received my replacement debit card in five working days.", "Satisfaction", 3),
]

MIXED_POSITIVES = [
    "Nice mobile banking interface",
    "UPI payments usually work fast",
    "Internet banking dashboard is clean",
    "Branch staff were polite",
    "Credit card rewards are decent",
    "Account opening was smooth",
    "ATM locations are convenient",
    "Biometric login works well",
]

MIXED_CONNECTORS = [
    ", however ",
    ", but ",
    ". On the downside, ",
    ", although ",
    ". Unfortunately, ",
]

# Emotion mapping for negative issues
ISSUE_EMOTION_MAP = {
    "Duplicate Transactions": "Anger",
    "Hidden Charges": "Anger",
    "Failed Transactions": "Frustration",
    "Refund Delays": "Frustration",
    "Customer Support": "Anger",
    "Account Access": "Frustration",
    "Mobile Banking": "Frustration",
    "Internet Banking": "Frustration",
    "KYC Verification": "Disappointment",
    "Loan Processing": "Disappointment",
    "ATM Withdrawals": "Anger",
    "Debit Cards": "Disappointment",
    "Credit Cards": "Disappointment",
    "UPI Payments": "Frustration",
    "Other Banking Issues": "Disappointment",
}


def _random_date(rng: random.Random, start: date, end: date) -> str:
    delta = (end - start).days
    return (start + timedelta(days=rng.randint(0, delta))).isoformat()


def generate_synthetic_dataset(n_total: int = 1500, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate a balanced, diverse synthetic banking review dataset."""
    rng = random.Random(seed)
    start_date = date(2026, 1, 1)
    end_date = date(2026, 12, 15)

    records: List[Dict] = []
    seen_texts = set()
    idx = 1

    # Target distribution:
    # ~42% Negative (single & multi-label across all 15 issues)
    # ~24% Positive
    # ~16% Neutral
    # ~18% Mixed
    n_negative = int(n_total * 0.42)
    n_positive = int(n_total * 0.24)
    n_neutral = int(n_total * 0.16)
    n_mixed = n_total - (n_negative + n_positive + n_neutral)

    # 1. Negative reviews (single-label and multi-label)
    issue_cycle = list(BANKING_ISSUE_CATEGORIES)
    for i in range(n_negative):
        primary_issue = issue_cycle[i % len(issue_cycle)]
        # 45% multi-label (2 or 3 issues)
        if rng.random() < 0.45:
            k = 2 if rng.random() < 0.7 else 3
            other_issues = [c for c in BANKING_ISSUE_CATEGORIES if c != primary_issue]
            chosen = [primary_issue] + rng.sample(other_issues, k - 1)
        else:
            chosen = [primary_issue]

        # Build unique natural text combining chosen issues
        for _attempt in range(25):
            parts = [rng.choice(ISSUE_PHRASES[iss]) for iss in chosen]
            joined_issues = " and ".join(parts) if len(parts) <= 2 else f"{parts[0]}, {parts[1]}, and {parts[2]}"
            opener = rng.choice(NEGATIVE_OPENERS) if rng.random() < 0.75 else ""
            closer = rng.choice(NEGATIVE_CLOSERS) if rng.random() < 0.75 else ""
            extra_neg = rng.choice([
                "",
                " Not acceptable at all.",
                " Still no update from the team.",
                " Never faced this issue earlier.",
                " Unable to complete urgent work.",
            ])
            text = f"{opener} {joined_issues[0].upper() + joined_issues[1:]}.{extra_neg} {closer}".strip()
            text = " ".join(text.split())
            if text not in seen_texts:
                seen_texts.add(text)
                break

        emotion = ISSUE_EMOTION_MAP.get(primary_issue, "Frustration")
        if "Anger" in [ISSUE_EMOTION_MAP.get(c, "") for c in chosen] and rng.random() < 0.65:
            emotion = "Anger"
        elif rng.random() < 0.25:
            emotion = rng.choice(["Anger", "Frustration", "Disappointment"])

        # Mostly 1-2 stars, small fraction of 5-star contradictions (~4%) for realism
        rating = 1 if rng.random() < 0.65 else 2
        if rng.random() < 0.04:
            rating = 5

        records.append({
            "review_id": f"SYN-{idx:04d}",
            "review_text": text,
            "rating": rating,
            "review_date": _random_date(rng, start_date, end_date),
            "sentiment_label": "Negative",
            "emotion_label": emotion,
            "issue_labels": ";".join(chosen),
            "source_type": "synthetic",
        })
        idx += 1

    # 2. Positive reviews
    pos_modifiers = [
        "", " Truly appreciate the reliability.", " Works great for daily use.",
        " Highly recommended.", " Best banking experience so far.", " Very responsive.",
        " No issues encountered.", " Keep up the good work.",
    ]
    for i in range(n_positive):
        base_text, emotion, rating = POSITIVE_TEMPLATES[i % len(POSITIVE_TEMPLATES)]
        for _attempt in range(25):
            mod1 = rng.choice(pos_modifiers)
            mod2 = rng.choice(["", " Fast and secure.", " Happy customer.", " Smooth performance."])
            text = f"{base_text}{mod1}{mod2}".strip()
            text = " ".join(text.split())
            if text not in seen_texts:
                seen_texts.add(text)
                break
        if rng.random() < 0.03:
            rating = 1  # occasional contradiction
        records.append({
            "review_id": f"SYN-{idx:04d}",
            "review_text": text,
            "rating": rating,
            "review_date": _random_date(rng, start_date, end_date),
            "sentiment_label": "Positive",
            "emotion_label": emotion,
            "issue_labels": "None",
            "source_type": "synthetic",
        })
        idx += 1

    # 3. Neutral reviews
    neu_modifiers = [
        "", " Nothing extraordinary.", " Acceptable overall.", " Does the job.",
        " Average experience.", " Room for minor improvements.", " Standard service.",
    ]
    for i in range(n_neutral):
        base_text, emotion, rating = NEUTRAL_TEMPLATES[i % len(NEUTRAL_TEMPLATES)]
        for _attempt in range(25):
            mod = rng.choice(neu_modifiers)
            mod2 = rng.choice(["", " Works as expected.", " Standard functionality.", " Fairly routine."])
            text = f"{base_text}{mod}{mod2}".strip()
            text = " ".join(text.split())
            if text not in seen_texts:
                seen_texts.add(text)
                break
        records.append({
            "review_id": f"SYN-{idx:04d}",
            "review_text": text,
            "rating": rating,
            "review_date": _random_date(rng, start_date, end_date),
            "sentiment_label": "Neutral",
            "emotion_label": emotion,
            "issue_labels": "None",
            "source_type": "synthetic",
        })
        idx += 1

    # 4. Mixed reviews (positive aspect + negative banking issue)
    for i in range(n_mixed):
        issue = issue_cycle[i % len(issue_cycle)]
        # Sometimes 2 issues
        chosen = [issue]
        if rng.random() < 0.25:
            other = rng.choice([c for c in BANKING_ISSUE_CATEGORIES if c != issue])
            chosen.append(other)

        for _attempt in range(25):
            pos_part = rng.choice(MIXED_POSITIVES)
            conn = rng.choice(MIXED_CONNECTORS)
            neg_parts = [rng.choice(ISSUE_PHRASES[c]) for c in chosen]
            neg_str = " and ".join(neg_parts)
            tail = rng.choice(["", " Needs improvement.", " Hope they fix this soon.", " Mixed feelings overall."])
            text = f"{pos_part}{conn}{neg_str}.{tail}".strip()
            text = " ".join(text.split())
            if text not in seen_texts:
                seen_texts.add(text)
                break

        rating = rng.choice([3, 4])
        emotion = rng.choice(["Disappointment", "Frustration"])
        records.append({
            "review_id": f"SYN-{idx:04d}",
            "review_text": text,
            "rating": rating,
            "review_date": _random_date(rng, start_date, end_date),
            "sentiment_label": "Mixed",
            "emotion_label": emotion,
            "issue_labels": ";".join(chosen),
            "source_type": "synthetic",
        })
        idx += 1

    # 5. Short banking reviews (1-5 words) across sentiments for short-text calibration
    short_examples = [
        # Positive short reviews
        ("Good", "Positive", "Satisfaction", 5, "None"),
        ("Good app", "Positive", "Satisfaction", 5, "None"),
        ("Very good", "Positive", "Happiness", 5, "None"),
        ("Very good app", "Positive", "Happiness", 5, "None"),
        ("Good banking service", "Positive", "Satisfaction", 5, "None"),
        ("Excellent", "Positive", "Happiness", 5, "None"),
        ("Excellent app", "Positive", "Happiness", 5, "None"),
        ("Excellent service", "Positive", "Happiness", 5, "None"),
        ("Great banking app", "Positive", "Happiness", 5, "None"),
        ("Superb service", "Positive", "Happiness", 5, "None"),
        ("Not bad", "Positive", "Satisfaction", 4, "None"),
        ("Not bad at all", "Positive", "Satisfaction", 4, "None"),
        ("Not bad overall", "Positive", "Satisfaction", 4, "None"),
        ("Smooth and fast", "Positive", "Happiness", 5, "None"),
        ("Helpful staff", "Positive", "Satisfaction", 5, "None"),
        ("Works well", "Positive", "Satisfaction", 4, "None"),
        # Negative short reviews
        ("Bad", "Negative", "Anger", 1, "Other Banking Issues"),
        ("Bad app", "Negative", "Frustration", 1, "Mobile Banking"),
        ("Very bad", "Negative", "Anger", 1, "Other Banking Issues"),
        ("Worst", "Negative", "Anger", 1, "Other Banking Issues"),
        ("Worst app", "Negative", "Anger", 1, "Mobile Banking"),
        ("Worst banking service", "Negative", "Anger", 1, "Customer Support"),
        ("Not good", "Negative", "Disappointment", 2, "Other Banking Issues"),
        ("Not good at all", "Negative", "Disappointment", 1, "Other Banking Issues"),
        ("Not good experience", "Negative", "Disappointment", 2, "Other Banking Issues"),
        ("Poor service", "Negative", "Disappointment", 1, "Customer Support"),
        ("Terrible app", "Negative", "Anger", 1, "Mobile Banking"),
        ("App keeps crashing", "Negative", "Frustration", 1, "Mobile Banking"),
        # Neutral short reviews
        ("Okay", "Neutral", "Satisfaction", 3, "None"),
        ("Average", "Neutral", "Satisfaction", 3, "None"),
        ("Average app", "Neutral", "Satisfaction", 3, "None"),
        ("Standard service", "Neutral", "Satisfaction", 3, "None"),
        ("It works", "Neutral", "Satisfaction", 3, "None"),
        ("Basic features only", "Neutral", "Satisfaction", 3, "None"),
        # Mixed short reviews
        ("Good but slow", "Mixed", "Disappointment", 3, "Mobile Banking"),
        ("Nice app, poor support", "Mixed", "Frustration", 3, "Mobile Banking;Customer Support"),
        ("Fast UPI, high charges", "Mixed", "Disappointment", 3, "UPI Payments;Hidden Charges"),
    ]
    for s_text, s_sent, s_emo, s_rat, s_iss in short_examples:
        if s_text not in seen_texts:
            seen_texts.add(s_text)
            records.append({
                "review_id": f"SYN-{idx:04d}",
                "review_text": s_text,
                "rating": s_rat,
                "review_date": _random_date(rng, start_date, end_date),
                "sentiment_label": s_sent,
                "emotion_label": s_emo,
                "issue_labels": s_iss,
                "source_type": "synthetic",
            })
            idx += 1

    df = pd.DataFrame(records).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def generate_sample_dataset(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Create a curated 120-review sample dataset for UI demo and anomaly/contradiction testing."""
    rng = random.Random(seed + 100)
    base_df = generate_synthetic_dataset(n_total=200, seed=seed + 999)
    sample_rows = base_df.head(95).copy()

    # Inject explicit contradiction & anomaly test cases
    special_cases: List[Dict] = [
        # 5-star negative contradictions
        {
            "review_text": "Money deducted twice and refund still pending for 12 days.",
            "rating": 5,
            "review_date": "2026-11-10",
            "sentiment_label": "Negative",
            "emotion_label": "Frustration",
            "issue_labels": "Duplicate Transactions;Refund Delays",
        },
        {
            "review_text": "Terrible experience. My UPI transaction failed and customer support did not respond.",
            "rating": 5,
            "review_date": "2026-11-11",
            "sentiment_label": "Negative",
            "emotion_label": "Anger",
            "issue_labels": "UPI Payments;Failed Transactions;Customer Support",
        },
        {
            "review_text": "ATM did not dispense cash but debited my account. Worst service ever.",
            "rating": 5,
            "review_date": "2026-11-12",
            "sentiment_label": "Negative",
            "emotion_label": "Anger",
            "issue_labels": "ATM Withdrawals;Failed Transactions",
        },
        # 1-star positive contradictions
        {
            "review_text": "Everything was perfect. Very helpful staff and smooth mobile banking app.",
            "rating": 1,
            "review_date": "2026-11-13",
            "sentiment_label": "Positive",
            "emotion_label": "Happiness",
            "issue_labels": "None",
        },
        {
            "review_text": "Excellent banking application. Very easy to use and instant UPI transfers.",
            "rating": 1,
            "review_date": "2026-11-14",
            "sentiment_label": "Positive",
            "emotion_label": "Happiness",
            "issue_labels": "None",
        },
        # Mixed reviews
        {
            "review_text": "Good banking app, but customer support is terrible and never replies.",
            "rating": 4,
            "review_date": "2026-11-15",
            "sentiment_label": "Mixed",
            "emotion_label": "Frustration",
            "issue_labels": "Mobile Banking;Customer Support",
        },
        {
            "review_text": "Internet banking is clean and fast, however hidden charges were deducted unfairly.",
            "rating": 4,
            "review_date": "2026-11-16",
            "sentiment_label": "Mixed",
            "emotion_label": "Disappointment",
            "issue_labels": "Internet Banking;Hidden Charges",
        },
        # Exact duplicates
        {
            "review_text": "Very bad banking app. Refund not received.",
            "rating": 1,
            "review_date": "2026-11-18",
            "sentiment_label": "Negative",
            "emotion_label": "Anger",
            "issue_labels": "Mobile Banking;Refund Delays",
        },
        {
            "review_text": "Very bad banking app. Refund not received.",
            "rating": 1,
            "review_date": "2026-11-18",
            "sentiment_label": "Negative",
            "emotion_label": "Anger",
            "issue_labels": "Mobile Banking;Refund Delays",
        },
        {
            "review_text": "Very bad banking app. Refund not received.",
            "rating": 1,
            "review_date": "2026-11-18",
            "sentiment_label": "Negative",
            "emotion_label": "Anger",
            "issue_labels": "Mobile Banking;Refund Delays",
        },
        # Near-duplicates
        {
            "review_text": "Terrible banking app. Still waiting for my refund.",
            "rating": 1,
            "review_date": "2026-11-18",
            "sentiment_label": "Negative",
            "emotion_label": "Frustration",
            "issue_labels": "Mobile Banking;Refund Delays",
        },
        {
            "review_text": "Terrible banking app. Still waiting for my refund to arrive.",
            "rating": 1,
            "review_date": "2026-11-18",
            "sentiment_label": "Negative",
            "emotion_label": "Frustration",
            "issue_labels": "Mobile Banking;Refund Delays",
        },
    ]

    # Add a small burst on 2026-11-18 (total ~18 reviews on that single date)
    burst_issues = [
        ("UPI payment failed and money was deducted without refund.", "UPI Payments;Failed Transactions;Refund Delays", 1),
        ("UPI payment failed today and amount got debited.", "UPI Payments;Failed Transactions", 1),
        ("Failed UPI transfer and support is unreachable.", "UPI Payments;Failed Transactions;Customer Support", 1),
        ("Mobile banking app crashes during UPI payment.", "Mobile Banking;UPI Payments", 2),
        ("Account access locked after failed UPI attempt.", "Account Access;UPI Payments", 1),
        ("KYC verification failed and mobile app froze.", "KYC Verification;Mobile Banking", 2),
        ("Credit card bill payment failed and charged late fee.", "Credit Cards;Failed Transactions", 1),
        ("Debit card blocked after ATM withdrawal failed.", "Debit Cards;ATM Withdrawals;Failed Transactions", 1),
        ("Hidden charges deducted on my savings account.", "Hidden Charges", 2),
        ("Loan processing delayed and customer care hung up.", "Loan Processing;Customer Support", 1),
        ("Internet banking portal is down again today.", "Internet Banking", 2),
        ("Duplicate debit occurred on my debit card.", "Duplicate Transactions;Debit Cards", 1),
        ("Refund delays are getting worse every week.", "Refund Delays", 1),
    ]
    for txt, iss, rat in burst_issues:
        special_cases.append({
            "review_text": txt,
            "rating": rat,
            "review_date": "2026-11-18",
            "sentiment_label": "Negative",
            "emotion_label": "Frustration",
            "issue_labels": iss,
        })

    special_df = pd.DataFrame(special_cases)
    special_df["source_type"] = "sample_synthetic"
    sample_rows["source_type"] = "sample_synthetic"

    combined = pd.concat([sample_rows, special_df], ignore_index=True)
    combined["review_id"] = [f"SMP-{i + 1:04d}" for i in range(len(combined))]
    cols = [
        "review_id", "review_text", "rating", "review_date",
        "sentiment_label", "emotion_label", "issue_labels", "source_type",
    ]
    return combined[cols]


def main() -> None:
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    syn_df = generate_synthetic_dataset(n_total=1500, seed=RANDOM_SEED)
    syn_path = DATASETS_DIR / "synthetic_reviews.csv"
    syn_df.to_csv(syn_path, index=False, encoding="utf-8")

    smp_df = generate_sample_dataset(seed=RANDOM_SEED)
    smp_path = DATASETS_DIR / "sample_reviews.csv"
    smp_df.to_csv(smp_path, index=False, encoding="utf-8")

    print(f"Generated {len(syn_df)} synthetic reviews -> {syn_path}")
    print(f"Generated {len(smp_df)} sample reviews -> {smp_path}")
    print("Sentiment distribution (synthetic):")
    print(syn_df["sentiment_label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
