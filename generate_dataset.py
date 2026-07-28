import os
import random
import pandas as pd

random.seed(42)


os.makedirs("data", exist_ok=True)



categories = {
    "Billing": [
        "I was charged twice for my subscription.",
        "Refund has not been processed.",
        "Payment failed but money was deducted.",
        "Need invoice for last payment.",
        "Unable to update payment method.",
        "Subscription renewal failed.",
        "Incorrect billing amount.",
        "Please cancel my subscription.",
        "Credit card charged unexpectedly.",
        "Refund taking too long.",
        "Need GST invoice.",
        "Billing address needs update.",
        "Duplicate payment detected.",
        "Need payment receipt.",
        "Transaction failed after payment."
    ],

    "Technical": [
        "Unable to login to my account.",
        "Forgot my password.",
        "Website is not loading.",
        "Application crashes after login.",
        "Dashboard is blank.",
        "Internal server error occurred.",
        "Unable to upload files.",
        "OTP not received.",
        "API is returning an error.",
        "Email verification failed.",
        "Password reset link expired.",
        "Account has been locked.",
        "Network connection issue.",
        "Page not found.",
        "Mobile app keeps crashing."
    ],

    "HR": [
        "Need leave approval.",
        "Salary has not been credited.",
        "Need experience certificate.",
        "Need payslip.",
        "Attendance is incorrect.",
        "Update bank account details.",
        "Need joining letter.",
        "Need relieving letter.",
        "Insurance enrollment issue.",
        "Leave balance enquiry.",
        "Request work from home.",
        "Holiday calendar required.",
        "Employee ID not working.",
        "Update personal details.",
        "Need promotion letter."
    ],

    "General": [
        "What are your office timings?",
        "Where is your office located?",
        "Need company information.",
        "How can I contact support?",
        "Need pricing details.",
        "Do you offer a free trial?",
        "How to create an account?",
        "Need product documentation.",
        "Where can I download the software?",
        "Do you have a mobile app?",
        "Need customer support number.",
        "Tell me about your services.",
        "Need tutorial videos.",
        "Business hours enquiry.",
        "How can I become a partner?"
    ]
}

subjects = [
    "Urgent",
    "Support Required",
    "Need Help",
    "Issue",
    "Complaint",
    "Request",
    "Important",
    "Payment Issue",
    "Login Problem",
    "Account Query"
]

greetings = [
    "Hi Team,",
    "Hello Support,",
    "Dear Team,",
    "Good Morning,",
    "Hi,",
    "Hello,"
]

closings = [
    "Please resolve this as soon as possible.",
    "Looking forward to your response.",
    "Kindly assist.",
    "Thank you.",
    "Waiting for your reply.",
    "Please help me.",
    "Thanks in advance."
]

names = [
    "John",
    "David",
    "Alice",
    "Sophia",
    "Michael",
    "Emma",
    "Daniel",
    "Olivia",
    "James",
    "William"
]


def generate_email(issue):

    greeting = random.choice(greetings)

    closing = random.choice(closings)

    name = random.choice(names)

    body = f"""{greeting}

My name is {name}.

{issue}

This issue is affecting my work.

{closing}

Regards,
{name}
"""

    return body



rows = []

samples_per_category = 500

for category, issues in categories.items():

    for _ in range(samples_per_category):

        subject = random.choice(subjects)

        issue = random.choice(issues)

        email = generate_email(issue)

        rows.append({
            "Subject": subject,
            "Email": email,
            "Category": category
        })



df = pd.DataFrame(rows)



df = df.sample(frac=1, random_state=42).reset_index(drop=True)



df.to_csv("data/tickets.csv", index=False)

print("=" * 60)
print("Dataset Generated Successfully!")
print("=" * 60)

print("\nDataset Shape:", df.shape)

print("\nCategory Distribution\n")

print(df["Category"].value_counts())

print("\nSample Records\n")

print(df.head())