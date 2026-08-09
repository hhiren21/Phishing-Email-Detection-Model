"""
dataset.py
----------
Provides a sample labeled dataset of phishing / legitimate emails.

If you have your own dataset, skip this module and load a CSV instead.
Expected CSV format: two columns -> "text" (email subject+body) and
"label" (1 = phishing, 0 = safe/legitimate).

Public datasets you could swap in:
  - Kaggle: "Phishing Email Detection" (various authors)
  - Kaggle: "Spam/Phishing Email Dataset" (CEAS, Nazario, Enron-based)
Just make sure the loaded DataFrame has "text" and "label" columns.
"""

import pandas as pd

PHISHING_EMAILS = [
    "Dear customer, your account has been suspended. Click here to verify your identity immediately: http://secure-login-update.com/verify",
    "URGENT: Your PayPal account will be locked in 24 hours. Confirm your password now at http://paypa1-security.net/confirm",
    "Congratulations! You have won a $1000 Amazon gift card. Claim your prize now: http://amaz0n-rewards.biz/claim",
    "Your bank account has unusual activity. Verify your identity to avoid suspension: http://bank-secure-verify.com/login",
    "Action required: Update your payment information to avoid service interruption. http://billing-update-now.com",
    "We detected a login from a new device. If this wasn't you, click here to secure your account: http://account-alert-secure.net",
    "Your Apple ID has been locked for security reasons. Verify now to restore access: http://appleid-verify-support.com",
    "Final notice: Your invoice #33921 is overdue. Pay immediately to avoid legal action: http://invoice-payment-portal.net",
    "IRS Notice: You are eligible for a tax refund of $843.00. Submit your details here: http://irs-refund-claim.com/form",
    "Your Netflix subscription payment failed. Update your billing details within 24 hours: http://netflix-billing-update.com",
    "Security Alert: Someone tried to access your Microsoft account. Verify your identity immediately: http://microsoft-secure-verify.org",
    "Your package could not be delivered. Confirm your address and pay a small redelivery fee: http://delivery-confirm-fee.com",
    "Dear user, click below to reset your password before your account is permanently deleted: http://reset-password-now.info",
    "You have a pending secure message from your bank. Login here to view: http://mybank-secure-inbox.com",
    "Verify your email account now or it will be deactivated within 48 hours: http://webmail-verify-account.com",
    "Your Facebook account has been reported for violating community standards. Appeal now: http://facebook-appeal-center.net",
    "Attention: unusual sign-in activity detected on your Google account. Confirm it was you: http://google-account-alert.info",
    "Your credit card statement is ready. Click to view and avoid a late fee: http://creditcard-statement-view.com",
    "Limited time offer! Claim your free iPhone 15 now, only 2 left: http://free-iphone-claim.biz",
    "Your domain registration is expiring today. Renew now to avoid losing your website: http://domain-renewal-urgent.com",
    "We could not process your recent payment. Update your card details immediately to avoid suspension: http://payment-update-secure.net",
    "Your voicemail box is full. Click to listen to your messages now: http://voicemail-access-portal.com",
    "Congratulations, you've been selected for a special cashback reward. Verify your bank details: http://cashback-reward-verify.com",
    "This is your final warning. Your email storage is full and account will be closed. Upgrade now: http://storage-upgrade-alert.com",
    "Your LinkedIn account was accessed from an unrecognized location. Secure your account: http://linkedin-secure-check.net",
]

LEGITIMATE_EMAILS = [
    "Hi team, just a reminder that the sprint planning meeting is scheduled for 10am tomorrow in the main conference room.",
    "Hey, thanks for sending over the report. I reviewed it and left a few comments in the shared doc. Let me know your thoughts.",
    "Hello, your order #48213 has shipped and is expected to arrive on Thursday. You can track it from your account dashboard.",
    "Hi Sarah, attaching the notes from today's standup. Let me know if I missed anything important.",
    "Reminder: your dentist appointment is confirmed for next Tuesday at 3:30pm. Please call if you need to reschedule.",
    "Good morning, the quarterly numbers look strong this month. I'll walk through the details in tomorrow's meeting.",
    "Hi, I wanted to follow up on our conversation last week about the project timeline. Are you free to chat this Friday?",
    "Thanks for your purchase! Your receipt is attached for your records. Please reach out if you have any questions.",
    "Hey, happy birthday! Hope you have a great day, let's catch up for coffee sometime this week.",
    "Hi all, the office will be closed on Monday for the public holiday. Normal hours resume Tuesday.",
    "Please find attached the meeting minutes from yesterday's project review session.",
    "Hi, I've updated the shared spreadsheet with the latest budget figures. Take a look when you get a chance.",
    "Your monthly newsletter is here! Read about our latest product updates and upcoming community events.",
    "Hello, thank you for registering for the webinar. It will begin at 2pm EST on Thursday, and here's the calendar invite.",
    "Hi John, just checking in on the status of the design mockups. No rush, just want to plan the next steps.",
    "Your flight itinerary for next month has been confirmed. Departure is at 9:15am, gate details will be sent closer to the date.",
    "We appreciate your feedback on our recent survey. Your responses help us improve our services.",
    "Hi, the code review for your latest pull request is complete. A couple of minor suggestions are in the comments.",
    "Reminder: library books are due back by the end of this week. You can renew them online if needed.",
    "Hey, are we still on for lunch this Friday? Let me know what time works best for you.",
    "Hi, your subscription renewal was processed successfully. No action is needed on your part.",
    "Good afternoon, please review the attached contract draft and share any edits by end of day Friday.",
    "Hi team, the new intern starts Monday. Please make sure their workstation is set up beforehand.",
    "Your recent donation to the community fund was received, thank you for your generosity.",
    "Hi, just wanted to say the presentation yesterday went really well, great job to everyone involved.",
]


def load_dataset() -> pd.DataFrame:
    """Return a DataFrame with columns ['text', 'label'] (1=phishing, 0=safe)."""
    texts = PHISHING_EMAILS + LEGITIMATE_EMAILS
    labels = [1] * len(PHISHING_EMAILS) + [0] * len(LEGITIMATE_EMAILS)
    df = pd.DataFrame({"text": texts, "label": labels})
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


def load_dataset_from_csv(path: str, text_col: str = "text", label_col: str = "label") -> pd.DataFrame:
    """Load a real dataset from CSV. Label must be 0/1 (or 'phishing'/'legitimate')."""
    df = pd.read_csv(path)
    df = df.rename(columns={text_col: "text", label_col: "label"})
    if df["label"].dtype == object:
        df["label"] = df["label"].str.lower().map(
            {"phishing": 1, "spam": 1, "1": 1, "legitimate": 0, "safe": 0, "ham": 0, "0": 0}
        )
    return df[["text", "label"]].dropna()
