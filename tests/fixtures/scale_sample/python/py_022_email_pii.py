"""Support notification helper."""
import smtplib
from email.message import EmailMessage

OPS_CONTACT = "j.rivera@acme-corp.io"
SMTP_HOST = "localhost"


def notify(subject: str, body: str) -> None:
    """Send one plain text notification to the operations mailbox."""
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = "noreply@acme-corp.io"
    message["To"] = OPS_CONTACT
    message.set_content(body)
    with smtplib.SMTP(SMTP_HOST, 25) as smtp:
        smtp.send_message(message)
