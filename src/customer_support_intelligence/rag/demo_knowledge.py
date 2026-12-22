from __future__ import annotations

from dataclasses import dataclass


DEMO_NOTICE = (
    "Fictional demo guidance only. This content is not authoritative banking "
    "policy and must not be used for a real financial decision."
)


@dataclass(frozen=True)
class DemoKnowledgeDocument:
    source_path: str
    heading: str
    text: str


DEMO_KNOWLEDGE = (
    DemoKnowledgeDocument(
        "demo/lost-or-stolen-card.md",
        "Lost or stolen card",
        f"{DEMO_NOTICE}\n\n"
        "A customer who reports a lost or stolen card should immediately freeze "
        "the card in the app if it is available. They should then request a "
        "replacement and contact the bank through a verified support channel. "
        "They should not share a PIN, passcode, or full card number in an "
        "unverified chat.",
    ),
    DemoKnowledgeDocument(
        "demo/card-not-working.md",
        "Card not working",
        f"{DEMO_NOTICE}\n\n"
        "If a card payment is declined or the card does not work, confirm that "
        "the card is active, that its expiry date and spending region are "
        "correct, and that the purchase is within the available balance and "
        "limit. The customer can try contactless and chip transactions before "
        "requesting help through a verified channel.",
    ),
    DemoKnowledgeDocument(
        "demo/pending-transfer.md",
        "Pending or missing bank transfer",
        f"{DEMO_NOTICE}\n\n"
        "For a transfer that is still pending, first check the payment status, "
        "recipient details, and the expected processing time shown in the app. "
        "A customer should not send a second payment until the first status is "
        "clear. Missing or duplicate transfers require review by support with "
        "the transaction reference.",
    ),
    DemoKnowledgeDocument(
        "demo/transfer-fee.md",
        "Transfer and exchange fees",
        f"{DEMO_NOTICE}\n\n"
        "Transfer, currency conversion, and exchange fees should be shown before "
        "the customer confirms a supported transaction. If the displayed fee "
        "was unexpected, keep the transaction reference and ask support to "
        "review the applicable quote or fee disclosure without promising a "
        "refund.",
    ),
    DemoKnowledgeDocument(
        "demo/card-charge-dispute.md",
        "Unrecognised or duplicate card charge",
        f"{DEMO_NOTICE}\n\n"
        "If a customer sees a duplicate or unrecognised card charge, ask them "
        "to secure the card and review the merchant, amount, date, and pending "
        "status. Pending duplicate authorizations can differ from settled "
        "charges. Use the app dispute process or a verified support channel for "
        "further review.",
    ),
    DemoKnowledgeDocument(
        "demo/identity-verification.md",
        "Identity verification",
        f"{DEMO_NOTICE}\n\n"
        "Identity checks may require a valid document and information that "
        "matches the account profile. Ask the customer to retry only through "
        "the official app, use adequate lighting, and remove image obstructions. "
        "Sensitive identity documents must not be collected in this chat.",
    ),
    DemoKnowledgeDocument(
        "demo/virtual-card.md",
        "Virtual card and digital wallet",
        f"{DEMO_NOTICE}\n\n"
        "A virtual card can be used where the bank and merchant support its "
        "card network. If a digital wallet declines the card, verify that the "
        "card is active, the wallet is updated, the device is supported, and "
        "the payment needs no additional in-app authentication.",
    ),
    DemoKnowledgeDocument(
        "demo/card-arrival.md",
        "Physical card delivery",
        f"{DEMO_NOTICE}\n\n"
        "For an expected physical card, check the app's delivery estimate and "
        "delivery status before reporting it missing. If the estimate has "
        "passed, verify the delivery address through a secure account flow and "
        "ask support to review replacement options.",
    ),
)
