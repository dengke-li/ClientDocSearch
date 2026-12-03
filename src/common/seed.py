"""Demo data, loaded on startup when `CLIENT_DOC_SEARCH_SEED_DATA=true`."""

import logging

from src.services.clients.service import ClientService
from src.services.documents.service import DocumentService
from src.services.storage.service import StorageService

logger = logging.getLogger(__name__)

CLIENTS = [
    {
        "first_name": "John",
        "last_name": "Doe",
        "email": "john.doe@neviswealth.com",
        "description": "Entrepreneur relocating to Geneva; long-term growth portfolio.",
        "social_links": ["https://www.linkedin.com/in/johndoe"],
        "documents": [
            {
                "title": "Utility bill - March 2024",
                "content": "Electricity bill issued by SIG for 12 Rue du Lac, "
                "1207 Geneva. Billing period 1-31 March 2024. Amount due: CHF "
                "84.20. Account holder: John Doe.",
            },
            {
                "title": "Passport scan",
                "content": "Swiss passport of John Doe, issued 2019, valid "
                "until 2029. Document number X1234567.",
            },
        ],
    },
    {
        "first_name": "Maria",
        "last_name": "Garcia",
        "email": "maria.garcia@alpinecapital.ch",
        "description": "Retired surgeon. Conservative risk profile, income focused.",
        "social_links": [],
        "documents": [
            {
                "title": "Bank statement Q1",
                "content": "Quarterly bank statement for account CH93 0076 2011 "
                "6238 5295 7. Registered address: 4 Bahnhofstrasse, Zurich. "
                "Closing balance CHF 1,204,330.",
            },
            {
                "title": "Risk questionnaire",
                "content": "Client completed the suitability assessment. "
                "Investment horizon 5 years. Low tolerance for drawdowns. "
                "Preference for bonds and dividend equities.",
            },
        ],
    },
]


def seed(storage: StorageService, documents: DocumentService) -> None:
    """Adds the demo clients that don't exist yet. Safe to run on every start."""
    clients = ClientService(storage)
    for data in CLIENTS:
        data = dict(data)
        docs = data.pop("documents")
        if storage.get_client_by_email(data["email"]):
            continue
        client = clients.create(**data)
        for doc in docs:
            documents.create(client_id=client.id, **doc)
    logger.info(f"Seeded {len(CLIENTS)} demo clients.")
