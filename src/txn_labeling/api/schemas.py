"""Request / response contracts of the prediction API."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TransactionIn(BaseModel):
    """One transaction, as available at transaction time.

    Only the fields below are used. Any other field (e.g. a full row of the dataset, including member_id or
    member_name) is accepted but ignored, and never logged.
    """

    model_config = ConfigDict(
        extra="ignore",
        json_schema_extra={
            "example": {
                "transaction_id": "tx-123",
                "title": "CARREFOUR CITY",
                "amount_value": -23.5,
                "amount_currency": "EUR",
                "created_at": "2026-06-01T12:30:00Z",
                "merchant_pan_entry_method": "CHIP_CONTACTLESS",
                "digitalization_type": "apple_pay",
                "pfm_recurring_frequency": None,
            }
        },
    )

    transaction_id: str | None = Field(None, description="Echoed back in the response")
    title: str | None = Field(None, description="Label shown to the customer (falls back to merchant_name)")
    merchant_name: str | None = Field(None, description="Merchant name, used if title is missing")
    amount_value: float = Field(..., description="Signed amount: negative = spending, positive = refund")
    amount_currency: str = Field("EUR", description="Only EUR is supported (the training data is EUR only)")
    created_at: datetime = Field(..., description="ISO 8601 timestamp")
    merchant_pan_entry_method: str = Field("none", description="e.g. CHIP_CONTACTLESS, CHIP, CARD_ON_FILE, MANUAL")
    digitalization_type: str = Field("none", description="e.g. apple_pay, google_pay, none")
    pfm_recurring_frequency: str | None = Field(None, description="'monthly' or empty")

    @model_validator(mode="after")
    def _check(self) -> TransactionIn:
        if not (self.title or self.merchant_name):
            raise ValueError("title or merchant_name is required")
        if self.amount_currency.upper() != "EUR":
            raise ValueError("only EUR transactions are supported")
        return self

    def to_row(self) -> dict:
        return {
            "title": self.title or self.merchant_name or "",
            "amount_value": self.amount_value,
            "created_at": self.created_at.isoformat(),
            "merchant_pan_entry_method": self.merchant_pan_entry_method,
            "digitalization_type": self.digitalization_type,
            "pfm_recurring_frequency": self.pfm_recurring_frequency or "",
        }


class Factor(BaseModel):
    factor: str
    contribution: float = Field(..., description="Logit points towards the prediction (negative: towards runner-up)")


class Explanation(BaseModel):
    runner_up: str
    top_factors: list[Factor]


class PredictionOut(BaseModel):
    transaction_id: str | None
    minor_category: str
    major_category: str | None = Field(..., description="null for refunds")
    confidence: float
    decided_by: str = Field(..., description="refund rule, merchant name, or merchant name + context")
    needs_review: bool = Field(..., description="True: send to human review (low confidence or unknown merchant)")
    review_reasons: list[str]
    model_version: str
    explanation: Explanation | None = None


class Health(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None
