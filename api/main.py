from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

from src.transaction_validator import (
    validate_transaction,
    TransactionValidationError
)

from src.predict import get_predictor

from src.risk_engine import assess_transaction

from src.explanation_formatter import (
    format_transaction_explanation
)

from database.db import (
    initialize_database,
    save_transaction,
    get_transaction,
    get_recent_transactions,
    get_dashboard_statistics
)


@asynccontextmanager
async def lifespan(app: FastAPI):

    initialize_database()
    get_predictor()

    yield


app = FastAPI(
    title="FraudShield AI 2.0",
    description=(
        "Real-Time Payment Fraud Detection and Risk Engine "
        "with Machine Learning and Explainable AI. "
        "Educational prototype using synthetic transactions."
    ),
    version="2.0.0",
    lifespan=lifespan
)


class TransactionRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False
    )

    transaction_id: str = Field(
        min_length=1,
        max_length=100
    )

    step: int = Field(
        ge=1,
        le=2**63 - 1
    )

    type: str

    amount: float = Field(ge=0)

    oldbalanceOrg: float = Field(ge=0)

    oldbalanceDest: float = Field(ge=0)


@app.get("/", include_in_schema=False)
def home():

    return RedirectResponse(url="/docs")


@app.get("/health", tags=["System"])
def health_check():

    return {
        "status": "healthy",
        "application": "FraudShield AI 2.0",
        "version": "2.0.0",
        "database": "SQLite",
        "model": "XGBoost",
        "production_ready": False
    }


@app.post("/api/predict", tags=["Fraud Detection"])
def predict(request: TransactionRequest):

    try:

        transaction = validate_transaction(
            request.model_dump()
        )

        assessment = assess_transaction(transaction)

        result = assessment.to_dict()

        inserted = save_transaction(result)

        if not inserted:

            raise HTTPException(
                status_code=409,
                detail="Transaction ID already exists."
            )

        return {
            "status": "success",
            "saved_to_database": True,
            "assessment": result
        }

    except TransactionValidationError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

    except HTTPException:

        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail="Transaction assessment failed."
        ) from error


@app.post("/api/explain", tags=["Explainable AI"])
def explain(
    request: TransactionRequest,
    top_n: int = Query(default=3, ge=1, le=16)
):

    try:

        transaction = validate_transaction(
            request.model_dump()
        )

        explanation = format_transaction_explanation(
            transaction,
            top_n=top_n
        )

        return {
            "status": "success",
            "explanation": explanation
        }

    except TransactionValidationError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail="Transaction explanation failed."
        ) from error


@app.get("/api/transactions", tags=["Transaction History"])
def transaction_history(
    limit: int = Query(default=100, ge=1, le=1000)
):

    transactions = get_recent_transactions(limit)

    return {
        "status": "success",
        "count": len(transactions),
        "transactions": transactions
    }


@app.get(
    "/api/transactions/{transaction_id}",
    tags=["Transaction History"]
)
def transaction_details(transaction_id: str):

    transaction = get_transaction(transaction_id)

    if transaction is None:

        raise HTTPException(
            status_code=404,
            detail="Transaction not found."
        )

    return {
        "status": "success",
        "transaction": transaction
    }


@app.get("/api/statistics", tags=["Analytics"])
def dashboard_statistics():

    return {
        "status": "success",
        "statistics": get_dashboard_statistics()
    }


@app.get("/api/model-info", tags=["System"])
def model_information():

    predictor = get_predictor()

    return {
        "model_name": "XGBoost",
        "model_version": "1.0.0",
        "classification_threshold": float(
            predictor.threshold
        ),
        "feature_count": len(
            predictor.feature_columns
        ),
        "feature_columns": list(
            predictor.feature_columns
        ),
        "prediction_iteration_range": list(
            predictor.iteration_range
        ),
        "model_frozen": True,
        "score_calibrated": False,
        "production_ready": False
    }