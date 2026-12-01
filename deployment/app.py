import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator
from typing import Optional, Literal
from datetime import datetime

model = joblib.load("model.pkl")

app = FastAPI(title="Portugal Real Estate Price Predictor")

# --- Fixed category lists ---
# IMPORTANT: fill these in with the ACTUAL unique values from your training data.
# Get them with: X_train_t['District'].unique().tolist(), etc.
VALID_DISTRICTS = [
    "Lisboa",
    "Porto",
    "Setúbal",
    "Braga",
    "Faro",
    "Coimbra",
    "Aveiro",
    "Leiria",
    "Santarém",
    "Castelo Branco",
    "Viana do Castelo",
    "Évora",
    "Portalegre",
    "Vila Real",
    "Guarda",
    "Beja",
    "Bragança",
    "Viseu",
    "Ilha de Santa Maria",
    "Ilha de São Miguel",
    "Ilha Terceira",
    "Ilha de Porto Santo",
    "Ilha da Madeira",
    "Ilha do Faial",
    "Ilha das Flores",
    "Ilha do Pico",
]

VALID_TYPES = [
    "Apartment",
    "House",
    "Duplex",
    "Other - Residential",
    "Studio",
    "Mansion",
    "Manor",
    "Estate",
]


class PropertyInput(BaseModel):
    District: Literal[tuple(VALID_DISTRICTS)]
    Type: Literal[tuple(VALID_TYPES)]
    EnergyCertificate: str
    Floor: Optional[str] = None
    Garage: Optional[bool] = None
    Elevator: Optional[bool] = None
    ConservationStatus: Optional[str] = None
    City: str
    Town: str

    TotalArea: Optional[float] = None
    LivingArea: Optional[float] = None
    LotSize: Optional[float] = None
    BuiltArea: Optional[float] = None
    NumberOfBedrooms: Optional[float] = None
    NumberOfBathrooms: Optional[float] = None
    ConstructionYear: Optional[float] = None
    Parking: Optional[float] = None
    PublishYear: Optional[int] = None

    @field_validator(
        "TotalArea",
        "LivingArea",
        "LotSize",
        "BuiltArea",
        "NumberOfBedrooms",
        "NumberOfBathrooms",
        "Parking",
    )
    @classmethod
    def must_be_non_negative(cls, v, info):
        if v is not None and v < 0:
            raise ValueError(f"{info.field_name} must be non-negative, got {v}")
        return v

    @field_validator("ConstructionYear")
    @classmethod
    def reasonable_construction_year(cls, v):
        current_year = datetime.now().year
        if v is not None and not (1800 <= v <= current_year):
            raise ValueError(
                f"ConstructionYear must be between 1800 and {current_year}, got {v}"
            )
        return v

    @field_validator("PublishYear")
    @classmethod
    def reasonable_publish_year(cls, v):
        current_year = datetime.now().year
        if v is not None and not (2000 <= v <= current_year):
            raise ValueError(
                f"PublishYear must be between 2000 and {current_year}, got {v}"
            )
        return v


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(property: PropertyInput):
    try:
        data = property.model_dump()

        if data["PublishYear"] is None:
            data["PublishYear"] = datetime.now().year

        df = pd.DataFrame([data])

        missing_flag_cols = [
            "LivingArea",
            "LotSize",
            "BuiltArea",
        ]
        for col in missing_flag_cols:
            df[f"{col}_missing"] = df[col].isna().astype(int)

        pred_log = model.predict(df)
        pred_euros = float(np.expm1(pred_log[0]))

        return {"predicted_price_eur": round(pred_euros, 2)}

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {str(e)}")
