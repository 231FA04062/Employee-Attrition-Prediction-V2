
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
import joblib
import pandas as pd
from pathlib import Path

app = FastAPI(
    title="Employee Attrition Prediction API",
    version="1.0.0"
)

BASE_DIR = Path(__file__).resolve().parent

# Load trained machine learning model
model = joblib.load(BASE_DIR / "employee_attrition_model.pkl")


# Employee input fields
class EmployeeData(BaseModel):
    Age: int
    BusinessTravel: str
    DailyRate: int
    Department: str
    DistanceFromHome: int
    Education: int
    EducationField: str
    EnvironmentSatisfaction: int
    Gender: str
    HourlyRate: int
    JobInvolvement: int
    JobLevel: int
    JobRole: str
    JobSatisfaction: int
    MaritalStatus: str
    MonthlyIncome: int
    MonthlyRate: int
    NumCompaniesWorked: int
    OverTime: str
    PercentSalaryHike: int
    PerformanceRating: int
    RelationshipSatisfaction: int
    StockOptionLevel: int
    TotalWorkingYears: int
    TrainingTimesLastYear: int
    WorkLifeBalance: int
    YearsAtCompany: int
    YearsInCurrentRole: int
    YearsSinceLastPromotion: int
    YearsWithCurrManager: int


# Homepage
@app.get("/")
def home():
    return FileResponse(BASE_DIR / "index.html")


# API health check
@app.get("/health")
def health():
    return {
        "status": "running",
        "model": "Employee Attrition Prediction"
    }


# Employee attrition prediction
@app.post("/predict")
def predict(data: EmployeeData):

    input_data = pd.DataFrame([data.model_dump()])

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1]

    return {
        "attrition_prediction": "Yes" if prediction == 1 else "No",
        "attrition_probability": round(float(probability), 4),
        "employee_status": (
            "Employee May Leave"
            if prediction == 1
            else "Employee Likely to Stay"
        )
    }
