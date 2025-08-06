from fastapi import FastAPI
import joblib
import uvicorn
from pydantic import BaseModel

bank_app = FastAPI()

scaler = joblib.load('scaler (2).pkl')
model = joblib.load('model (7).pkl')

class LoanSchema(BaseModel):
    no_of_dependents: int
    education: str
    self_employed: str
    income_annum: float
    loan_amount: float
    loan_term: int
    cibil_score: int
    residential_assets_value: float
    commercial_assets_value: float
    bank_asset_value: float

education_map = {'Graduate': 1, 'Not Graduate': 0}
self_employed_map = {'Yes': 1, 'No': 0}

@bank_app.post('/predict/')
async def predict(loan: LoanSchema):
    loan_dict = loan.dict()

    education = education_map.get(loan_dict.pop('education'), -1)
    self_employed = self_employed_map.get(loan_dict.pop('self_employed'), -1)

    features = list(loan_dict.values()) + [education, self_employed]

    scaled_data = scaler.transform([features])
    pred = model.predict(scaled_data)[0]

    return {"prediction": str(pred)}

if __name__ == '__main__':
    uvicorn.run(bank_app, host='127.0.0.1', port=8888)