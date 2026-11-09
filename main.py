from fastapi import FastAPI

app = FastAPI()

FAKE_FLIGHTS = {
    "KE123": {"belt_no": 5, "arrival_time": "14:30"},
    "OZ456": {"belt_no": 3, "arrival_time": "15:10"},
}

@app.get("/flight")
def get_flight(flight_no: str):
    info = FAKE_FLIGHTS.get(flight_no)
    if info is None:
        return {"success": False, "message": "항공편 정보 없음"}
    return {"success": True, "flight_no": flight_no, **info}