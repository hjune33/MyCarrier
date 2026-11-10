from secret import SERVICE_KEY   
from fastapi import FastAPI
import requests

app = FastAPI()
BASE = "http://apis.data.go.kr/B551177/statusOfBaggageClaimDesk/getFltArrivalsBaggageClaimDesk"

def fmt_time(t):   # "202611100032" → "00:32"
    return f"{t[8:10]}:{t[10:12]}" if t and len(t) >= 12 else None

@app.get("/flight")
def get_flight(flight_no: str):
    params = {"serviceKey": SERVICE_KEY, "flightId": flight_no.upper(),
              "type": "json", "numOfRows": 10, "pageNo": 1}
    res = requests.get(BASE, params=params, timeout=5)
    items = res.json()["response"]["body"]["items"]   # ← 바로 리스트

    if not items:
        return {"success": False, "message": "항공편 정보 없음"}

    item = items[0]
    return {
        "success": True,
        "flight_no": item.get("flightId"),
        "belt_no": item.get("bagCarouselId"),        # 수취대 번호
        "bag_first_time": fmt_time(item.get("bagFirstTime")),  # 00:32 형태
        "terminal": item.get("terminalId"),          # P01/P02/P03
        "arrival_gate": item.get("gateNo"),
        "origin": item.get("airport"),               # 출발지
    }