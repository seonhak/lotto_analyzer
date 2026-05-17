import requests
import json

drw_no = 1223

url = "https://www.dhlottery.co.kr/lt645/selectPstLt645InfoNew.do"

params = {
    "srchDir": "center",
    "srchLtEpsd": drw_no
}

headers = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/136.0 Safari/537.36"
    ),
    "Referer": "https://www.dhlottery.co.kr/lt645/result"
}

response = requests.get(
    url,
    params=params,
    headers=headers,
    timeout=10
)

print(response.status_code)
print(response.headers.get("Content-Type"))
print(response.text[:500])

