"""
지금 바로 LSTM 재학습(또는 최초학습)을 1회 수동 실행하는 스크립트.

main_loop.py는 RETRAIN_TIMES_LOCAL에 따라 하루 10회(약 2시간24분 간격)
자동으로 재학습하는데, 그 전에 "학습이 실제로 잘 되는지", "학습기록이
대시보드에 잘 쌓이는지"를 바로 확인하고 싶을 때 이걸 실행하면 된다.

main_loop.py가 이미 돌고 있어도 상관없이 따로 실행 가능 (같은 trading.db를
공유, 서로 충돌 없음 — retrain_lstm()이 내부에서 단계별로 짧게 connect하기
때문에 수분짜리 데이터수집/학습 동안 DB를 계속 잡고 있지 않음).

주의: 위 "충돌 없음"은 trading.db 접근 패턴에만 해당한다. data_fetcher.py의
분봉 캐시 CSV 쓰기와 last_full_refresh.json 쓰기는 프로세스 간 잠금이 없으므로,
main_loop.py의 자동 재학습(하루 10회 슬롯 중 하나)과 정확히 겹치는 시점에
이 스크립트를 실행하면 두 프로세스가 같은 코인의 캐시 파일을 거의 동시에
읽고/쓰면서 한쪽 결과가 다른 쪽에 덮어써질 수 있다(치명적 데이터 파손은
아니고, 다음 슬롯에 불필요한 재수집이 한 번 더 도는 정도). 대시보드의
"진행 상태"가 collecting/training이면 그 사이클이 끝날 때까지 기다렸다가
실행하는 것을 권장한다.

실행:
    python3 retrain_now.py
"""

from __future__ import annotations

from main_loop import retrain_lstm

if __name__ == "__main__":
    retrain_lstm()
    print("재학습 완료. 대시보드를 새로고침해서 '학습 기록' 표를 확인하세요.")
