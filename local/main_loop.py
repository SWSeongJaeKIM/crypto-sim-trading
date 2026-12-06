"""
PC에 상주시켜 계속 돌리는 메인 루프.

Claude/인터넷상의 AI를 전혀 호출하지 않는다. 이 파일 하나를
`python3 main_loop.py` 로 실행해두면(또는 OS 서비스로 등록) 다음을 반복한다:

  - 매 1분: 6코인 최신 1분봉 수집 -> 5개 전략(조건식 4 + LSTM 1)이 각자
    신호 계산 -> 모의 매수/매도 -> SQLite에 상태 저장
  - 매일 1회(기본 새벽 4시): 최근 N일 1분봉으로 LSTM 재학습

전략별로 포트폴리오를 2개씩(리셋용 + 누적용) 동시에 운영한다:
  - "<strategy>__reset"      : RESET_DAYS일마다 1000만원으로 초기화.
    "최근 N일 동안 이 전략이 잘하고 있나"를 보기 위한 단기 비교용.
    과거의 우연한 한 번의 거래가 전체 성과를 계속 왜곡하지 않도록 함.
  - "<strategy>__cumulative" : 처음 시작 이후 한 번도 리셋 안 함.
    "이 전략이 장기적으로 얼마나 벌었나"를 보기 위한 전체 기간용.
신호 계산(어떤 코인을 사고 팔지)은 두 포트폴리오가 동일하게 따르고,
각자의 가상 계좌 상태(현금/보유량)만 독립적으로 갖는다.

중지하려면 Ctrl+C. 로그는 콘솔과 local/run.log에 같이 남는다.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import os
import signal
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

import data_fetcher
import lstm_model
import storage
from portfolio import Portfolio, COINS, INITIAL_CAPITAL_KRW
from strategies import ALL_STRATEGIES, signal_overlap_stats

MIN_TRADE_FRACTION = 0.1      # 확신도가 낮을 때(0.0) 베팅 비율 — 그래도 조금은 움직임
MAX_TRADE_FRACTION = 0.9      # 확신도가 높을 때(1.0) 베팅 비율
CYCLE_INTERVAL_SEC = 60       # 매매 사이클 주기 (1분봉이므로 60초)
# 같은 (전략/모드, 코인) 조합에서 미실현 손실 중(_losing_addon_buy_counts로
# 이미 관측 중) 연속 추가매수를 몇 번까지 허용할지 상한. None(기본값)이면
# 기존과 완전히 동일하게 무제한 — 의도적 분할매수(DCA)형 전략 실험을 깨지
# 않는다. 정수를 넣으면 같은 드로다운 중 그 횟수를 넘는 BUY 신호는 이번
# 사이클만 건너뛴다(포지션 청산/손절 로직에는 영향 없음 — 손절은 위
# check_stop_loss_and_liquidation()이 신호 적용보다 먼저 독립적으로 처리).
# 몇 주치 _losing_addon_buy_counts 관측 로그를 본 뒤 필요하다고 판단되면
# 사람이 숫자를 넣어 켠다 (analysis_team risk 리포트 2026-12-03_1218
# 구체적 제안, synthesizer Top3 #2).
MAX_LOSING_ADDON_BUYS: int | None = None
RETRAIN_TIMES_LOCAL = [
    (0, 0), (2, 24), (4, 48), (7, 12), (9, 36),
    (12, 0), (14, 24), (16, 48), (19, 12), (21, 36),
]  # 매일 이 (시,분) 10번(로컬 시간, 2시간24분 간격 균등분할) LSTM 재학습 — GPU 사용으로 재학습 비용이 줄어 더 자주 돌림
HISTORY_DAYS_FOR_TRAIN = 90   # LSTM 학습에 쓸 최근 일수 — GPU 사용으로 더 많은 데이터 처리 가능해져 30일->90일로 확대
PREDICTIONS_PRUNE_KEEP_DAYS = 90  # predictions 테이블에서 확정(resolved=1)되고 이보다 오래된 행을
                                   # 하루 1회 삭제 (analysis_team 리포트 2026-11-21_2118_storage.md,
                                   # synthesizer Top3 #3) — 안 그러면 사이클마다(1분 간격) 영구
                                   # 누적되어 DB 파일 크기가 무한정 커진다.
SNAPSHOTS_PRUNE_KEEP_DAYS = 365   # snapshots 테이블도 predictions와 동일한 append-only 누적
                                   # 패턴이라 보관주기를 둔다 (analysis_team 리포트
                                   # 2026-11-21_2221_storage.md). predictions(90일)보다 길게 잡아
                                   # 장기 pnl 추이를 직접 확인할 여지를 더 남겨둔다.
MODEL_TRAININGS_PRUNE_KEEP_DAYS = 365  # model_trainings도 동일한 append-only 누적
                                   # 패턴이라 보관주기를 둔다 (analysis_team 리포트
                                   # 2026-11-22_0221_storage.md, synthesizer Top3 #1). 성공한
                                   # 학습 기록(trained=1)은 모델 성능 추이 보존을 위해 절대
                                   # 지우지 않고, 실패 기록(trained=0)만 대상으로 한다 — 자세한
                                   # 이유는 storage.prune_model_trainings() docstring 참고.
STALE_UNRESOLVED_PREDICTIONS_KEEP_DAYS = 7  # predictions 중 resolved=0(미확정) 상태로
                                   # keep_days일 넘게 남아있는 "고아" 행을 정리한다
                                   # (analysis_team 리포트 2026-11-22_1124_storage.md,
                                   # synthesizer Top3 #2). PREDICTIONS_PRUNE_KEEP_DAYS(90일,
                                   # resolved=1 대상)와는 별개 — 정상 케이스는 1사이클(1분)
                                   # 안에 확정되므로 7일이면 충분히 넉넉하다. 자세한 이유는
                                   # storage.prune_stale_unresolved_predictions() docstring 참고.
DB_BACKUP_KEEP_DAYS = 14  # trading.db 자체의 날짜별 백업(backups/trading.db.YYYY-MM-DD)을
                                   # 이 일수만큼만 보관한다 — 지금까지는 trading.db에 대한 백업
                                   # 경로가 전혀 없어 디스크 손상/실수 삭제/WAL 체크포인트 도중
                                   # 전원 차단 시 전체 비교 데이터가 복구 불가능하게 사라질 수
                                   # 있었다 (analysis_team storage 리포트 2026-12-06_0017 발견점
                                   # #1, synthesizer Top3 #3). 자세한 이유는
                                   # storage.backup_database()/storage.prune_backups() docstring 참고.
SLOT_VALUES_PRUNE_KEEP_DAYS = 90  # slot_values도 predictions/snapshots/model_trainings와
                                   # 동일한 append-only 누적 패턴인데 유일하게 보관주기가
                                   # 빠져 있었다 (analysis_team storage 리포트 2026-11-22_2018
                                   # 발견점 #1, synthesizer Top3 #2). predictions와 동일하게
                                   # 90일로 맞춘다 — 자세한 이유는
                                   # storage.prune_slot_values() docstring 참고.
STRATEGY_NAMES = list(ALL_STRATEGIES.keys()) + ["lstm_predictor"]
RESET_DAYS = 7                # "리셋" 포트폴리오를 며칠마다 1000만원으로 초기화할지
PORTFOLIO_MODES = ["reset", "cumulative"]
# 평상시(재학습이 섞이지 않은) 사이클 처리시간이 이 값(초)을 넘으면 경고 로그를
# 남긴다. 재학습 구간은 이미 610행 근처에서 소요시간을 별도로 로깅하므로 대상이
# 아니다. 이전에는 "_elapsed"(651행 근처)가 60초 주기 보정에만 쓰이고 로그로
# 남지 않아, 네트워크 지연 누적이나 전략 수 증가로 평상시 사이클이 점점 느려져
# 60초에 근접해가는 드리프트 조짐을 재학습 로그와 달리 사전에 포착할 방법이
# 없었다 (analysis_team execution 리포트 2026-11-22_0018 발견점 #2,
# synthesizer Top3 #1). 매 사이클(1분 간격) 무조건 찍으면 로그가 금방 폭주하므로
# 임계치 초과 시에만 남긴다.
CYCLE_ELAPSED_WARN_THRESHOLD_SEC = 30
# 일별 prune 블록(아래 "if last_prune_date != today_str:")은 CYCLE_ELAPSED_WARN_
# THRESHOLD_SEC 드리프트 경고에서 의도적으로 제외돼 있어(_prune_attempted_
# this_iteration 플래그), prune 자체가 평소보다 훨씬 오래 걸려도(장기 미실행 후
# 첫 정리, 디스크 I/O 저하 등) run.log에는 "삭제 건수"만 남고 "얼마나 걸렸는지"는
# 전혀 남지 않았다 — retrain_lstm()이 소요시간을 로깅하는 것과 비대칭적이었다.
# 드리프트 경고 제외 결정은 그대로 두고, prune 자체 소요시간만 별도로 보이게
# 한다 (analysis_team execution 리포트 2026-11-22_2318 발견점 #1, synthesizer
# Top3 #2).
PRUNE_ELAPSED_WARN_THRESHOLD_SEC = 30
# trades는 1차 원장이라 prune 대상이 아니라 영구 누적되고, trades_row_count()
# 값 자체는 2026-11-29_1818 회차부터 일일 prune 로그에 이미 함께 찍히고 있었다
# (아래 "trading.db 크기" 로그). 다만 그건 사람이 매번 로그를 보고 수동으로
# "이제 아카이빙할 때가 됐나"를 판단해야 하는 수준이라, PRUNE_ELAPSED_WARN_
# THRESHOLD_SEC과 같은 패턴으로 임계치 초과 시 경고 로그를 남겨 그 판단
# 시점을 사람이 놓치지 않게 한다 — 삭제/아카이빙 자체는 여전히 하지 않는
# 순수 관측 코드다. 임계값(100만 건)은 특정 운영 데이터 기반이 아니라 "이
# 정도면 한 번쯤 사람이 들여다볼 만하다"는 보수적인 자리값이며, 실제 적정
# 임계값은 운영 데이터(일일 체결 빈도)를 봐야 정할 수 있다는 리포트의 지적대로
# 추후 운영 로그를 보고 조정 가능하다 (analysis_team storage 리포트
# 2026-11-30_0020 발견점 #1, synthesizer Top3 #1).
TRADES_ROW_COUNT_WARN_THRESHOLD = 1_000_000
# 위 경고가 처음 뜨는 시점에 바로 움직일 수 있도록, 검토할 선택지를 미리
# 한 줄로 남겨둔다(코드 동작 변경 없음, 순수 운영 메모) — 아카이브 테이블로
# 분리 vs 오래된 trades를 CSV로 내보낸 뒤 삭제 vs 지금처럼 경고만 하고 유지,
# 셋 중 무엇을 택할지는 그 시점의 실제 체결 빈도/디스크 여유를 보고 사람이
# 판단한다 (analysis_team storage 리포트 2026-12-02_0021 구체적 제안,
# synthesizer Top3 #3).
# "영구 이어학습(finetune=True 기본값)" 구조에서는 전체 재학습(finetune=False)이
# 자동으로 트리거되지 않아, 연속 파인튠이 계속 누적되면 가중치가 특정 구간
# 패턴에 고착될 위험이 있다 — lstm_model.py가 이미 meta.json에
# finetune_chain_length(연속 파인튠 횟수)를 기록만 해두고 있었다(analysis_team
# lstm 리포트 2026-11-21_2118 발견점, 2026-11-22_0018 발견점 #3). 이 값이 아래
# 임계값 이상이면 retrain_lstm()이 그 코인만 finetune=False로 강제 전환해
# 처음부터 다시 학습한다(analysis_team lstm 리포트 2026-11-22_0018,
# synthesizer Top3 #2). 하루 최대 RETRAIN_TIMES_LOCAL(10)회 중 한 슬롯만큼의
# 추가 학습 비용이 코인별로 가끔 드는 것 외에는 기존 파인튠 로직을 바꾸지 않음.
FINETUNE_CHAIN_LENGTH_RESET_THRESHOLD = 30
# 클라우드 6에이전트 분석팀(analysis_team/)이 GitHub Actions 스케줄로 매시간
# 이 분(UTC)에 도는데, 이 PC 루프는 그 스케줄을 실행하지 않고 "다음 실행이
# 몇 분 남았는지"만 콘솔에 보여주기 위해 참고한다(실제 실행 주기를 바꾸고
# 싶으면 클라우드 스케줄 작업 설정에서 바꾸고 여기 숫자도 맞춰줘야 함).
CLOUD_ANALYSIS_MINUTE_UTC = 17

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        # heartbeat.txt처럼 절대경로로 고정 (analysis_team execution 리포트
        # 2026-11-16_1422 제안). 상대경로("run.log")였을 때는 watchdog.bat나
        # OS 서비스가 local/이 아닌 다른 작업 디렉토리에서 프로세스를 띄우면
        # 모듈 docstring이 말하는 "local/run.log"와 다른 위치에 로그가 생겨
        # 문제 진단 시 로그를 못 찾는 문제가 있었다.
        # 24/7 상주 루프라 회전(rotation) 없이는 run.log가 수개월~수년간
        # 끝없이 커진다 (analysis_team 리포트 2026-11-21_2221_execution.md).
        # 10MB마다 회전, 과거분 5개(최대 약 50MB)까지만 보존한다 — 기존
        # FileHandler와 같은 파일에 같은 포맷으로 계속 추가(append)되므로
        # 재시작 시 동작은 그대로이고, 다음 회전 시점부터만 분할된다.
        logging.handlers.RotatingFileHandler(
            Path(__file__).parent / "run.log", encoding="utf-8",
            maxBytes=10 * 1024 * 1024, backupCount=5,
        ),
    ],
)
log = logging.getLogger("main_loop")

_stop = False

# run_one_cycle()의 코인별 except(아래)에서 "모델 파일 없음"에 대해 최초
# 1회만 log.warning을 남기기 위한 메모리 플래그. has_any_model이 "코인 중
# 하나라도 모델이 있으면 True"라서 특정 코인만 모델이 손상/삭제돼도 최초
# 학습이 트리거되지 않던 문제(아래 missing_models 처리로 수정)와 별개로,
# 그 코인의 신호 계산은 다음 정기 재학습 슬롯(최대 2시간24분 후)까지 매
# 사이클(1분 간격) 계속 실패하므로, 그때마다 log.exception으로 전체
# 스택트레이스를 반복 적재하면 로그가 금방 폭주한다 (analysis_team
# execution 리포트 2026-11-16_1718 제안).
_warned_missing_model: set[str] = set()

# run_one_cycle()의 코인별 except(아래)에서 FileNotFoundError 외의 "반복되는"
# 예외(예: 모델 파일 손상으로 인한 RuntimeError, 특정 코인 데이터 형태 문제로
# 전략 내부에서 매 사이클 계속 터지는 예외)에 대해, 매 사이클(1분 간격)마다
# 전체 스택트레이스를 log.exception으로 반복 적재하지 않도록 한다. 키는
# (전략, 코인, 예외타입)이고 값은 마지막으로 전체 트레이스를 남긴 시각이다.
# FileNotFoundError와 달리 "조용히 끄기"가 아니라 "일정 시간마다 1회만 전체
# 트레이스, 그 사이엔 짧은 warning"으로 완화한다 — 실제로 지속되는 문제를
# 운영자가 너무 늦게 알아차리는 위험을 줄이기 위함이다 (analysis_team
# execution 리포트 2026-11-21_2320 제안).
_warned_repeated_exception: dict[tuple[str, str, str], float] = {}
_REPEATED_EXCEPTION_LOG_INTERVAL_SEC = 3600  # 1시간(60사이클)마다 전체 트레이스 1회

# retrain_lstm()의 코인별 학습 예외는 위 _warned_repeated_exception과 같은
# "일정 시간마다 1회만 전체 트레이스" 패턴이지만, 호출 주기가 사이클(1분)이
# 아니라 재학습 슬롯(하루 RETRAIN_TIMES_LOCAL회, 약 2시간24분 간격)이라 별도
# 쓰로틀 간격을 쓴다. 같은 간격(1시간)을 그대로 쓰면 슬롯 사이 간격이 이미
# 더 길어 매번 전체 트레이스가 남아 사실상 쓰로틀 효과가 없기 때문이다. 키는
# (코인, 예외타입) — 코인별 재학습은 전역 커넥션 없이 독립적으로 돌아 전략명이
# 없다 (analysis_team execution 리포트 2026-11-23_0418 발견점 #2).
_warned_retrain_exception: dict[tuple[str, str], float] = {}
_RETRAIN_EXCEPTION_LOG_INTERVAL_SEC = 24 * 3600  # 24시간(약 10슬롯)마다 전체 트레이스 1회

# run_one_cycle()에서 특정 코인만 이번 사이클 캔들 수집에 실패하면(예: Upbit
# API 일시 오류로 그 코인만 None), prices_krw/candles에서 조용히 빠지고
# 그 코인은 신호 계산뿐 아니라 손절/강제청산 체크(435행 근처)까지 이번
# 사이클엔 전혀 돌지 않는다. 지금까지는 이 상황이 로그에 전혀 남지 않아
# 사후 진단이 불가능했다 (analysis_team execution 리포트 2026-11-22_0417
# 발견점 #2, synthesizer Top3 #2). data_fetcher._log_fetch_exception과
# 동일한 방식(코인별 1시간 쓰로틀)으로 로그 폭주 없이 추적 가능하게 한다.
_warned_missing_coin_data: dict[str, float] = {}
_MISSING_COIN_DATA_LOG_INTERVAL_SEC = 3600

# 위와 같은 이유로, 코인별 부분 실패도 "지금 없다"만 경고될 뿐 "이번 결손이
# 총 몇 초 지속됐는지"는 기록되지 않았다 (analysis_team execution 리포트
# 2026-11-29_1221 발견점 #2, synthesizer Top3 #2). 코인별로 최초 결손 시각만
# 기록해두고, 그 코인의 가격이 다시 들어오는 사이클에 지속시간을 한 번
# 로그로 남긴다 — 역시 순수 진단용이며 매매 로직에는 영향 없다.
_missing_coin_fail_started: dict[str, float] = {}

# run_one_cycle() 맨 앞에서 모든 코인의 캔들 수집이 전부 실패하면(Upbit 전체
# 장애 등) 위 missing_coins(부분 실패)와 달리 지금까지 쓰로틀 없이 매
# 사이클(최대 1440회/일) log.warning을 그대로 반복 남겼다 (analysis_team
# execution 리포트 2026-11-22_1723 발견점 #2). 다른 반복 경고들과 같은
# 패턴으로 1시간에 1회만 전체 경고, 그 사이엔 로그를 생략한다 — heartbeat.txt/
# progress.stage="error"가 이미 "지금도 실패 중"이라는 정보를 대시보드/
# 워치독에 매 사이클 전달하므로 run.log 쪽 정보 손실은 적다.
_warned_all_candles_fail: float | None = None
_ALL_CANDLES_FAIL_LOG_INTERVAL_SEC = 3600

# 위 _warned_all_candles_fail은 "실패 중 반복 경고를 쓰로틀하는 것"만 다루고,
# 복구 시점에 "이번 장애가 총 몇 초 지속됐는지"는 기록하지 않았다.
# heartbeat.txt/progress.stage="error"가 "지금 실패 중"이라는 정보는 실시간
# 대시보드에 보여주지만, 장애가 끝난 뒤 run.log만 다시 봐서는 지속시간을 알
# 방법이 없었다 (analysis_team execution 리포트 2026-11-29_1221 발견점 #2,
# synthesizer Top3 #2). 최초 실패 시각만 기록해두고 복구 시점에 차이를 한 번
# 로그로 남긴다 — 매매 로직은 전혀 건드리지 않는 순수 진단용 변경이다.
_all_candles_fail_started: float | None = None

# run_one_cycle()이 가져온 candles[coin]이 HTTP 200 + 정상 JSON이면 무조건
# "신선한" 데이터로 간주했다 — Upbit이 네트워크 에러 없이 지연/캐시된 응답을
# 돌려주면 사이클은 "정상 완료"로 기록되고 오래된 가격으로 매매가 조용히
# 계속되지만 run.log에는 아무 흔적도 남지 않았다 (analysis_team execution
# 리포트 2026-11-22_1818 발견점 #1, synthesizer Top3 #3). 매매 로직은 건드리지
# 않고 진단용 경고만 남긴다 — 다른 쓰로틀들과 동일한 코인별 1시간 패턴.
_warned_stale_candle: dict[str, float] = {}
_STALE_CANDLE_LOG_INTERVAL_SEC = 3600
_CANDLE_STALENESS_WARN_SEC = 240  # 4분(Upbit 정상 응답 지연 오탐 방지용 여유 + 사이클 60초 대비 충분한 마진)

# run_one_cycle()에서 len(df) < strat.min_bars()이면(캔들 부족) 그 코인만 이번
# 사이클 신호 계산을 조용히 건너뛴다(아래 424행 근처). 신규 코인 추가,
# min_bars() 요구치 증가, count 파라미터 변경 등으로 특정 (전략, 코인) 조합이
# 영구적으로 신호 계산에서 빠져도 지금까지는 로그에 전혀 남지 않아 사후 추적이
# 불가능했다 (analysis_team execution 리포트 2026-11-22_1018 발견점 #1,
# synthesizer Top3 #1). 처음에는 (strat_name, coin) 조합마다 영구 1회만
# 경고하는 set으로 구현했으나, 이러면 복구(len(df) >= min_bars()) 후
# 완전히 다른 원인으로 같은 조합에서 재발해도 다시는 경고가 남지 않는
# 공백이 있었다. 다른 쓰로틀(_warned_stale_candle 등)과 동일하게 값을
# 마지막 경고 시각으로 바꾸고, 복구 시 키를 pop해 다음 결손 시 즉시
# 재경고하도록 한다 (analysis_team execution 리포트 2026-12-02_0021
# 발견점 #1, synthesizer Top3 #2).
_warned_insufficient_bars: dict[tuple[str, str], float] = {}
_INSUFFICIENT_BARS_LOG_INTERVAL_SEC = 3600

# prices_krw 추출과 신선도 체크는 캔들의 "마지막 행"만 본다. Upbit 응답이
# 마지막 행은 정상이면서 중간 행에 NaN/이상치를 섞어 보내는 경우, 전략의
# signal_with_confidence(df)는 df 전체를 쓰므로 어떤 경고 경로도 거치지 않고
# 조용히 왜곡된 신호가 계산될 수 있었다. 매매 로직은 건드리지 않고 순수
# 진단용 카운트만 남긴다 — 다른 쓰로틀들과 동일한 코인별 1시간 패턴
# (analysis_team execution 리포트 2026-11-28_2318 발견점 #2, synthesizer
# Top3 #1).
_warned_candle_nan: dict[str, float] = {}
_CANDLE_NAN_LOG_INTERVAL_SEC = 3600

# MAX_TRADE_FRACTION이 과거 고정 50%(README에 기록된 옛값)보다 공격적인 90%로
# 이미 바뀌었는데(위 상수 선언부), 실제로 고확신 신호(90% 근처 베팅)가 얼마나
# 자주 나오는지는 지금까지 집계된 적이 없었다. 값 자체를 당장 낮추거나 올리지
# 않고, 먼저 분포를 관측해 조정 필요 여부를 판단할 근거부터 쌓는다 — 신호/베팅
# 로직은 전혀 건드리지 않는 순수 카운터다 (analysis_team risk 리포트
# 2026-11-28_2318 발견점 #2, 구체적 제안 #2, synthesizer Top3 #2).
_HIGH_CONFIDENCE_THRESHOLD = 0.9  # 이 이상이면 "MAX_TRADE_FRACTION 근처"로 집계
_confidence_stats = {"near_cap": 0, "total": 0, "last_logged": None}
_CONFIDENCE_STATS_LOG_INTERVAL_SEC = 3600

# ma_cross_rsi/macd_momentum 신호 중복도 진단(strategies.signal_overlap_stats,
# analysis_team strategy 리포트 2026-12-03_0018 적용)이 지난 회차에 함수만
# 추가되고 호출부가 빠져 있었다("죽은 코드") — 여기서 실제로 배선해 수치가
# 쌓이게 한다. signal_series() 재계산이 코인당 추가 연산이라 사이클마다
# 돌리지 않고 confidence_stats와 동일하게 1시간 간격으로만 계산 자체를
# 건너뛴다(analysis_team strategy 리포트 2026-12-03_0618 발견점 #1/구체적
# 제안, synthesizer Top3 #2). 매매 판단(신호/베팅 로직)에는 전혀 쓰이지
# 않는 순수 진단/관측용 집계다.
_signal_overlap_state = {"last_logged": None}
_SIGNAL_OVERLAP_LOG_INTERVAL_SEC = 3600

# bollinger_rsi/trend_follow는 거래량(volume) 컬럼을 전혀 쓰지 않아, 체결
# 한두 건으로 종가가 크게 흔들리는 저유동성 구간에서도 똑같이 BUY/SELL
# 신호를 낸다 — 거래량 필터(HOLD 가드) 도입 자체는 저유동성 구간의 실제
# 반등 기회까지 놓칠 수 있는 트레이드오프가 있어, 먼저 "저거래량 구간에서
# 실제로 신호가 얼마나 나는지"부터 관측하고 사람이 필터 도입 여부를
# 판단한다. 신호/베팅 로직은 전혀 건드리지 않는 순수 진단 집계다
# (analysis_team strategy 리포트 2026-12-06_0617 구체적 제안 #1, synthesizer
# Top3 #3).
_VOLUME_SIGNAL_STRATEGIES = ("bollinger_rsi", "trend_follow")
_VOLUME_SIGNAL_WINDOW = 20  # 직전 N개 봉 평균 거래량과 비교(1분봉 20개 = 20분)
_LOW_VOLUME_SIGNAL_RATIO = 0.3  # 평균 대비 이 비율 미만이면 "저거래량 구간"으로 집계
_volume_signal_counts: dict[tuple[str, str], dict] = {}
_volume_signal_stats = {"last_logged": None}
_VOLUME_SIGNAL_LOG_INTERVAL_SEC = 3600

# 위 _confidence_stats 집계는 1시간마다 "근접 90% 비율"을 로그로만 남기고
# 있었고, 그 수치가 얼마 이상이면 MAX_TRADE_FRACTION을 재검토해야 하는지에
# 대한 기준이 코드/로그 어디에도 없어 집계가 실제 의사결정으로 이어지지
# 않았다. MAX_TRADE_FRACTION 값 자체는 건드리지 않고, near_cap 비율이 이
# 비율을 넘으면 info 대신 warning으로 "재검토 필요" 수준의 로그 한 줄만
# 추가한다 — 매매 판단(베팅 비율 계산) 로직에는 영향 없는 순수 로깅 변경이다
# (analysis_team risk 리포트 2026-11-29_1818 발견점 #1, 구체적 제안 #1,
# synthesizer Top3 #2).
_NEAR_CAP_ACTION_RATIO = 0.3

# CYCLE_ELAPSED_WARN_THRESHOLD_SEC(30초) 경고는 임계치를 "넘긴" 사이클만
# 남기므로, 그 전까지 평상시 사이클이 5초->15초->25초처럼 서서히 느려지는
# 드리프트 추세는 경고가 뜨기 전까지 run.log 어디에도 수치가 남지 않아 사전
# 관찰이 불가능했다 (analysis_team execution 리포트 2026-11-30_1821 발견점
# #2, synthesizer Top3 #2). 매 사이클(1분)마다 무조건 찍으면 로그가 금방
# 폭주하므로, 재학습/정리가 섞이지 않은 평상시 사이클의 _elapsed만 모아
# 평균/최대값을 10분마다 한 번씩 info 로그로 요약한다 — 매매 판단/타이밍
# 로직은 전혀 건드리지 않는 순수 관측용 집계다(_confidence_stats와 동일한
# 패턴).
_cycle_elapsed_stats = {"count": 0, "sum": 0.0, "max": 0.0, "last_logged": None}
CYCLE_ELAPSED_STATS_LOG_INTERVAL_SEC = 600

# portfolio.py는 코인당 자본을 균등 분배(1/6)하지만, 가격 변동에 따라 특정
# 코인의 평가금액이 한쪽으로 쏠릴 수 있다. 지금까지는 slot_values_krw()가
# DB(slot_values 테이블)에 저장만 되고 임계치 경고는 없어, 쏠림이 심해져도
# run.log로는 알 수 없었다 (analysis_team risk 리포트 2026-11-28_2118 구체적
# 제안 #2). 자동 리밸런싱이 아니라 관측용 경고만 추가하며, 매매 판단에는
# 영향 없다. (포트폴리오 키, 코인)별 1시간 쓰로틀로 로그 폭주를 막는다.
_warned_coin_concentration: dict[tuple[str, str], float] = {}
_COIN_CONCENTRATION_LOG_INTERVAL_SEC = 3600
_COIN_CONCENTRATION_WARN_RATIO = 0.4

# 위 코인 쏠림 경고는 "거래 후 슬롯 비중"만 사후적으로 보여줄 뿐, "이번 거래
# 자체가 total_value_krw 대비 몇 %였는지"는 어디에도 기록되지 않았다 — 슬롯이
# 커질수록(코인 간 자금 이동이 없는 cumulative 구조라 슬롯은 독립적으로
# 불어난다) MAX_TRADE_FRACTION(슬롯 cash 대비 비율)이 적용하는 거래 1건의
# 절대 KRW 규모도 같이 커지는데, 쏠림+고확신 거래가 겹치는 바로 그 순간의
# 집중 리스크를 직접 볼 지표가 비어 있었다. 매매 판단 로직은 전혀 건드리지
# 않는 순수 관측이며, 기존 코인 쏠림(0.4)보다 낮은 임계값을 써서 "거래 단위"
# 집중도를 따로 본다. (포트폴리오 키, 코인)별 1시간 쓰로틀은 코인 쏠림 경고와
# 동일한 패턴 (analysis_team risk 리포트 2026-12-01_1821 발견점 #1, 구체적
# 제안, synthesizer Top3 #3).
_warned_trade_notional: dict[tuple[str, str], float] = {}
_TRADE_NOTIONAL_WARN_RATIO = 0.15
# 쓰로틀 간격은 처음부터 전용 상수 없이 위 _COIN_CONCENTRATION_LOG_INTERVAL_SEC를
# 그대로 재사용했다 — 지금은 둘 다 3600초라 동작에 문제가 없지만, 코인 쏠림
# 경고와 거래 집중도 경고는 서로 다른 지표라 한쪽 간격만 조정하려 하면
# 의도치 않게 다른 경고의 간격까지 같이 바뀌는 숨은 결합이었다 (analysis_team
# execution 리포트 2026-12-02_0021 발견점 #2, synthesizer Top3 #2).
_TRADE_NOTIONAL_LOG_INTERVAL_SEC = 3600

# 위 두 관측(코인 쏠림, 거래 1건 집중도)은 "평가금액/거래금액 비중"만 보고,
# near_cap_ratio(위 _NEAR_CAP_ACTION_RATIO)와 코인별 손절 발동 빈도처럼
# "임계치 초과 시 경고" 패턴이 이미 적용된 다른 지표들과 달리, 정작 전략이
# 손실을 계속 키우고 있는지를 가장 직접적으로 보여주는 portfolio.py의
# max_drawdown_pct(update_drawdown())에는 같은 패턴이 빠져 있었다 — 손실 중
# 계속 매매(물타기 포함)가 실제로 누적 손실로 이어지고 있는지 run.log만
# 봐서는 알 수 없는 사각지대였다. 드로다운 자체를 줄이는 개입(강제
# 리밸런싱/매매 중단 등)은 하지 않고, _confidence_stats와 동일한 "사이클마다
# 최신값만 캡처 -> 1시간마다 한 번 집계해 로그+meta 노출 후 다음 주기로"
# 패턴만 추가한다 — 매매 판단(배분/손절/베팅비율) 로직은 전혀 건드리지 않는
# 순수 관측용 추가다 (analysis_team risk 리포트 2026-12-02_1818 발견점 #1,
# 구체적 제안, synthesizer Top3 #1).
_MAX_DRAWDOWN_WARN_RATIO = 0.5
_MAX_DRAWDOWN_LOG_INTERVAL_SEC = 3600
_drawdown_stats = {"last_logged": None}
# 전략/모드 포트폴리오 키 -> 가장 최근 사이클에서 관측된 max_drawdown_pct.
# 누적이 아니라 매 사이클 덮어쓰는 "현재 상태" 스냅샷이라 별도 reset이
# 필요 없다 (해당 전략/모드가 이번 사이클에 처리되지 않았다면 이전 값이
# 그대로 남아 다음 1시간 집계 때 쓰인다 — 포트폴리오 집합은 거의 바뀌지
# 않으므로 실질적인 영향은 없다).
_drawdown_pct_by_key: dict[str, float] = {}

# 같은 risk 리포트 발견점 #2: portfolio.py의 cash_depleted_warned 플래그(코인당
# 초기 배분의 5% 미만으로 현금이 줄면 buy()가 한 번만 True로 세팅)가 설정만
# 되고 main_loop.py 어디서도 읽히지 않아, "죽은 슬롯"이 DB 문서 안에서만
# 조용히 켜진 채 운영자가 보려면 DB 문서를 직접 열어야 했다. 새 쿼리/스키마
# 변경 없이 이미 메모리에 로드돼 있는 pf.slots를 그대로 순회해 전략/모드별
# 개수만 세고, 위 드로다운 집계와 같은 1시간 요약에 얹는다 — 배분/매매 판단
# 로직은 전혀 건드리지 않는 순수 관측용 추가다.
_cash_depleted_count_by_key: dict[str, int] = {}

# 코인 균등(1/6) 자본 배분이어도 "손절 발동 빈도"까지 균등하다는 보장은 없다
# — 변동성이 큰 코인(예: DOGE)은 동일한 STOP_LOSS_PCT(가격% 기준)를 더
# 자주/빠르게 건드릴 수 있다. 위 코인 쏠림 경고는 "평가금액 비중"만 보고
# "코인별 손절 발동 횟수" 차이는 보지 않으므로, 설계 의도(균등 리스크 배분)가
# 실제로 지켜지는지 확인할 지표가 비어 있었다. storage.stop_loss_counts_by_coin()은
# 이미 dashboard.py가 쓰는 기존 조회 함수라 새 쿼리/스키마 변경 없이 그대로
# 재사용하고, run.log에도 1시간마다 같이 남겨 코드를 직접 열어보지 않아도
# 분포를 알 수 있게 한다 — 손절선/배분 로직은 전혀 건드리지 않는 순수 관측용
# 추가다 (analysis_team risk 리포트 2026-11-29_0117 발견점 #3, 구체적 제안,
# synthesizer 2순위).
_STOP_LOSS_DIST_LOG_INTERVAL_SEC = 3600
_stop_loss_dist_stats = {"last_logged": None}

# storage.simultaneous_stop_events()는 "같은 전략에서 같은 분에 2개 이상
# 코인이 동시에 손절/강제청산된" 시장 전체 급락 신호를 이미 집계하고
# dashboard.py가 쓰고 있었지만, run.log 쪽에는 대응되는 로그가 없어서
# 대시보드를 그 시점에 보고 있지 않으면 동시손절 발생 자체를 놓칠 수 있었다
# (analysis_team risk 리포트 2026-12-01_0023 발견점 #1). 새 쿼리/스키마 없이
# 기존 함수를 그대로 재사용하는 순수 관측용 추가이며, lookback_days=1로 좁혀
# stop_loss_counts_by_coin(90일)보다 DB 조회 비용을 더 낮춘다. 이 로그는
# 사람이 보고 판단하라는 관측용일 뿐 자동 매매 중단으로 이어지지 않는다.
_SIMULTANEOUS_STOP_LOG_INTERVAL_SEC = 3600
_simultaneous_stop_stats = {"last_logged": None}

# 위 두 관측(코인 쏠림 경고, 코인별 손절 발동 빈도 로깅)은 모두 "관측"만 하고
# "언제 사람이 개입해 배분/STOP_LOSS_PCT를 재검토해야 하는지" 명시적 기준이
# 없었다. 코드로 자동 판단/리밸런싱하면 "6개 코인 균등 배분"이라는 단순하고
# 설명 가능한 실험 설계 자체가 깨지므로(소수 데이터로 과적합된 파라미터가 될
# 위험), 값 자체를 바꾸는 코드는 추가하지 않고 사람이 run.log를 볼 때 참고할
# 기준만 문서화한다: 특정 코인이 _COIN_CONCENTRATION_WARN_RATIO(위, 평가금액
# 쏠림) 또는 코인별 손절 발동 빈도(storage.stop_loss_counts_by_coin())에서
# 몇 주 연속으로 다른 코인 대비 뚜렷하게 치우친 패턴을 보이면, 그때 사람이
# 코인별 배분 또는 STOP_LOSS_PCT 차등화 여부를 직접 재검토할 것 (analysis_team
# risk 리포트 2026-11-29_1818 발견점 #2, 구체적 제안 #2, synthesizer 참고).

# 손절 기준선(first_entry_price_krw) 자체는 이미 "최초 진입가 고정"으로
# 물타기형 밀림을 막았지만(위 apply_sell_signal 관련 설명), BUY 신호가
# 반복될 때 "이미 미실현 손실 중인 포지션에 추가매수(물타기)"가 로직상 계속
# 가능하다는 점은 막지 않았다 — 의도적 분할매수(DCA)와 구분이 안 돼 하드
# 가드를 넣을지 말지는 보류 중이지만, 그 판단 근거가 될 관측 지표 자체가
# 없었다. buy()/apply_buy_signal()의 매매 판단 로직은 전혀 건드리지 않고,
# "얼마나 자주 발생하는지"만 전략/코인별로 세어 1시간마다 run.log + meta로
# 노출한다 — 숫자가 쌓이면 하드 가드 도입 여부를 사람이 판단할 수 있다
# (analysis_team risk 리포트 2026-11-30_1218 발견점 #1, 구체적 제안,
# synthesizer Top3 #2).
_LOSING_ADDON_BUY_LOG_INTERVAL_SEC = 3600
# 키는 (portfolio_key(strat_name, mode), coin)이다 — 처음에는 (strat_name, coin)
# 이었으나, 코인 쏠림 경고(위 _warned_coin_concentration)와 거래 집중도 경고
# (_warned_trade_notional)가 이미 portfolio_key로 reset/cumulative를 구분하는
# 것과 달리 이 집계(와 아래 숏 집계)만 strat_name만으로 키를 둬 두 모드의
# 추가매수/매도 건수·금액이 한 카운터에 합산되고 있었다. reset(7일마다
# 재시작)과 cumulative(무한 복리)는 금액 스케일 자체가 달라, 합산된 숫자만
# 으로는 어느 모드가 실제로 물타기를 하고 있는지 알 수 없었다 — 집계 로직
# 자체는 그대로 두고 키만 다른 관측들과 같은 기준으로 맞춘다 (analysis_team
# risk 리포트 2026-12-03_0018 발견점 #2, 구체적 제안, synthesizer Top3 #2).
_losing_addon_buy_counts: dict[tuple[str, str], int] = {}
# first_entry_price_krw 고정으로 손절 트리거 %가 밀리는 문제는 이미
# 해결됐지만, 같은 드로다운 중 BUY가 반복되면 qty가 계속 늘어 손절 시점의
# 손실 "금액"은 건수와 무관하게 커질 수 있다 — 건수만 세는 위
# _losing_addon_buy_counts와 나란히 실제 투입 금액(KRW)도 누적해, 금액 규모를
# 사람이 판단할 근거로 남긴다. buy()/apply_buy_signal() 로직은 전혀 건드리지
# 않는 순수 관측 추가다 (analysis_team risk 리포트 2026-12-01_1821 발견점 #2,
# 구체적 제안, synthesizer Top3 #3).
_losing_addon_buy_krw: dict[tuple[str, str], float] = {}
# cumulative 모드에서는 슬롯 자본이 반복 손절/수익으로 시간에 따라 불어나거나
# 줄어들 수 있어, 같은 원 단위 금액(_losing_addon_buy_krw)도 시점에 따라
# 포트폴리오에서 차지하는 비중이 달라진다 — 절대 금액만으로는 "지금 물타기가
# 포트폴리오 대비 얼마나 큰 비중을 차지하는지" 추세 비교가 왜곡될 수 있다.
# 추가매수가 집계될 때마다(_losing_addon_buy_krw와 같은 시점) 그 전략/코인의
# 최신 total_value_krw를 같이 남겨, 주기적 로깅 시점에 "누적 투입액 / 최신
# 포트폴리오 평가금액" 비율을 함께 노출한다. buy()/apply_buy_signal() 로직은
# 전혀 건드리지 않는 순수 관측 추가다 (analysis_team risk 리포트
# 2026-12-02_1218 발견점 #5, 구체적 제안, synthesizer Top3 #3).
_losing_addon_buy_last_total_value: dict[tuple[str, str], float] = {}
_losing_addon_buy_stats = {"last_logged": None}
# 숏 쪽 "물타기" 관측. portfolio.py docstring(96~99줄 근처)은 롱/숏 모두 추가
# 진입 시 평단가가 밀려 손절선이 뒤로 밀리는 리스크가 대칭적이라고 명시하는데,
# 위 _losing_addon_buy_* 관측은 BUY(롱) 분기에만 있고 SELL(숏) 분기에는 대응
# 로직이 없었다 — apply_sell_signal()/open_short() 매매 판단 로직은 전혀
# 건드리지 않고, 롱과 동일한 패턴으로 "이미 미실현 손실 중인 숏에 SELL
# 신호로 추가 진입"이 얼마나 자주 발생하는지만 센다. 숏은 가격이 최초
# 진입가보다 "오를" 때 손실 방향이라는 점만 롱과 다르다 (analysis_team risk
# 리포트 2026-12-03_0018 발견점 #1, 구체적 제안, synthesizer Top3 #2).
_losing_addon_short_counts: dict[tuple[str, str], int] = {}
_losing_addon_short_krw: dict[tuple[str, str], float] = {}

# "reset" 포트폴리오(RESET_DAYS일마다 초기화)들이 서로 다른 시점에 처음
# 생성되면(신규 전략 추가 등) 각 전략의 RESET_DAYS일 윈도 시작 시각이
# 어긋나, "단기 성과 비교"가 목적인 reset 포트폴리오끼리 실제로는 서로 다른
# 기간을 비교하게 될 수 있다 — _record_reset_started()(위 근처)가 그 시작
# 시각을 meta(reset_started_at:<strategy>)에 "기록"만 하고 강제 동기화는
# 하지 않는 의도적 설계이므로, 이 블록도 동기화를 강제하지 않고 전략별
# 시작 시각 차이를 1시간마다 run.log + meta로 경고 노출만 한다 — 어떤 매매
# 판단에도 쓰이지 않는 순수 관측 추가다 (analysis_team risk 리포트
# 2026-12-06_0617 구체적 제안 #2, synthesizer Top3 #2).
_RESET_WINDOW_LOG_INTERVAL_SEC = 3600
_RESET_WINDOW_WARN_GAP_SEC = 24 * 3600  # 전략 간 reset 시작 시각 차이가 하루 이상이면 경고
_reset_window_stats = {"last_logged": None}


# retrain_lstm() 실행 중인지(최초 학습 또는 정기 재학습 슬롯) 표시하는 전역
# 플래그. _handle_sigint가 항상 "이번 사이클 끝나면 정지합니다"라고 출력하면,
# 재학습(수 분~수십 분 소요, HISTORY_DAYS_FOR_TRAIN일치 재수집+학습)이 진행
# 중일 때 Ctrl+C를 눌러도 똑같은 메시지가 나와 운영자가 "곧 멈춘다"고 오해할
# 수 있었다 — 실제로는 재학습이 끝나야 _stop이 반영된다 (analysis_team
# execution 리포트 2026-11-22_0618 발견점 #2, synthesizer 참고). retrain_lstm()
# 자체는 그대로 두고 호출부에서만 켜고/끄므로 재학습 로직에는 영향이 없다.
_in_retrain = False


# LSTM 재학습이 (모든 코인 학습 실패, 또는 retrain_lstm() 자체의 예외로) 이번
# 슬롯을 "완료"로 기록하지 못하면 last_retrain_at이 갱신되지 않아,
# retrain_is_due()가 다음 사이클(60초 후)에도 계속 True를 반환한다. 원인
# (네트워크 장애, 디스크 쓰기 실패, 모델 저장 권한 문제 등)이 금방 해소되지
# 않으면 매분 90일×6코인 재수집+학습을 무제한 반복 시도하면서 그 동기 구간
# 동안 매매 사이클(신호 계산, 손절/강제청산 체크)까지 계속 멈춰 세우는
# 구조적 결함이 있었다 (analysis_team execution 리포트 2026-11-15_2217에서
# 처음 지적, 2026-11-23_0219에서 재지적 — 그동안 미해결). 전면 실패/예외가
# 발생하면 이 시각까지는 retrain_is_due()가 True여도 재시도하지 않고 정상
# 매매 사이클만 돈다. 진짜 일시적 장애라면 최대 _RETRAIN_FAILURE_BACKOFF만큼
# 재학습이 늦어질 뿐이고, 하루 10슬롯(2시간24분 간격) 체계상 영향은 제한적이다.
_retrain_backoff_until: datetime | None = None
_RETRAIN_FAILURE_BACKOFF = timedelta(minutes=15)


def _handle_sigint(signum, frame):
    global _stop
    if _in_retrain:
        log.info("종료 신호 수신 — LSTM 재학습이 끝나야 정지합니다 (최대 수십 분 소요 가능).")
    else:
        log.info("종료 신호 수신 — 이번 사이클 끝나면 정지합니다.")
    _stop = True


signal.signal(signal.SIGINT, _handle_sigint)
signal.signal(signal.SIGTERM, _handle_sigint)


HEARTBEAT_PATH = Path(__file__).parent / "heartbeat.txt"

# set_progress()가 DB 저장 자체에 실패했을 때(예: "database is locked")
# 남기는 파일. 이 실패는 지금까지 log.warning(exc_info=True)로 콘솔/
# run.log에만 남고 대시보드 화면에는 전혀 보이지 않아서, 사용자가 콘솔을
# 계속 보고 있지 않으면 DB 경합이 잦아지고 있다는 걸 알 방법이 없었다.
# storage.set_meta()가 실패한 바로 그 상황이라 DB에는 쓸 수 없으므로,
# heartbeat.txt와 동일하게 파일 하나에 마지막 실패 내용만 덮어써서 남긴다
# (대시보드는 이 파일의 존재/최신 여부만 읽으면 되고, main_loop는 DB와
# 무관하게 항상 쓸 수 있다).
DB_ERROR_PATH = Path(__file__).parent / "last_db_error.json"


def _record_db_error(context: str, exc: Exception) -> None:
    """DB 저장 실패를 last_db_error.json에 기록 (대시보드가 읽어서 표시).
    이 함수 자체의 실패는 절대 매매 사이클을 막아서는 안 되므로 전부 삼킨다.

    _touch_heartbeat()와 동일하게 임시파일에 쓰고 replace()로 교체한다(직접
    write_text가 아님) — 대시보드가 이 파일을 읽는 바로 그 순간 프로세스가
    죽으면(OOM kill, 강제종료 등) 직접 쓰기는 파일이 반쯤 쓰인 JSON으로 남을
    수 있어 대시보드가 파싱 에러를 낼 수 있었다 (analysis_team execution
    리포트 2026-11-30_1218 발견점 #1). 같은 파일시스템 안에서의 rename은
    원자적이라 이 경로로는 반쯤 쓰인 내용이 보이지 않는다."""
    try:
        tmp_path = DB_ERROR_PATH.with_name(f"{DB_ERROR_PATH.name}.{os.getpid()}.tmp")
        tmp_path.write_text(
            json.dumps(
                {
                    "context": context,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "occurred_at": datetime.now(timezone.utc).isoformat(),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        tmp_path.replace(DB_ERROR_PATH)
    except OSError:
        pass


def _clear_db_error() -> None:
    """다음 저장이 성공하면 이전 에러 표시를 지운다 (대시보드에 해묵은
    경고가 계속 떠 있지 않도록)."""
    try:
        DB_ERROR_PATH.unlink(missing_ok=True)
    except OSError:
        pass


def _touch_heartbeat() -> None:
    """watchdog.bat가 "멈췄는지"를 판단하는 유일한 근거. SQLite를 매번 열어
    파싱하는 대신, 파일 하나의 수정시각(mtime)만 보면 되게 가장 가벼운
    방식으로 분리했다. set_progress()가 상태 전환마다, 그리고 데이터 수집처럼
    오래 걸리는 단계 중간(fetch_all_minute_history의 on_progress 콜백)에도
    호출돼서, "원래 오래 걸리는 중"과 "진짜로 멈춤"을 구분할 수 있게 한다.

    임시파일에 쓰고 rename으로 교체한다(직접 write_text가 아님) — watchdog이
    이 파일의 mtime/내용을 읽는 바로 그 순간에 프로세스가 죽으면(쓰기 도중
    크래시) 직접 쓰기는 파일이 반쯤 쓰인 채로 남을 수 있었다. heartbeat.txt는
    watchdog 판단의 유일한 근거라 손상되면 오탐(거짓 "멈춤" 판정)으로 이어질
    수 있는데, 같은 파일시스템 안에서의 rename은 원자적이라 이 경로로는 절대
    반쯤 쓰인 내용이 보이지 않는다 (analysis_team execution 리포트
    2026-11-29_0622 발견점 #3). 이 함수는 fetch_all_minute_history()의
    on_progress 콜백을 통해 코인별 수집 스레드에서도 동시에 호출될 수 있어
    (628행 근처 docstring 참고), 임시파일 이름에 PID+스레드ID를 넣어 두 스레드가
    같은 임시파일을 동시에 쓰다 서로의 내용을 덮어써 깨뜨리는 것을 막는다."""
    try:
        tmp_path = HEARTBEAT_PATH.with_name(
            f"{HEARTBEAT_PATH.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        tmp_path.write_text(datetime.now(timezone.utc).isoformat(), encoding="utf-8")
        tmp_path.replace(HEARTBEAT_PATH)
    except OSError:
        pass  # 하트비트 파일 쓰기 실패는 워치독만 못 믿게 할 뿐, 매매 자체는 막지 않는다


def set_progress(stage: str, detail: str = "", **extra) -> None:
    """대시보드가 보여줄 '지금 뭐 하고 있는지' 상태. 매 단계 전환마다 갱신.
    stage: idle | collecting | training | cycle_running | sleeping | error

    주의: 커넥션을 파라미터로 받지 않고 매번 자체적으로 짧게 연다. 데이터
    수집/학습처럼 몇 분씩 걸리는 작업 중에도 이 함수가 자주 호출되는데,
    만약 바깥에서 전달받은 긴 커넥션에 썼다면 그 작업 전체 시간 동안 DB
    쓰기 잠금을 들고 있게 되어 동시에 도는 다른 프로세스(main_loop 사이클,
    dashboard, retrain_now.py 등)가 "database is locked"를 만난다. 매번
    새로 열고 즉시 commit+close하면 그 순간만 짧게 잠겼다가 바로 풀린다.

    주의: 이 함수는 "진단/부가 기능"이라 매매 사이클을 막아서는 안 된다.
    storage.connect()/set_meta()가 예외를 던지면(예: 일시적 DB 잠금) 그
    예외가 run_one_cycle() 맨 앞(캔들 수집·전략 루프 시작 전)에서 그대로
    전파되어 그 사이클(1분) 전체가 통째로 스킵되는 문제가 있었다
    (analysis_team 2026-11-22_1922_execution.md). _touch_heartbeat()가
    OSError를 자체적으로 삼키는 것과 동일한 원칙을 여기에도 적용한다."""
    _touch_heartbeat()
    try:
        with storage.connect() as conn:
            storage.set_meta(conn, "progress", {
                "stage": stage,
                "detail": detail,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                **extra,
            })
        _clear_db_error()  # 이번 저장이 성공했으니 이전에 남겨둔 에러 표시가 있다면 지운다
    except Exception as e:
        log.warning("set_progress(%r) 저장 실패 — 매매 사이클은 계속 진행", stage, exc_info=True)
        _record_db_error(f"set_progress({stage!r})", e)


def portfolio_key(strategy_name: str, mode: str) -> str:
    """storage의 portfolios 테이블은 strategy 하나를 PK로 쓰므로,
    storage.make_portfolio_key()로 '<strategy>__<mode>' 형태의 이름 공간을
    만들어 reset/cumulative를 구분한다 (조립 로직을 storage.py 한 곳으로
    모음 — analysis_team 리포트 2026-11-16_1619_storage.md)."""
    return storage.make_portfolio_key(strategy_name, mode)


def load_or_new_portfolio(conn, strategy_name: str, mode: str = "cumulative",
                           prices_krw: dict[str, float] | None = None) -> Portfolio:
    key = portfolio_key(strategy_name, mode)
    doc = storage.get_portfolio(conn, key)
    if doc:
        pf = Portfolio.from_doc(doc)
        if mode == "reset" and _reset_is_due(pf.created_at):
            # 리셋 직전 보유 중이던 포지션(현금/코인 보유량/숏 포지션)이 거래
            # 기록 없이 그대로 사라져서, trades 로그만 보면 "왜 보유량이 갑자기
            # 0이 되고 현금이 1000만원이 됐는지" 사후 추적이 안 됐다
            # (analysis_team risk 리포트 2026-11-22_1219 발견점 #3). 리셋 자체
            # (단기 성과 재측정이라는 설계 의도)는 그대로 두고, 리셋 직전
            # 평가금액만 로그로 남겨 추적성을 높인다. prices_krw가 없으면
            # (방어적 — 호출부는 항상 넘기지만) 평가금액 없이 기존과 동일하게
            # 로그만 남긴다.
            if prices_krw:
                total_value = pf.total_value_krw(prices_krw)
                log.info(f"[{key}] {RESET_DAYS}일 경과 — 포트폴리오 초기화 "
                         f"(리셋 직전 평가금액 {total_value:,.0f}원)")
                # 리셋 직전 평가금액은 위 로그로만 남아 텍스트 로그를 뒤져야만
                # "N번째 리셋 구간의 최종 성과"를 알 수 있었다. 기존 snapshots
                # 테이블(신규 테이블/마이그레이션 불필요)에 리셋 직전 시점 기록을
                # 한 번 더 남겨 구조화된 조회를 가능하게 한다. snapshots에는
                # reason/label 컬럼이 없어(스키마 변경은 이번 라운드 범위 밖)
                # 리셋 전/후를 컬럼으로 구분할 수는 없지만, 이 레코드는 타임스탬프가
                # 리셋(Portfolio.new) 이전이고 pnl_pct가 0이 아닌 값으로 남아 다음
                # 사이클의 리셋 후 첫 snapshot(생성 직후라 pnl_pct가 0에 가까움)과
                # 시간순으로 구분된다. learner.recent_performance()는 현재
                # main_loop.py에서 호출되지 않아(standalone 상태) 이 레코드가 실거래
                # 판단에 영향을 주지 않는다 — 이후 learner가 실제로 연결되면 리셋
                # 경계를 건너뛰는 처리가 함께 필요하다 (analysis_team risk 리포트
                # 2026-11-29_0018 발견점 #4, 구체적 제안 #4, synthesizer Top3 #3).
                try:
                    storage.add_snapshot(conn, key, datetime.now(timezone.utc).isoformat(),
                                          total_value, pf.pnl_pct(prices_krw))
                except Exception:
                    log.warning("[%s] 리셋 직전 snapshot 기록 실패(무시하고 리셋 계속)", key, exc_info=True)
            else:
                log.info(f"[{key}] {RESET_DAYS}일 경과 — 포트폴리오 초기화")
            _record_reset_started(conn, strategy_name, key)
            return Portfolio.new(key, coins=COINS, initial_capital_krw=INITIAL_CAPITAL_KRW)
        return pf
    if mode == "reset":
        _record_reset_started(conn, strategy_name, key)
    return Portfolio.new(key, coins=COINS, initial_capital_krw=INITIAL_CAPITAL_KRW)


def _record_reset_started(conn, strategy_name: str, key: str) -> None:
    """전략별 "리셋" 포트폴리오가 새 RESET_DAYS일 윈도를 시작하는 시각을
    meta(get_meta/set_meta, storage.py의 last_lstm_train 등과 동일한 패턴)에
    기록한다. 전략마다 리셋 포트폴리오가 서로 다른 시점에 처음 생성되면(신규
    전략 추가 등) "7일 리셋 윈도"가 전략 간에 어긋나, reset 포트폴리오끼리의
    단기 성과 비교가 실제로는 동일 기간 비교가 아닐 수 있다는 점이 risk
    리포트에서 지적됐다. 리셋/신규 생성 시점에 이 값만 남겨두면, 이후
    대시보드 등에서 "전략별 리셋 윈도 시작 시각" 목록을 사람이 바로 볼 수
    있다 — 매매 판단(진입/청산, 배분, 손절 등)에는 전혀 쓰이지 않는 순수
    관측용 기록이라 기존 동작에 영향 없음 (analysis_team risk 리포트
    2026-11-30_0020 발견점 #4, synthesizer Top3 #2). 기록 실패는 리셋/생성
    자체를 막지 않도록 조용히 무시한다.
    """
    try:
        storage.set_meta(conn, f"reset_started_at:{strategy_name}", {
            "strategy": strategy_name,
            "portfolio_key": key,
            "started_at": datetime.now(timezone.utc).isoformat(),
        })
    except Exception:
        log.warning("[%s] reset_started_at meta 기록 실패(무시하고 계속)", key, exc_info=True)


def _reset_is_due(created_at_iso: str) -> bool:
    try:
        created_at = datetime.fromisoformat(created_at_iso)
    except (TypeError, ValueError):
        return False
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) - created_at >= timedelta(days=RESET_DAYS)


def _fmt_remaining(delta: timedelta) -> str:
    total_sec = max(0, int(delta.total_seconds()))
    h, rem = divmod(total_sec, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}시간 {m}분"
    if m:
        return f"{m}분 {s}초"
    return f"{s}초"


def _retrain_slots_today(now_local: datetime) -> list[datetime]:
    """오늘 날짜 기준 RETRAIN_TIMES_LOCAL 각 (시,분)을 datetime으로 변환한 목록.
    RETRAIN_TIMES_LOCAL은 시간순으로 정렬돼 있다고 가정(기본: 2시간24분 간격 10회)."""
    return [
        now_local.replace(hour=h, minute=m, second=0, microsecond=0)
        for h, m in RETRAIN_TIMES_LOCAL
    ]


def _last_due_slot(now_local: datetime) -> datetime:
    """지금(now_local) 기준으로 "가장 최근에 지나간 재학습 슬롯" 시각을 반환.
    오늘의 모든 슬롯이 아직 안 지났으면(예: 새벽 3시) 어제의 마지막 슬롯."""
    todays = _retrain_slots_today(now_local)
    passed = [t for t in todays if t <= now_local]
    if passed:
        return passed[-1]
    yesterday = now_local - timedelta(days=1)
    return _retrain_slots_today(yesterday)[-1]


def retrain_is_due(last_retrain_at) -> bool:
    """지금 LSTM 재학습을 돌려야 하는지 판단.

    하루 10번(기본 2시간24분 간격) 각 슬롯에 대해 "그 슬롯 시각이 이미 지났는데
    아직 그 슬롯만큼의 재학습을 안 했다"로 판단한다. "지금이 정확히 그
    시각이다"로 판단하면 PC가 꺼져 있거나 재시작 등으로 그 1분을 놓치는
    순간 다음 슬롯까지 영영 재학습을 못 하게 되는 문제가 있었다.
    last_retrain_at: 마지막으로 재학습을 "완료"한 시각(datetime, naive 로컬
    시간) 또는 None(한 번도 안 했음)."""
    now_local = datetime.now()
    due_slot = _last_due_slot(now_local)
    if last_retrain_at is None:
        return True
    return last_retrain_at < due_slot


def time_until_next_retrain(last_retrain_at, backoff_until: datetime | None = None) -> timedelta:
    """다음 LSTM 재학습까지 남은 시간(표시용).
    아직 안 한 지나간 슬롯이 있으면 "0초"(지금 바로) — 실제로 다음 사이클에
    바로 돌아간다. 이미 가장 최근 슬롯까지 했으면 그 다음 슬롯(오늘 나머지
    또는 내일 첫 슬롯)까지.

    backoff_until: 재학습 전면 실패 후 _retrain_backoff_until(최대 15분)이
    세워져 있으면, retrain_is_due()는 여전히 True(마지막 성공 슬롯 기준)라
    아래 "0초" 분기를 그대로 타 "다음 재학습까지 0초"가 매 사이클(1분 간격)
    반복 출력됐다 — 실제로는 의도적으로 재시도를 쉬고 있는데도 운영자가
    로그만 보면 "지금 바로 재학습해야 하는데 안 하고 있다"로 오인할 수 있는
    표시 버그였다. backoff_until이 now_local보다 미래면 그때까지 남은 시간을
    대신 반환한다(백오프 중에도 매매/재학습 로직 자체는 영향 없음 — 순수
    표시용) (analysis_team execution 리포트 2026-11-29_0223 발견점 #2,
    synthesizer Top3 #2)."""
    now_local = datetime.now()
    if backoff_until is not None and now_local < backoff_until:
        return backoff_until - now_local
    if retrain_is_due(last_retrain_at):
        return timedelta(seconds=0)
    upcoming = [t for t in _retrain_slots_today(now_local) if t > now_local]
    if upcoming:
        target = upcoming[0]
    else:
        target = _retrain_slots_today(now_local + timedelta(days=1))[0]
    return target - now_local


def last_retrain_at_from_storage(conn) -> datetime | None:
    """storage에 저장된 last_lstm_train 메타(UTC timestamp)를 읽어서,
    naive 로컬 datetime으로 변환해 반환한다. main_loop.py가 재시작돼도
    "마지막 재학습을 언제 했는지"를 메모리가 아니라 여기서 복원한다.
    기록이 없으면 None."""
    meta = storage.get_meta(conn, "last_lstm_train")
    if not meta or not meta.get("timestamp"):
        return None
    try:
        ts = datetime.fromisoformat(meta["timestamp"])
    except (TypeError, ValueError):
        return None
    if ts.tzinfo is not None:
        ts = ts.astimezone().replace(tzinfo=None)  # UTC -> 로컬 타임존(naive)
    return ts


def last_predictions_prune_date_from_storage(conn) -> str | None:
    """storage에 저장된 last_predictions_prune 메타에서 마지막으로 predictions
    보관주기 정리를 실행한 로컬 날짜(YYYY-MM-DD)를 읽어온다. 기록이 없으면 None
    (한 번도 실행 안 함 — 바로 오늘 실행하게 됨)."""
    meta = storage.get_meta(conn, "last_predictions_prune")
    if not meta:
        return None
    return meta.get("date")


def retrain_backoff_until_from_storage(conn) -> datetime | None:
    """storage에 저장된 retrain_backoff_until 메타(UTC timestamp)를 읽어서,
    naive 로컬 datetime으로 변환해 반환한다 (last_retrain_at_from_storage와
    동일한 패턴).

    _retrain_backoff_until은 지금까지 메모리(전역 변수)에만 있어서, OOM 등으로
    프로세스가 죽어 watchdog이 재시작하면 백오프가 통째로 사라졌다. 재학습이
    지속적으로 실패하는 상황(예: 디스크 꽉 참, 모델 저장 권한 문제)에서는
    "크래시 -> 재시작 -> 백오프 없이 즉시 재시도 -> 재크래시" 루프에 빠져,
    재학습 동안 매매 사이클(신호 계산, 손절/강제청산 체크)이 멈추는 구간이
    무한정 반복될 수 있었다 (analysis_team execution 리포트 2026-11-29_0622
    발견점 #1, synthesizer Top3 #1). 기록이 없거나 파싱 실패 시 None(백오프
    없음)."""
    meta = storage.get_meta(conn, "retrain_backoff_until")
    if not meta or not meta.get("timestamp"):
        return None
    try:
        ts = datetime.fromisoformat(meta["timestamp"])
    except (TypeError, ValueError):
        return None
    if ts.tzinfo is not None:
        ts = ts.astimezone().replace(tzinfo=None)  # UTC -> 로컬 타임존(naive)
    return ts


def _persist_retrain_backoff_until(backoff_until: datetime | None) -> None:
    """_retrain_backoff_until 전역 변수를 storage에도 반영해, 재시작 후에도
    retrain_backoff_until_from_storage()로 복원할 수 있게 한다. last_lstm_train과
    동일하게 "진단/보조 기능" 취급 — 저장 실패는 경고만 남기고 삼켜서 매매
    사이클 자체를 막지 않는다. backoff_until=None이면 메타의 timestamp도
    None으로 지워, 이전에 걸려 있던(이미 해제된) 백오프가 재시작 후 잘못
    복원되지 않게 한다 (analysis_team execution 리포트 2026-11-29_0622
    발견점 #1/#2, synthesizer Top3 #1)."""
    try:
        with storage.connect() as conn:
            storage.set_meta(conn, "retrain_backoff_until", {
                "timestamp": (
                    backoff_until.astimezone(timezone.utc).isoformat()
                    if backoff_until is not None else None
                ),
            })
    except Exception as e:
        log.warning(
            "retrain_backoff_until 메타 저장 실패 (이번 프로세스가 살아있는 동안은 "
            f"메모리상의 백오프가 그대로 적용됨, 재시작 시에만 복원이 안 될 수 있음): {e}"
        )


def confidence_to_trade_fraction(confidence: float) -> float:
    """확신도(0.0~1.0)를 실제 베팅 비율(MIN_TRADE_FRACTION~MAX_TRADE_FRACTION)로
    변환. 확신도가 낮아도 0으로 만들지 않는 이유: 신호 자체(BUY/SELL)는 이미
    "조건을 만족했다"는 판단이므로 최소한의 베팅은 하고, 확신도는 그 위에
    강도를 더하는 역할만 한다."""
    confidence = max(0.0, min(1.0, confidence))
    return MIN_TRADE_FRACTION + (MAX_TRADE_FRACTION - MIN_TRADE_FRACTION) * confidence


def time_until_next_cloud_analysis() -> timedelta:
    """클라우드 6에이전트 분석팀의 다음 실행(매시간 CLOUD_ANALYSIS_MINUTE_UTC분,
    UTC 기준)까지 남은 시간. 실제 실행은 클라우드에서 일어나고, 이 함수는
    표시용으로 그 스케줄을 로컬에서 계산만 한다."""
    now_utc = datetime.now(timezone.utc)
    target = now_utc.replace(minute=CLOUD_ANALYSIS_MINUTE_UTC, second=0, microsecond=0)
    if target <= now_utc:
        target += timedelta(hours=1)
    return target - now_utc


def run_one_cycle(conn) -> float | None:
    """반환값: 이번 사이클의 "캔들 수집"(Upbit API 호출, fetch_all_latest_candles)
    구간에 걸린 시간(초). main()의 사이클 지연 경고(CYCLE_ELAPSED_WARN_THRESHOLD_SEC)가
    사이클 전체 소요시간(_elapsed) 중 수집 구간이 차지한 비중을 같이 보여줄 수
    있게 측정값을 그대로 돌려준다 — 지연 원인이 네트워크(수집) 쪽인지 전략계산/
    DB쓰기 쪽인지 1차로 구분하기 위함 (analysis_team execution 리포트
    2026-11-22_2118 발견점 #2, synthesizer Top3 #1). 캔들 수집 자체가 실패해
    이번 사이클을 스킵하는 경로(아래 "if not candles")에서도 그때까지 걸린
    시간은 유효한 값이라 그대로 반환한다."""
    global _warned_all_candles_fail, _all_candles_fail_started
    now = datetime.now(timezone.utc).isoformat()
    set_progress("collecting", "최신 1분봉 수집 중...")
    _fetch_started = time.monotonic()
    candles = data_fetcher.fetch_all_latest_candles(count=max(lstm_model.SEQ_LEN + 5, 200))
    _fetch_elapsed = time.monotonic() - _fetch_started
    if not candles:
        now_mono = time.monotonic()
        if _all_candles_fail_started is None:
            _all_candles_fail_started = now_mono
        if _warned_all_candles_fail is None or (now_mono - _warned_all_candles_fail) >= _ALL_CANDLES_FAIL_LOG_INTERVAL_SEC:
            log.warning(f"캔들 수집 실패 — 이번 사이클 스킵 (같은 상황은 "
                         f"{_ALL_CANDLES_FAIL_LOG_INTERVAL_SEC}초 내 반복 경고 생략)")
            _warned_all_candles_fail = now_mono
        set_progress("error", "캔들 수집 실패, 다음 사이클에 재시도")
        return _fetch_elapsed
    if _all_candles_fail_started is not None:
        # 전체 실패가 복구됐으니, 이번 장애가 총 몇 초 지속됐는지 한 번만 남긴다.
        _downtime_sec = time.monotonic() - _all_candles_fail_started
        log.info(f"캔들 수집 전체 실패 복구 — 총 다운타임 {_downtime_sec:.0f}초")
        _all_candles_fail_started = None
    _warned_all_candles_fail = None  # 복구됐으니 다음 전체 실패 시 즉시 다시 경고

    set_progress("cycle_running", "5개 전략 신호 계산/매매 중...")

    # len(df)만 보면 "행이 존재하는지"만 확인할 뿐, Upbit 응답에 null 등 비정상
    # 값이 섞여 float(NaN)이나 0 이하 값이 그대로 들어오는 경우를 걸러내지
    # 못한다 — 그 경우 신호계산·손절체크·거래체결까지 조용히 오염된 값이
    # 전파될 수 있었다. pd.notna()와 > 0 조건만 추가해 비정상 값을 가진
    # 코인을 바로 아래 missing_coins 경로(쓰로틀 경고 + 다음 사이클 자동
    # 재시도)로 그대로 흘려보낸다 (analysis_team execution 리포트
    # 2026-11-22_2318 발견점 #2, synthesizer Top3 #1).
    # 위 pd.notna()/>0 필터는 "값이 이상해서 걸러지는" 경우만 잡는다 — Upbit이
    # 컬럼 타입 자체를 바꾸거나(예: close가 문자열로 옴) 캔들 구조가 예상과
    # 달라지는 경우는 float()/비교 연산 자체에서 예외가 나서, 기존 컴프리헨션
    # 방식으로는 그 예외가 run_one_cycle() 밖(main()의 최상위 except)까지
    # 전파돼 "코인 1개 이상값"이 "이번 사이클 전체(6코인×5전략×2포트폴리오)
    # 스킵"으로 번졌다. 전략 루프(아래)에 이미 있는 "코인별 예외 격리" 원칙을
    # 이 전처리 구간까지 확장해, 문제가 된 코인만 missing_coins 경로로 자연
    # 스킵되게 한다 (analysis_team execution 리포트 2026-11-28_2221 발견점 #1,
    # synthesizer Top3 #2).
    prices_krw = {}
    for coin, df in candles.items():
        try:
            if len(df) and pd.notna(df["close"].iloc[-1]) and df["close"].iloc[-1] > 0:
                prices_krw[coin] = float(df["close"].iloc[-1])
        except Exception as e:
            log.warning(f"[{coin}] 가격 추출 실패, 이 코인만 이번 사이클 제외: {e}")

    # 코인 중 일부만 이번 사이클 가격 데이터가 없으면(수집 실패 등), 그
    # 코인의 신호 계산과 손절체크가 모두 조용히 스킵된다 — 다음 사이클(최대
    # 1분 후)에 복구되지만, 1시간에 1회만 경고를 남겨 사후 진단이 가능하게
    # 한다 (analysis_team execution 리포트 2026-11-22_0417 발견점 #2,
    # synthesizer Top3 #2).
    missing_coins = sorted(set(COINS) - set(prices_krw.keys()))
    now_mono = time.monotonic()
    if missing_coins:
        for coin in missing_coins:
            if coin not in _missing_coin_fail_started:
                _missing_coin_fail_started[coin] = now_mono
            last_logged = _warned_missing_coin_data.get(coin)
            if last_logged is None or (now_mono - last_logged) >= _MISSING_COIN_DATA_LOG_INTERVAL_SEC:
                log.warning(f"[{coin}] 이번 사이클 가격 데이터 없음 — 신호 계산 및 손절/강제청산 "
                             f"체크 모두 스킵됨 (다음 사이클에 복구 시도, 같은 코인은 "
                             f"{_MISSING_COIN_DATA_LOG_INTERVAL_SEC}초 내 반복 경고 생략)")
                _warned_missing_coin_data[coin] = now_mono
    else:
        _warned_missing_coin_data.clear()  # 전 코인 복구됐으니 다음 결손 시 즉시 다시 경고
    # missing_coins에서 빠졌는데 아직 결손 시작 시각이 남아있는 코인은 이번
    # 사이클에 복구된 것 — 총 결손 지속시간을 한 번만 로그로 남기고 추적을 지운다.
    for coin in [c for c in _missing_coin_fail_started if c not in missing_coins]:
        _downtime_sec = now_mono - _missing_coin_fail_started.pop(coin)
        _warned_missing_coin_data.pop(coin, None)  # 이 코인만 복구된 경우에도 즉시
        # 재경고 가능 상태로 되돌린다 — 나머지 쓰로틀(_warned_candle_nan 등)과
        # 동일한 "개별 복구 시 즉시 재경고" 보장 (analysis_team execution 리포트
        # 2026-12-06_0017 발견점 #1, synthesizer Top3 #1).
        log.info(f"[{coin}] 가격 데이터 복구 — 총 다운타임 {_downtime_sec:.0f}초")

    # "가격이 있음"과 "그 가격이 최신임"은 다른 얘기다 — missing_coins는 전자만
    # 본다. candle_date_time_kst는 naive KST(UTC+9) 로컬시간이라, UTC now와
    # 직접 비교하면 9시간 오프셋 오류가 나므로 now를 KST naive로 맞춰 비교한다.
    now_kst_naive = (datetime.now(timezone.utc) + timedelta(hours=9)).replace(tzinfo=None)
    now_mono = time.monotonic()
    for coin, df in candles.items():
        # 루프 본문 전체를 코인별 try/except로 감싼다 — open_time 컬럼 타입이
        # 예상과 다르거나(예: tz-aware로 들어옴) 연산 중 예외가 나면, 감싸지
        # 않았을 때 이 for문 전체(나머지 코인 포함)가 중단되고 그 예외가 결국
        # run_one_cycle() 밖까지 전파될 수 있었다. 위 prices_krw 추출부와 같은
        # 원칙으로 코인 하나의 예외가 나머지 코인의 신선도 체크를 막지 않게
        # 격리한다 (analysis_team execution 리포트 2026-11-28_2221 발견점 #1,
        # synthesizer Top3 #2).
        try:
            if not len(df):
                continue
            # 마지막 행이 아니라 df 전체(전략이 실제로 쓰는 범위)에서 NaN
            # 개수를 센다 — 신호 왜곡 가능성을 조기에 드러내기 위한 관측용
            # 체크일 뿐, 신호 계산 자체는 건드리지 않는다. 0 이하(비정상
            # 가격)인 행도 같은 이유로 집계한다 — 가격 추출(위쪽)은 마지막
            # 행만 >0을 확인해서, 중간 구간에 0/음수 값이 섞여도 지금까지는
            # 어떤 경고 경로도 거치지 않고 그대로 전략에 들어갔다
            # (analysis_team execution 리포트 2026-11-29_0117 발견점 #1,
            # synthesizer Top3 #3).
            nan_count = int(df["close"].isna().sum())
            bad_count = int((df["close"] <= 0).sum())
            if nan_count > 0 or bad_count > 0:
                last_logged = _warned_candle_nan.get(coin)
                if last_logged is None or (now_mono - last_logged) >= _CANDLE_NAN_LOG_INTERVAL_SEC:
                    log.warning(f"[{coin}] 캔들 중 NaN {nan_count}개 + 0이하 {bad_count}개 행의 close "
                                 f"이상치 — 마지막 행은 정상이라 가격 추출/신선도 체크는 통과했지만, "
                                 f"전략이 보는 전체 구간에 이상치가 섞여 신호가 왜곡될 수 있음 (같은 "
                                 f"코인은 {_CANDLE_NAN_LOG_INTERVAL_SEC}초 내 반복 경고 생략)")
                    _warned_candle_nan[coin] = now_mono
            else:
                _warned_candle_nan.pop(coin, None)  # 복구됐으니 다음에 다시 섞이면 즉시 경고
            last_open_time = df["open_time"].iloc[-1]
            staleness_sec = (now_kst_naive - last_open_time).total_seconds()
            if staleness_sec >= _CANDLE_STALENESS_WARN_SEC:
                last_logged = _warned_stale_candle.get(coin)
                if last_logged is None or (now_mono - last_logged) >= _STALE_CANDLE_LOG_INTERVAL_SEC:
                    log.warning(f"[{coin}] 최신 캔들이 {staleness_sec:.0f}초 전 데이터(open_time="
                                 f"{last_open_time}) — Upbit 응답이 지연/캐시됐을 수 있음, 오래된 "
                                 f"가격으로 매매가 계속될 수 있음 (같은 코인은 "
                                 f"{_STALE_CANDLE_LOG_INTERVAL_SEC}초 내 반복 경고 생략)")
                    _warned_stale_candle[coin] = now_mono
            else:
                _warned_stale_candle.pop(coin, None)  # 복구됐으니 다음에 다시 지연되면 즉시 경고
        except Exception as e:
            log.warning(f"[{coin}] 캔들 신선도 체크 실패, 이 코인만 건너뜀: {e}")

    # 지난 사이클에 LSTM이 냈던 예측들을 이번 사이클의 실제가로 확정 (적중여부 계산)
    # try/except로 감싼다 (analysis_team execution 리포트 2026-11-21_2320 제안):
    # 이 호출이 전략 루프보다 "먼저" 실행되는데, 감싸지 않으면 여기서 예외가
    # storage.connect()의 with 블록까지 전파되어 rollback()이 호출되고, 아직
    # 시작도 안 한 전략 루프 자체가 통째로 스킵된다 — 전략별 격리(아래 305번째
    # 줄부터)를 만든 목적과 같은 이유로, 전략 루프 밖의 이 호출도 보호해야 한다.
    # 예측 확정은 다음 사이클(1분 후)에도 동일 가격 데이터로 재시도 가능한
    # 멱등적 동작이라, 이번 사이클에서 조용히 스킵돼도 매매 로직에는 영향이 없다.
    try:
        n_resolved = storage.resolve_predictions(conn, prices_krw)
        if n_resolved:
            log.info(f"LSTM 예측 {n_resolved}건 확정")
    except Exception as e:
        log.exception(f"LSTM 예측 확정 중 에러, 이번 사이클은 스킵 (다음 사이클에 재시도, "
                       f"전략 매매 로직에는 영향 없음): {e}")

    # 아래 전략 루프는 전략/모드별로 SAVEPOINT mode_write(1236행 근처)를 열고
    # RELEASE한다 — 이게 "사이클 전체가 이미 하나의 트랜잭션 안에 있다"는
    # 것을 전제로 하는 중첩 savepoint라는 전제다. 그런데 storage.connect()의
    # consistent_read=False 경로(main_loop이 쓰는 경로)는 커넥션 시작 시
    # 명시적 BEGIN을 걸지 않고, 바로 위 resolve_predictions()도 확정할
    # 예측이 0건이면(흔히 LSTM 모델이 아직 없는 부트스트랩 직후나 재학습
    # 백오프 중) UPDATE 자체를 실행하지 않는다. 이 조건이 겹치면 이번
    # 사이클에 열린 트랜잭션이 없는 채로 첫 SAVEPOINT에 도달해, SQLite가
    # 암묵적으로 autocommit 트랜잭션을 열고 그 "가장 바깥" savepoint의
    # RELEASE가 즉시 COMMIT으로 바뀐다 — "사이클당 커밋 1회"라는 설계
    # 의도가 바로 이 조건에서만 조용히 깨진다. conn.in_transaction이
    # sqlite3_get_autocommit()을 그대로 반영하므로 이 시점의 실제 상태를
    # 확인해, 열려있지 않을 때만 BEGIN을 걸어 항상 "이미 열린 트랜잭션
    # 안의 중첩 savepoint"가 되도록 복원한다(analysis_team execution 리포트
    # 2026-12-03_0618 발견점 #1/synthesizer Top3 #1).
    if not conn.in_transaction:
        conn.execute("BEGIN")

    # 이번 사이클에 전략x포트폴리오 전체에서 실제로 체결된 거래 건수(analysis_team
    # execution 리포트 2026-11-22_2224 발견점 #1, synthesizer Top3 #2) — run.log만
    # 보고 "신호가 없어서 거래가 없었는지"와 "거래가 있었는데 로그에 안 보였는지"를
    # 구분할 수 없던 공백을 메운다. 매매 로직에는 영향 없는 순수 집계용 카운터.
    _trades_this_cycle = 0
    # 전략__모드(portfolio_key) 단위로 이번 사이클 거래 건수를 세분화한다
    # (analysis_team execution 리포트 2026-11-23_0418 발견점 #3, synthesizer
    # Top3 #3) — 위 _trades_this_cycle(전체 합계)만으로는 특정 전략·모드 하나가
    # 계속 0건이어도 다른 전략의 거래에 가려져 run.log만으로 알아채기 어려웠다.
    # 매매 로직에는 영향 없는 순수 집계용 카운터.
    _trades_by_key: dict[str, int] = {}

    for strat_name in STRATEGY_NAMES:
        # 전략 하나당 try/except로 격리한다. run_one_cycle() 전체가
        # storage.connect()의 with 블록(한 트랜잭션) 안에서 도는데, 예전에는
        # 이 루프 안에서 예외가 하나라도 나면(예: 모델 파일 손상, 전략 내부
        # 버그) 그 예외가 run_one_cycle()까지 그대로 전파되어 storage.connect()가
        # rollback()을 호출했다 — 즉 이미 정상적으로 처리되어
        # set_portfolio/add_trades/add_snapshot까지 호출된 "먼저 도는
        # 전략들"의 이번 사이클 매매 기록까지 통째로 날아갔다. 전략별로
        # 감싸서, 하나가 실패해도 이미 처리된 다른 전략들의 commit은 그대로
        # 살리고 실패한 전략만 이번 사이클 건너뛴다.
        try:
            if strat_name == "lstm_predictor":
                strat = lstm_model.LSTMStrategy(coin=None)  # coin은 코인별로 아래서 바꿔 끼움
            else:
                params = storage.get_params(conn, strat_name) or ALL_STRATEGIES[strat_name].default_params()
                strat = ALL_STRATEGIES[strat_name](**params)

            # 신호(BUY/SELL/HOLD)와 확신도는 전략당 1번만 계산하고, reset/cumulative
            # 두 포트폴리오에 동일하게 적용한다 (매매 판단 로직은 같고, 계좌
            # 상태만 분리). 확신도(0~1)는 베팅 비율(MIN~MAX_TRADE_FRACTION)로
            # 변환되어 "얼마나 베팅할지"를 결정한다 — 애매한 신호는 조금만,
            # 뚜렷한 신호는 많이 움직인다.
            portfolios = {mode: load_or_new_portfolio(conn, strat_name, mode, prices_krw) for mode in PORTFOLIO_MODES}
            signals: dict[str, tuple[str, float]] = {}  # coin -> (signal, confidence)

            for coin, df in candles.items():
                if coin not in prices_krw or df.empty:
                    continue
                if strat_name == "lstm_predictor":
                    strat.coin = coin
                if len(df) < strat.min_bars():
                    bars_key = (strat_name, coin)
                    now_mono = time.monotonic()
                    last_logged = _warned_insufficient_bars.get(bars_key)
                    if last_logged is None or (now_mono - last_logged) >= _INSUFFICIENT_BARS_LOG_INTERVAL_SEC:
                        log.warning(f"[{strat_name}/{coin}] 캔들 부족(len={len(df)} < "
                                     f"min_bars={strat.min_bars()}) — 신호 계산 스킵 (같은 조합은 "
                                     f"{_INSUFFICIENT_BARS_LOG_INTERVAL_SEC}초 내 반복 경고 생략, 복구 "
                                     f"후 재발 시 즉시 다시 경고)")
                        _warned_insufficient_bars[bars_key] = now_mono
                    continue
                else:
                    _warned_insufficient_bars.pop((strat_name, coin), None)  # 복구됐으니 다음에 다시 부족해지면 즉시 경고
                try:
                    # 코인 단위로도 격리한다 (analysis_team execution 리포트
                    # 2026-11-16_1422 제안). 위의 전략 단위 try/except만으로는,
                    # 예를 들어 ADA의 LSTM 모델 파일이 손상되어 predict_proba나
                    # signal_with_confidence에서 예외가 나면 이미 신호를 계산한
                    # BTC/ETH 등 나머지 코인들까지 이번 사이클에서 strat_name
                    # 전체가 건너뛰어졌다. 코인 하나의 장애가 같은 전략의 다른
                    # 코인들까지 막지 않도록, 신호 계산을 코인별로도 감싼다.
                    signal_, confidence = strat.signal_with_confidence(df)
                    signals[coin] = (signal_, confidence)
                    price = prices_krw[coin]

                    # BUY/SELL 신호에서만 실제로 베팅 비율로 이어지므로(아래
                    # confidence_to_trade_fraction 호출부), HOLD는 집계에서
                    # 제외한다. 집계만 하고 바로 쓰지 않는 관측용 카운터이므로
                    # 사이클마다 즉시 로그하지 않고 1시간 간격으로 요약해서만
                    # 남긴다 (run.log 폭주 방지, 다른 쓰로틀과 동일한 패턴).
                    if signal_ in ("BUY", "SELL"):
                        _confidence_stats["total"] += 1
                        if confidence >= _HIGH_CONFIDENCE_THRESHOLD:
                            _confidence_stats["near_cap"] += 1

                        # 거래량 미사용 전략(bollinger_rsi/trend_follow)의 BUY/SELL
                        # 신호가 저거래량 구간에서 얼마나 나는지 관측(위 선언부 주석
                        # 참고). 신호/베팅 판단에는 전혀 쓰이지 않고, 계산 실패도
                        # 조용히 무시해 신호 처리 자체를 막지 않는다.
                        if strat_name in _VOLUME_SIGNAL_STRATEGIES:
                            try:
                                _vol = df["volume"]
                                if len(_vol) > _VOLUME_SIGNAL_WINDOW:
                                    _avg_vol = _vol.iloc[-_VOLUME_SIGNAL_WINDOW - 1:-1].mean()
                                    _cur_vol = _vol.iloc[-1]
                                    if pd.notna(_avg_vol) and _avg_vol > 0 and pd.notna(_cur_vol):
                                        _vol_ratio = float(_cur_vol / _avg_vol)
                                        _vkey = (strat_name, coin)
                                        _vstat = _volume_signal_counts.setdefault(
                                            _vkey, {"total": 0, "low_volume": 0, "ratio_sum": 0.0})
                                        _vstat["total"] += 1
                                        _vstat["ratio_sum"] += _vol_ratio
                                        if _vol_ratio < _LOW_VOLUME_SIGNAL_RATIO:
                                            _vstat["low_volume"] += 1
                            except Exception:
                                pass

                    if strat_name == "lstm_predictor":
                        # 바로 위 signal_with_confidence(df)가 이미 이 코인에 대해
                        # predict_proba를 호출해 strat.last_prob_up에 남겨뒀다 —
                        # 같은 df로 다시 호출하면 특징생성+forward pass가 코인당
                        # 매 사이클 중복 실행되므로, 재호출 대신 캐싱된 값을
                        # 쓴다 (analysis_team execution 리포트 2026-11-22_1418/1326,
                        # synthesizer Top3 #3).
                        prob_up = strat.last_prob_up
                        if prob_up is not None:
                            storage.add_prediction(conn, coin, now, prob_up, price)
                except FileNotFoundError as e:
                    # 모델 파일 없음(코인별 결손)은 다음 재학습 슬롯까지 매
                    # 사이클 반복될 수 있는 예측 가능한 상태라, 코인별로 최초
                    # 1회만 짧게 warning을 남기고 이후엔 조용히 건너뛴다.
                    # 그 외 예외는 아래에서 그대로 log.exception을 유지한다.
                    if coin not in _warned_missing_model:
                        log.warning(f"[{strat_name}/{coin}] 모델 파일 없음, 다음 재학습 전까지 "
                                     f"이 코인만 계속 건너뜀 (같은 전략의 다른 코인에는 영향 "
                                     f"없음, 이후 동일 사이클 반복은 로그에 남기지 않음): {e}")
                        _warned_missing_model.add(coin)
                    continue
                except Exception as e:
                    # FileNotFoundError(위)와 달리 "조용히"가 아니라 "N초마다 1회만
                    # 전체 트레이스" — 예외 타입까지 키에 포함해, 같은 코인에서
                    # 다른 종류의 새 문제가 생기면 그건 바로 전체 트레이스로
                    # 남긴다(analysis_team execution 리포트 2026-11-21_2320 제안).
                    repeat_key = (strat_name, coin, type(e).__name__)
                    last_logged = _warned_repeated_exception.get(repeat_key)
                    now_mono = time.monotonic()
                    if last_logged is None or (now_mono - last_logged) >= _REPEATED_EXCEPTION_LOG_INTERVAL_SEC:
                        log.exception(f"[{strat_name}/{coin}] 신호 계산 중 에러, 이 코인만 이번 "
                                       f"사이클 건너뜀 (같은 전략의 다른 코인에는 영향 없음): {e}")
                        _warned_repeated_exception[repeat_key] = now_mono
                    else:
                        log.warning(f"[{strat_name}/{coin}] 신호 계산 중 에러 반복 중 (같은 종류 "
                                     f"{_REPEATED_EXCEPTION_LOG_INTERVAL_SEC}초 내 전체 트레이스는 "
                                     f"이미 남겼음, 이 코인만 이번 사이클 건너뜀): {type(e).__name__}: {e}")
                    continue

            for mode, pf in portfolios.items():
                # 1) 손절/강제청산 체크를 신호 적용보다 먼저 한다 — 이번 사이클의
                # 신호가 뭐든 상관없이, 지금 들고 있는 포지션이 이미 손절선을
                # 넘었으면 먼저 정리한다 (예: SELL 신호가 또 나와도 숏을 늘리지
                # 않고, 이미 위험 수준인 포지션부터 끊는다).
                for coin, price in prices_krw.items():
                    if coin not in pf.slots:
                        continue
                    stop_reason = pf.check_stop_loss_and_liquidation(coin, price)
                    if stop_reason:
                        log.warning(f"[{portfolio_key(strat_name, mode)}] {stop_reason}")

                # 2) 신호 적용 (롱/숏 전환은 apply_buy_signal/apply_sell_signal이
                # 처리 — BUY는 숏 정리 후 롱, SELL은 롱 정리 후 숏).
                for coin, (signal_, confidence) in signals.items():
                    if coin not in pf.slots:
                        continue
                    price = prices_krw[coin]
                    fraction = confidence_to_trade_fraction(confidence)
                    if signal_ == "BUY":
                        # apply_buy_signal() 호출 전에 "이미 롱이고(qty>0),
                        # 최초 진입가보다 낮은 가격(미실현 손실 중)"인지만
                        # 확인한다 — buy()/apply_buy_signal() 자체는 건드리지
                        # 않는 순수 관측. 숏 정리 후 신규 롱 진입(위
                        # apply_buy_signal 설명 참고)은 "추가매수"가 아니므로
                        # slot.qty > 0(이미 롱 보유 중)인 경우만 집계한다.
                        _addon_slot = pf.slots[coin]
                        _is_losing_addon = (
                            _addon_slot.qty > 0
                            and _addon_slot.first_entry_price_krw > 0
                            and price < _addon_slot.first_entry_price_krw
                        )
                        if _is_losing_addon:
                            # portfolio_key(strat_name, mode)로 reset/cumulative를
                            # 구분한다 — 바로 아래 코인 쏠림/거래 집중도 경고와
                            # 동일한 키 기준 (위 _losing_addon_buy_counts 선언부
                            # 주석 참고).
                            _addon_key = (portfolio_key(strat_name, mode), coin)
                            _losing_addon_buy_counts[_addon_key] = (
                                _losing_addon_buy_counts.get(_addon_key, 0) + 1
                            )
                            # MAX_LOSING_ADDON_BUYS(기본 None=무제한)가 설정돼 있고
                            # 이번 추가매수가 상한을 넘으면 이번 사이클의 BUY만
                            # 건너뛴다 — 집계 자체는 계속 쌓아 상한 초과 이후에도
                            # "원래라면 몇 번 더 샀을지" 관측을 이어간다. 손절/
                            # 강제청산(check_stop_loss_and_liquidation)은 신호
                            # 적용보다 먼저 독립적으로 처리되므로 이 가드와 무관하게
                            # 그대로 동작한다 — 기본값 None에서는 동작 변화가 전혀
                            # 없다 (analysis_team risk 리포트 2026-12-03_1218 구체적
                            # 제안, synthesizer Top3 #2).
                            if (MAX_LOSING_ADDON_BUYS is not None
                                    and _losing_addon_buy_counts[_addon_key] > MAX_LOSING_ADDON_BUYS):
                                log.info(f"[{_addon_key[0]}/{coin}] 연속 손실 중 추가매수 상한"
                                         f"({MAX_LOSING_ADDON_BUYS}회) 초과 — 이번 BUY 신호 건너뜀")
                                continue
                        _trades_before_buy = len(pf.new_trades)
                        pf.apply_buy_signal(coin, price, fraction,
                                             reason=f"{strat_name} BUY (확신도 {confidence:.2f} -> {fraction*100:.0f}%)")
                        # buy()가 실제로 체결됐는지(현금 고갈 등으로 스킵되지
                        # 않았는지)는 new_trades에 새 Trade가 추가됐는지로
                        # 확인한다 — len 비교 없이 new_trades[-1]만 쓰면, 이번
                        # 호출이 스킵된 경우 직전 코인의 거래를 잘못 이 코인의
                        # 추가매수 금액으로 집계하게 된다.
                        if _is_losing_addon and len(pf.new_trades) > _trades_before_buy:
                            _losing_addon_buy_krw[_addon_key] = (
                                _losing_addon_buy_krw.get(_addon_key, 0.0)
                                + pf.new_trades[-1].amount_krw
                            )
                            # 이 (전략, 코인)의 최신 포트폴리오 평가금액을 같이
                            # 남겨, 주기적 로깅 시점에 누적 투입액 대비 비중을
                            # 계산할 수 있게 한다 — notional_ratio(아래 1200행
                            # 근처)와 동일하게 total_value_krw를 그때그때
                            # 재사용하는 순수 관측 추가다.
                            _losing_addon_buy_last_total_value[_addon_key] = pf.total_value_krw(prices_krw)
                    elif signal_ == "SELL":
                        # 롱의 _is_losing_addon과 대칭 — apply_sell_signal() 호출
                        # 전에 "이미 숏이고(short_qty>0), 최초 숏 진입가보다 높은
                        # 가격(숏은 가격 상승이 손실 방향)"인지만 확인하는 순수
                        # 관측. open_short()/apply_sell_signal() 자체는 건드리지
                        # 않는다 (위 _losing_addon_short_counts 선언부 주석 참고).
                        _addon_short_slot = pf.slots[coin]
                        _is_losing_short_addon = (
                            _addon_short_slot.short_qty > 0
                            and _addon_short_slot.short_first_entry_price_krw > 0
                            and price > _addon_short_slot.short_first_entry_price_krw
                        )
                        if _is_losing_short_addon:
                            _addon_short_key = (portfolio_key(strat_name, mode), coin)
                            _losing_addon_short_counts[_addon_short_key] = (
                                _losing_addon_short_counts.get(_addon_short_key, 0) + 1
                            )
                        _trades_before_sell = len(pf.new_trades)
                        pf.apply_sell_signal(coin, price, fraction,
                                              reason=f"{strat_name} SELL (확신도 {confidence:.2f} -> {fraction*100:.0f}%)")
                        if _is_losing_short_addon and len(pf.new_trades) > _trades_before_sell:
                            _losing_addon_short_krw[_addon_short_key] = (
                                _losing_addon_short_krw.get(_addon_short_key, 0.0)
                                + pf.new_trades[-1].amount_krw
                            )

                key = portfolio_key(strat_name, mode)
                total_value = pf.total_value_krw(prices_krw)
                pnl_pct = pf.pnl_pct(prices_krw)
                # to_doc() 저장 "직전"에 갱신해야 peak_value_krw/max_drawdown_pct가
                # 이번 사이클 값으로 반영된 문서가 저장된다 (analysis_team risk
                # 리포트 2026-11-22_0918 발견점 #4, synthesizer Top3 #2).
                pf.update_drawdown(total_value)
                # 드로다운 경보/현금 고갈 슬롯 집계(아래 1시간 요약 블록)용 스냅샷.
                # DB 쓰기(바로 아래 try 블록) 성공 여부와 무관하게 이미 메모리에
                # 있는 값만 읽는 순수 관측이라 try 밖에서 캡처해도 안전하다
                # (analysis_team risk 리포트 2026-12-02_1818 발견점 #1/#2,
                # 구체적 제안, synthesizer Top3 #1).
                _drawdown_pct_by_key[key] = pf.max_drawdown_pct
                _cash_depleted_count_by_key[key] = sum(
                    1 for _slot in pf.slots.values() if _slot.cash_depleted_warned
                )
                try:
                    # set_portfolio/add_trades/add_snapshot/add_slot_values 4개
                    # 쓰기를 모드 단위로 한 번 더 감싼다. 기존에는 이 중 하나(예:
                    # add_trades)에서만 예외가 나도 그대로 전파되어 바로 아래
                    # 전략 레벨 except로 빠져나갔다 — 이미 실행된 set_portfolio는
                    # 이번 사이클 트랜잭션에 그대로 남아 사이클 끝에 커밋되는
                    # 반면, 뒤이은 add_trades/add_snapshot/add_slot_values는
                    # 호출되지 않아 "포트폴리오 평가금액은 갱신됐는데 그 사이클의
                    # 거래/스냅샷 로그는 없는" 불일치가 남을 뿐 아니라, 같은
                    # 전략의 다른 모드(reset/cumulative)까지 이번 사이클 저장이
                    # 전부 건너뛰어졌다 (analysis_team storage 리포트
                    # 2026-11-23_0219 발견점 #1). 이미 적용된 전략 단위 격리(548행
                    # 근처)와 코인 단위 격리(576행 근처)와 같은 패턴을 모드 단위
                    # 에도 적용했었지만, 이것만으로는 "완전한 원자성"이 아니다 —
                    # 넷 중 하나가 실패해도 그 앞에서 이미 실행된 쓰기는 이번
                    # 사이클의 바깥쪽(storage.connect() with 블록) 트랜잭션에
                    # 그대로 남아 사이클 끝에 커밋된다. SAVEPOINT로 이 4개 쓰기만
                    # 감싸, 실패 시 이 모드의 쓰기만 정확히 롤백하고(그 전/다음
                    # 모드나 전략의 이미 커밋 대기 중인 쓰기는 그대로 유지) 완전한
                    # 모드 단위 원자성을 보장한다 (analysis_team execution 리포트
                    # 2026-11-28_2318 발견점 #1, 구체적 제안 #1).
                    conn.execute("SAVEPOINT mode_write")
                    storage.set_portfolio(conn, key, pf.to_doc(), now)
                    # new_trades_as_dicts()는 [asdict(t) for t in self.new_trades]로 순수
                    # 읽기 연산이라(portfolio.py) 변수로 캐싱해 재사용해도 안전하다 — 이번
                    # 사이클 거래 건수 집계를 위해 한 번만 계산해서 add_trades와 카운터
                    # 양쪽에 쓴다.
                    _trades = pf.new_trades_as_dicts()
                    storage.add_trades(conn, key, _trades)
                    _trades_this_cycle += len(_trades)
                    if _trades:
                        _trades_by_key[key] = _trades_by_key.get(key, 0) + len(_trades)
                    storage.add_snapshot(conn, key, now, total_value, pnl_pct)
                    # 코인별 자금 쏠림(slot) 시계열 — cumulative 모드에서 반복
                    # 손절로 생기는 코인 간 드리프트를 사후 분석할 수 있게 한다.
                    # 이미 계산만 하고 저장은 안 하던 slot_values_krw() 호출을
                    # 추가한 것뿐이라 배분/손절선 등 매매 판단에는 영향 없음
                    # (analysis_team risk 리포트 2026-11-22_1922 발견점 #2,
                    # synthesizer Top3 #3).
                    _slot_values = pf.slot_values_krw(prices_krw)
                    storage.add_slot_values(conn, key, now, _slot_values)
                    # 4개 쓰기가 모두 성공했으니 이 모드의 savepoint를 확정한다.
                    conn.execute("RELEASE mode_write")
                    # 이 모드의 저장이 성공했으니, 혹시 이전에 이 모드(또는 다른
                    # 경로)의 저장 실패로 남아있던 DB 에러 표시가 있다면 지운다
                    # (analysis_team execution 리포트 2026-11-30_0618 발견점 #1,
                    # synthesizer Top3 #1).
                    _clear_db_error()
                    # 코인 쏠림 경고 — 저장 실패와 무관하게 평가할 수 있도록
                    # 별도 try로 감싸, 이 경고 자체의 오류가 위 저장 경로의
                    # except로 잘못 집계되지 않게 한다.
                    try:
                        if total_value > 0:
                            now_mono = time.monotonic()
                            for _coin, _slot_val in _slot_values.items():
                                if _slot_val / total_value < _COIN_CONCENTRATION_WARN_RATIO:
                                    continue
                                _ck = (key, _coin)
                                _last = _warned_coin_concentration.get(_ck)
                                if _last is not None and (now_mono - _last) < _COIN_CONCENTRATION_LOG_INTERVAL_SEC:
                                    continue
                                _warned_coin_concentration[_ck] = now_mono
                                log.warning(
                                    f"[{key}] 코인 쏠림: {_coin}이 포트폴리오 총 평가금액의 "
                                    f"{_slot_val / total_value:.1%}를 차지 (임계값 "
                                    f"{_COIN_CONCENTRATION_WARN_RATIO:.0%}) — 관측용 경고이며 "
                                    f"자동 리밸런싱은 하지 않음"
                                )
                    except Exception as e:
                        log.warning(f"[{key}] 코인 쏠림 경고 계산 중 에러(무시하고 계속 진행): {e}")

                    # 거래 1건 집중도(notional_ratio) 경고 — 코인 쏠림 경고와
                    # 별개로, "이번 거래 자체가 total_value_krw 대비 몇 %였는지"를
                    # 본다. 위 코인 쏠림 경고와 같은 이유로 별도 try로 감싼다.
                    # 매매 판단 로직은 전혀 건드리지 않는 순수 관측 추가다
                    # (analysis_team risk 리포트 2026-12-01_1821 발견점 #1,
                    # 구체적 제안, synthesizer Top3 #3).
                    try:
                        if total_value > 0:
                            now_mono = time.monotonic()
                            for _trade in _trades:
                                _amt = _trade.get("amount_krw")
                                _coin = _trade.get("coin")
                                if not _amt or not _coin:
                                    continue
                                _notional_ratio = _amt / total_value
                                if _notional_ratio < _TRADE_NOTIONAL_WARN_RATIO:
                                    continue
                                _nk = (key, _coin)
                                _last_n = _warned_trade_notional.get(_nk)
                                if _last_n is not None and (now_mono - _last_n) < _TRADE_NOTIONAL_LOG_INTERVAL_SEC:
                                    continue
                                _warned_trade_notional[_nk] = now_mono
                                log.warning(
                                    f"[{key}] 고농도 거래: {_coin} {_trade.get('side')} 거래금액이 "
                                    f"포트폴리오 총 평가금액의 {_notional_ratio:.1%}를 차지 (임계값 "
                                    f"{_TRADE_NOTIONAL_WARN_RATIO:.0%}) — 관측용 경고이며 "
                                    f"자동 리밸런싱/거래 제한은 하지 않음"
                                )
                    except Exception as e:
                        log.warning(f"[{key}] 거래 집중도(notional_ratio) 경고 계산 중 에러(무시하고 계속 진행): {e}")
                except Exception as e:
                    # SAVEPOINT 안에서 실패했으니 이 모드의 4개 쓰기(이미 성공한
                    # 것까지 포함)만 롤백한다. ROLLBACK TO는 savepoint 생성
                    # 이후의 변경만 되돌리고 그 이전에 커밋 대기 중이던 다른
                    # 모드/전략의 쓰기는 건드리지 않는다. savepoint 자체가 아직
                    # 열려 있어야 하므로(이미 RELEASE됐다면 여기로 올 수 없다)
                    # 안전하게 롤백 후 해제한다.
                    try:
                        conn.execute("ROLLBACK TO mode_write")
                        conn.execute("RELEASE mode_write")
                    except Exception as rollback_err:
                        log.exception(f"[{key}] SAVEPOINT 롤백 자체가 실패 — 이번 사이클의 "
                                       f"바깥쪽 트랜잭션 전체가 위험할 수 있음: {rollback_err}")
                        raise
                    log.exception(f"[{key}] 포트폴리오/거래/스냅샷/슬롯값 저장 중 에러 — 이번 "
                                   f"사이클 이 모드의 저장만 건너뜀 (같은 전략의 다른 모드나 "
                                   f"다른 전략의 저장에는 영향 없음, SAVEPOINT로 이 모드의 "
                                   f"쓰기는 전부 롤백됨): {e}")
                    # 지금까지는 이 실패가 run.log에만 남고 대시보드의 DB 에러
                    # 배너에는 반영되지 않아, 실거래 기록 쓰기가 반복 실패해도
                    # 콘솔을 직접 보지 않으면 알 방법이 없었다. set_progress()의
                    # 저장 실패만 배너에 뜨는 역설적 상황을 메운다 (analysis_team
                    # execution 리포트 2026-11-30_0618 발견점 #1, synthesizer
                    # Top3 #1).
                    _record_db_error(f"run_one_cycle({key})", e)
                    continue
        except Exception as e:
            log.exception(f"[{strat_name}] 전략 처리 중 에러, 이번 사이클은 건너뜀 "
                           f"(이미 처리된 다른 전략들의 매매 기록에는 영향 없음): {e}")
            continue

    # try/except로 감싼다 (analysis_team execution 리포트 2026-11-21_2320 제안):
    # 이 호출은 전략 루프 "뒤"에 있어, 전략별 try/except(위 315번째 줄부터)가
    # 이미 각 전략의 매매 기록 commit을 보존해준 뒤에도 여기서 예외가 나면
    # storage.connect()가 그 사이클 전체(이미 처리된 모든 전략의 매매 기록
    # 포함)를 rollback() 해버린다. status 메타는 대시보드 표시용이고 다음
    # 사이클에 다시 갱신되는 멱등적 동작이라, 실패해도 조용히 스킵하는 쪽이
    # 안전하다.
    try:
        storage.set_meta(conn, "status", {"last_run_at": now, "prices_krw": prices_krw, "source": "upbit"})
    except Exception as e:
        log.exception(f"상태 메타(status) 갱신 중 에러, 이번 사이클은 스킵 (다음 사이클에 재시도, "
                       f"이미 처리된 전략들의 매매 기록에는 영향 없음): {e}")
    _trades_breakdown = ", ".join(f"{k}:{v}" for k, v in _trades_by_key.items())
    _trades_suffix = f" ({_trades_breakdown})" if _trades_breakdown else ""
    log.info(f"사이클 완료 @ {now} | 가격 샘플 BTC={prices_krw.get('BTC')} | 거래 {_trades_this_cycle}건{_trades_suffix}")

    # MAX_TRADE_FRACTION 근처 고확신 신호 빈도를 1시간마다 요약 로그로 남기고
    # 집계를 리셋한다(누적이 아니라 "최근 1시간 동안의 비율"을 보기 위함).
    # 전체 BUY/SELL 신호가 0건인 시간대엔 분모가 0이라 바로 스킵한다.
    _now_mono_conf = time.monotonic()
    _last_logged_conf = _confidence_stats["last_logged"]
    if _last_logged_conf is None:
        _confidence_stats["last_logged"] = _now_mono_conf
    elif (_now_mono_conf - _last_logged_conf) >= _CONFIDENCE_STATS_LOG_INTERVAL_SEC:
        _total = _confidence_stats["total"]
        _near_cap = _confidence_stats["near_cap"]
        if _total > 0:
            _near_cap_ratio = _near_cap / _total
            log.info(f"[확신도 분포 관측] 최근 {_CONFIDENCE_STATS_LOG_INTERVAL_SEC // 60}분간 "
                     f"BUY/SELL 신호 {_total}건 중 확신도 {_HIGH_CONFIDENCE_THRESHOLD:.0%} 이상(베팅 "
                     f"비율 {MAX_TRADE_FRACTION:.0%} 근처) {_near_cap}건 "
                     f"({_near_cap_ratio:.1%}) — 관측용 집계, MAX_TRADE_FRACTION 조정 여부는 "
                     f"이 분포를 보고 사람이 판단")
            _near_cap_warn = _near_cap_ratio > _NEAR_CAP_ACTION_RATIO
            if _near_cap_warn:
                log.warning(f"[확신도 분포 관측] 최근 {_CONFIDENCE_STATS_LOG_INTERVAL_SEC // 60}분간 "
                            f"near_cap 비율 {_near_cap_ratio:.1%}이 기준치 {_NEAR_CAP_ACTION_RATIO:.0%}를 "
                            f"초과 — MAX_TRADE_FRACTION({MAX_TRADE_FRACTION:.0%}) 재검토 필요 "
                            f"(값 자체는 자동으로 바꾸지 않음, 사람 판단 필요)")
            # 지금까지는 이 경보가 run.log에만 남아, 콘솔을 계속 보고 있지
            # 않으면 "근접 90% 비율이 몇 주 연속 기준치를 넘는지" 사람이 놓치기
            # 쉬웠다. DB 에러 배너와 같은 패턴으로 meta에 남겨 대시보드가 읽어
            # 보여줄 수 있게 한다 — 베팅 비율 계산 등 매매 판단 로직은 전혀
            # 건드리지 않는 순수 관측/노출용 추가다 (analysis_team risk 리포트
            # 2026-11-29_1818 구체적 제안 #1, synthesizer Top3 #3).
            try:
                storage.set_meta(conn, "confidence_stats", {
                    "window_minutes": _CONFIDENCE_STATS_LOG_INTERVAL_SEC // 60,
                    "total": _total,
                    "near_cap": _near_cap,
                    "near_cap_ratio": _near_cap_ratio,
                    "action_ratio_threshold": _NEAR_CAP_ACTION_RATIO,
                    "max_trade_fraction": MAX_TRADE_FRACTION,
                    "warn": _near_cap_warn,
                    "updated_at": now,
                })
            except Exception as e:
                # 이 메타 저장은 진단/노출용일 뿐이므로 실패해도 매매 사이클을
                # 막지 않는다 — set_progress()와 동일한 원칙.
                log.warning(f"confidence_stats 메타 저장 실패(무시하고 계속 진행): {e}")
        _confidence_stats["total"] = 0
        _confidence_stats["near_cap"] = 0
        _confidence_stats["last_logged"] = _now_mono_conf

    # ma_cross_rsi/macd_momentum 신호 중복도 진단(analysis_team strategy 리포트
    # 2026-12-03_0618 발견점 #1/구체적 제안, synthesizer Top3 #2) — 지난
    # 회차에 추가된 strategies.signal_overlap_stats()가 어디서도 호출되지
    # 않던 공백을 메운다. confidence_stats와 동일하게 1시간 간격으로만
    # 계산해 사이클 지연을 늘리지 않는다. 결과는 로그 + meta에만 남기고,
    # 신호/베팅 로직은 전혀 건드리지 않는다.
    _now_mono_overlap = time.monotonic()
    _last_logged_overlap = _signal_overlap_state["last_logged"]
    if _last_logged_overlap is None:
        _signal_overlap_state["last_logged"] = _now_mono_overlap
    elif (_now_mono_overlap - _last_logged_overlap) >= _SIGNAL_OVERLAP_LOG_INTERVAL_SEC:
        try:
            _params_a = storage.get_params(conn, "ma_cross_rsi") or ALL_STRATEGIES["ma_cross_rsi"].default_params()
            _params_b = storage.get_params(conn, "macd_momentum") or ALL_STRATEGIES["macd_momentum"].default_params()
            _strat_a = ALL_STRATEGIES["ma_cross_rsi"](**_params_a)
            _strat_b = ALL_STRATEGIES["macd_momentum"](**_params_b)
            _min_bars = max(_strat_a.min_bars(), _strat_b.min_bars())
            _overlap_per_coin: dict[str, dict] = {}
            for _coin, _df in candles.items():
                if _df.empty or len(_df) < _min_bars:
                    continue
                _overlap_per_coin[_coin] = signal_overlap_stats(_df, _strat_a, _strat_b)
            if _overlap_per_coin:
                _jaccards = [s["jaccard_active"] for s in _overlap_per_coin.values()]
                _agreements = [s["direction_agreement_given_both_active"] for s in _overlap_per_coin.values()]
                _avg_jaccard = sum(_jaccards) / len(_jaccards)
                _avg_agreement = sum(_agreements) / len(_agreements)
                log.info(f"[신호 중복도 관측] ma_cross_rsi vs macd_momentum 코인 "
                         f"{len(_overlap_per_coin)}개 평균 jaccard_active={_avg_jaccard:.2f}, "
                         f"direction_agreement={_avg_agreement:.2f} (최근 캔들 기준) — 관측용 "
                         f"집계, 전략 통합/축소 여부는 이 수치가 쌓인 뒤 사람이 판단")
                try:
                    storage.set_meta(conn, "signal_overlap_stats", {
                        "window_hours": _SIGNAL_OVERLAP_LOG_INTERVAL_SEC // 3600,
                        "per_coin": _overlap_per_coin,
                        "avg_jaccard_active": _avg_jaccard,
                        "avg_direction_agreement": _avg_agreement,
                        "updated_at": now,
                    })
                except Exception as e:
                    # 메타 저장은 노출용일 뿐이므로 실패해도 매매 사이클을 막지
                    # 않는다 — confidence_stats와 동일한 원칙.
                    log.warning(f"signal_overlap_stats 메타 저장 실패(무시하고 계속 진행): {e}")
        except Exception as e:
            # 진단 계산 자체가 실패해도 매매 사이클에는 영향 없음(순수 관측용).
            log.warning(f"signal_overlap_stats 진단 계산 실패(무시하고 계속 진행, "
                        f"매매 로직에는 영향 없음): {e}")
        _signal_overlap_state["last_logged"] = _now_mono_overlap

    # bollinger_rsi/trend_follow의 BUY/SELL 신호 중 저거래량 구간에서 나온
    # 비율을 1시간마다 요약 — 거래량 필터(HOLD 가드) 도입 여부를 사람이
    # 판단할 근거만 쌓는다 (위 _volume_signal_counts 선언부 주석 참고).
    _last_logged_vol_signal = _volume_signal_stats["last_logged"]
    if _last_logged_vol_signal is None:
        _volume_signal_stats["last_logged"] = _now_mono_conf
    elif (_now_mono_conf - _last_logged_vol_signal) >= _VOLUME_SIGNAL_LOG_INTERVAL_SEC:
        if _volume_signal_counts:
            _vol_total = sum(s["total"] for s in _volume_signal_counts.values())
            _vol_low = sum(s["low_volume"] for s in _volume_signal_counts.values())
            _vol_low_ratio = _vol_low / _vol_total if _vol_total else 0.0
            _vol_breakdown = ", ".join(
                f"{_s}/{_c}:{_v['low_volume']}/{_v['total']}건(저거래량/전체, 평균비율 "
                f"{_v['ratio_sum'] / _v['total']:.2f})"
                for (_s, _c), _v in sorted(_volume_signal_counts.items())
            )
            log.info(f"[저거래량 신호 관측] 최근 {_VOLUME_SIGNAL_LOG_INTERVAL_SEC // 60}분간 "
                     f"bollinger_rsi/trend_follow BUY/SELL 신호 {_vol_total}건 중 저거래량"
                     f"(직전 {_VOLUME_SIGNAL_WINDOW}봉 평균 대비 {_LOW_VOLUME_SIGNAL_RATIO:.0%} "
                     f"미만) 구간 {_vol_low}건({_vol_low_ratio:.1%}) — 전략/코인별: "
                     f"{_vol_breakdown} — 관측용 집계, 거래량 필터 도입 여부는 이 비율이 "
                     f"쌓인 뒤 사람이 판단")
            try:
                storage.set_meta(conn, "volume_signal_stats", {
                    "window_minutes": _VOLUME_SIGNAL_LOG_INTERVAL_SEC // 60,
                    "low_volume_ratio_threshold": _LOW_VOLUME_SIGNAL_RATIO,
                    "window_bars": _VOLUME_SIGNAL_WINDOW,
                    "total": _vol_total,
                    "low_volume": _vol_low,
                    "low_volume_ratio": _vol_low_ratio,
                    "by_strategy_coin": {
                        f"{_s}/{_c}": {
                            "total": _v["total"],
                            "low_volume": _v["low_volume"],
                            "avg_ratio": _v["ratio_sum"] / _v["total"] if _v["total"] else None,
                        }
                        for (_s, _c), _v in _volume_signal_counts.items()
                    },
                    "updated_at": now,
                })
            except Exception as e:
                log.warning(f"volume_signal_stats 메타 저장 실패(무시하고 계속 진행): {e}")
        _volume_signal_counts.clear()
        _volume_signal_stats["last_logged"] = _now_mono_conf

    # 위에서 사이클마다 캡처해둔 전략/모드별 max_drawdown_pct와 "현금 고갈
    # 경고" 슬롯 개수를, confidence_stats와 동일한 1시간 주기로 run.log +
    # meta에 남긴다. 드로다운 임계값은 실제 운영 데이터 없이 정한 보수적
    # 추정치라 추후 손익 분포를 보고 조정이 필요할 수 있다(이 조정 자체는
    # 운영 데이터를 봐야 판단 가능하므로 지금은 값을 건드리지 않는다) —
    # 매매 판단(배분/손절/베팅비율) 로직은 전혀 건드리지 않는 순수 관측용
    # 추가다 (analysis_team risk 리포트 2026-12-02_1818 발견점 #1/#2, 구체적
    # 제안, synthesizer Top3 #1).
    _last_logged_dd = _drawdown_stats["last_logged"]
    if _last_logged_dd is None:
        _drawdown_stats["last_logged"] = _now_mono_conf
    elif (_now_mono_conf - _last_logged_dd) >= _MAX_DRAWDOWN_LOG_INTERVAL_SEC:
        _dd_warn_keys = {
            _k: _v for _k, _v in _drawdown_pct_by_key.items()
            if _v > _MAX_DRAWDOWN_WARN_RATIO * 100
        }
        if _dd_warn_keys:
            _dd_breakdown = ", ".join(f"{_k}:{_v:.1f}%" for _k, _v in sorted(_dd_warn_keys.items()))
            log.warning(f"[드로다운 관측] 최대낙폭이 기준치 {_MAX_DRAWDOWN_WARN_RATIO:.0%}를 초과한 "
                        f"전략/모드: {_dd_breakdown} — 관측용 경고이며 자동 개입(리밸런싱/매매 중단)은 "
                        f"하지 않음, 재검토 필요 여부는 사람이 판단")
            try:
                storage.set_meta(conn, "drawdown_stats", {
                    "warn_ratio_threshold": _MAX_DRAWDOWN_WARN_RATIO,
                    "warn_keys": _dd_warn_keys,
                    "updated_at": now,
                })
            except Exception as e:
                # 이 메타 저장도 confidence_stats와 동일하게 진단/노출용일
                # 뿐이므로 실패해도 매매 사이클을 막지 않는다.
                log.warning(f"drawdown_stats 메타 저장 실패(무시하고 계속 진행): {e}")
        _depleted_total = sum(_cash_depleted_count_by_key.values())
        if _depleted_total > 0:
            _depleted_breakdown = ", ".join(
                f"{_k}:{_n}" for _k, _n in sorted(_cash_depleted_count_by_key.items()) if _n > 0
            )
            log.info(f"[현금 고갈 슬롯 관측] 전략/모드별 cash_depleted_warned 슬롯 수: "
                     f"{_depleted_breakdown} (합계 {_depleted_total}) — 관측용 집계, "
                     f"물타기 하드캡 등 개입 여부는 이 숫자를 보고 사람이 판단")
        _drawdown_stats["last_logged"] = _now_mono_conf

    # 코인별 손절/강제청산 발생 횟수를 1시간마다 run.log에도 같이 남긴다 —
    # 코인 균등 배분(1/6)이 "손절 발동 빈도"까지 균등하다는 뜻은 아니라서,
    # 변동성이 큰 코인에 쏠려 있는지 코드를 직접 열어보지 않고도 확인할 수
    # 있게 한다. 이미 dashboard.py가 쓰는 조회 함수를 그대로 재사용하는
    # 순수 관측용 추가라 매매/손절 로직에는 영향 없다 (analysis_team risk
    # 리포트 2026-11-29_0117 발견점 #3, synthesizer 2순위).
    _last_logged_sl = _stop_loss_dist_stats["last_logged"]
    if _last_logged_sl is None:
        _stop_loss_dist_stats["last_logged"] = _now_mono_conf
    elif (_now_mono_conf - _last_logged_sl) >= _STOP_LOSS_DIST_LOG_INTERVAL_SEC:
        try:
            _sl_counts = storage.stop_loss_counts_by_coin(conn, lookback_days=90)
        except Exception:
            log.warning("코인별 손절 횟수 집계 조회 실패(무시하고 계속 진행)", exc_info=True)
            _sl_counts = []
        if _sl_counts:
            _sl_breakdown = ", ".join(
                f"{r['coin']}:손절{r['stop_loss_count']}/강제청산{r['liquidation_count']}"
                for r in _sl_counts
            )
            log.info(f"[코인별 손절 분포 관측] 최근 90일 {_sl_breakdown} — 관측용 집계, "
                     f"코인별 손절선/배분 조정 여부는 이 분포를 보고 사람이 판단")
        _stop_loss_dist_stats["last_logged"] = _now_mono_conf

    # 같은 전략에서 같은 분에 2개 이상 코인이 동시에 손절/강제청산된 사례
    # (시장 전체 급락 신호)도 1시간마다 run.log에 같이 남긴다 — 이미
    # dashboard.py가 쓰는 storage.simultaneous_stop_events()를 그대로
    # 재사용하는 순수 관측용 추가라 매매/손절 로직에는 영향 없다
    # (analysis_team risk 리포트 2026-12-01_0023 발견점 #1, 구체적 제안,
    # synthesizer Top3 #2).
    _last_logged_sim = _simultaneous_stop_stats["last_logged"]
    if _last_logged_sim is None:
        _simultaneous_stop_stats["last_logged"] = _now_mono_conf
    elif (_now_mono_conf - _last_logged_sim) >= _SIMULTANEOUS_STOP_LOG_INTERVAL_SEC:
        try:
            _sim_events = storage.simultaneous_stop_events(conn, lookback_days=1)
        except Exception:
            log.warning("동시 손절 관측 조회 실패(무시하고 계속 진행)", exc_info=True)
            _sim_events = []
        for _ev in _sim_events:
            log.warning(
                f"[동시 손절 관측] 최근 1일 {_ev['strategy']}:{_ev['minute']}에 "
                f"{_ev['coin_count']}개 코인({_ev['coins']}) 동시 손절/강제청산"
            )
        _simultaneous_stop_stats["last_logged"] = _now_mono_conf

    # 이미 미실현 손실 중인 포지션에 BUY 신호로 추가매수(물타기)가 얼마나
    # 자주 발생하는지를 1시간마다 run.log + meta로 남기고 집계를 리셋한다
    # — buy()/apply_buy_signal() 자체는 건드리지 않는 순수 관측이다
    # (analysis_team risk 리포트 2026-11-30_1218 발견점 #1, 구체적 제안,
    # synthesizer Top3 #2).
    _last_logged_addon = _losing_addon_buy_stats["last_logged"]
    if _last_logged_addon is None:
        _losing_addon_buy_stats["last_logged"] = _now_mono_conf
    elif (_now_mono_conf - _last_logged_addon) >= _LOSING_ADDON_BUY_LOG_INTERVAL_SEC:
        if _losing_addon_buy_counts:
            # 건수(_losing_addon_buy_counts)는 "같은 드로다운 중 추가매수가
            # 반복되는지"는 보여주지만, qty가 계속 늘어 손절 시점의 손실
            # "금액"이 커지는 효과는 건수만으로 알 수 없다 — 금액 합계
            # (_losing_addon_buy_krw)를 나란히 노출한다. 건수 집계에 있던
            # 전략/코인 키가 금액 집계에 없을 수 있어(예: buy()가 현금 고갈로
            # 스킵된 경우) .get(..., 0.0)으로 방어한다 (analysis_team risk
            # 리포트 2026-12-01_1821 발견점 #2, 구체적 제안, synthesizer
            # Top3 #3).
            # 키가 (strat_name, coin)에서 (portfolio_key(strat_name, mode), coin)
            # 으로 바뀌었으므로(위 _losing_addon_buy_counts 선언부 주석), 표시
            # 라벨만 "전략/코인" -> "전략__모드/코인"으로 맞춘다.
            _addon_breakdown = ", ".join(
                f"{_s}/{_c}:{_n}건/{_losing_addon_buy_krw.get((_s, _c), 0.0):,.0f}원"
                for (_s, _c), _n in sorted(_losing_addon_buy_counts.items())
            )
            _addon_total = sum(_losing_addon_buy_counts.values())
            _addon_total_krw = sum(_losing_addon_buy_krw.values())
            log.info(f"[손실 중 추가매수 관측] 최근 "
                     f"{_LOSING_ADDON_BUY_LOG_INTERVAL_SEC // 60}분간 "
                     f"최초 진입가보다 낮은 가격에서 추가매수(BUY) 적용 "
                     f"{_addon_total}건/{_addon_total_krw:,.0f}원 "
                     f"(전략__모드/코인별: {_addon_breakdown}) — 관측용 집계, "
                     f"하드 가드 도입 여부는 이 숫자를 보고 사람이 판단")
            # cumulative 모드는 반복 손절/수익으로 슬롯 자본이 시간에 따라
            # 불어나거나 줄어들 수 있어, 같은 원 단위 금액도 시점에 따라
            # 포트폴리오에서 차지하는 비중이 달라진다 — 절대 금액
            # (by_strategy_coin_krw)만으로는 추세 비교가 왜곡될 수 있어, 누적
            # 투입액을 그 전략/코인에서 가장 최근에 관측된 total_value_krw로
            # 나눈 비율도 나란히 남긴다. total_value가 0인 경우(해당 전략/코인
            # 조합에서 아직 total_value를 한 번도 관측하지 못했거나 포트폴리오
            # 전액 손실)는 notional_ratio(위 1199행 근처)와 동일한 패턴으로
            # 0 나누기를 방지해 건너뛴다 (analysis_team risk 리포트
            # 2026-12-02_1218 발견점 #5, 구체적 제안, synthesizer Top3 #3).
            _addon_ratio_by_key = {}
            for _k, _krw in _losing_addon_buy_krw.items():
                _tv = _losing_addon_buy_last_total_value.get(_k, 0.0)
                if _tv > 0:
                    _addon_ratio_by_key[_k] = _krw / _tv
            try:
                storage.set_meta(conn, "losing_addon_buy_stats", {
                    "window_minutes": _LOSING_ADDON_BUY_LOG_INTERVAL_SEC // 60,
                    "total": _addon_total,
                    "total_krw": _addon_total_krw,
                    "by_strategy_coin": {
                        f"{_s}/{_c}": _n
                        for (_s, _c), _n in _losing_addon_buy_counts.items()
                    },
                    "by_strategy_coin_krw": {
                        f"{_s}/{_c}": _krw
                        for (_s, _c), _krw in _losing_addon_buy_krw.items()
                    },
                    "by_strategy_coin_ratio": {
                        f"{_s}/{_c}": _ratio
                        for (_s, _c), _ratio in _addon_ratio_by_key.items()
                    },
                    "updated_at": now,
                })
            except Exception as e:
                # 이 메타 저장도 진단/노출용일 뿐이므로 실패해도 매매 사이클을
                # 막지 않는다 — set_progress()와 동일한 원칙.
                log.warning(f"losing_addon_buy_stats 메타 저장 실패(무시하고 계속 진행): {e}")
        _losing_addon_buy_counts.clear()
        _losing_addon_buy_krw.clear()
        _losing_addon_buy_last_total_value.clear()
        _losing_addon_buy_stats["last_logged"] = _now_mono_conf

    # 숏 쪽 "물타기" 관측 — 롱(_losing_addon_buy_*)과 동일한 1시간 주기
    # 요약/리셋 패턴이다. 롱 집계와 같은 _losing_addon_buy_stats["last_logged"]를
    # 공유해 두 요약이 항상 같은 주기로 같이 찍히게 한다 (analysis_team risk
    # 리포트 2026-12-03_0018 발견점 #1, 구체적 제안, synthesizer Top3 #2).
    if (_last_logged_addon is None) or (_now_mono_conf - _last_logged_addon) >= _LOSING_ADDON_BUY_LOG_INTERVAL_SEC:
        if _losing_addon_short_counts:
            _addon_short_breakdown = ", ".join(
                f"{_s}/{_c}:{_n}건/{_losing_addon_short_krw.get((_s, _c), 0.0):,.0f}원"
                for (_s, _c), _n in sorted(_losing_addon_short_counts.items())
            )
            _addon_short_total = sum(_losing_addon_short_counts.values())
            _addon_short_total_krw = sum(_losing_addon_short_krw.values())
            log.info(f"[손실 중 추가매도(숏) 관측] 최근 "
                     f"{_LOSING_ADDON_BUY_LOG_INTERVAL_SEC // 60}분간 "
                     f"최초 숏 진입가보다 높은 가격에서 추가매도(SELL) 적용 "
                     f"{_addon_short_total}건/{_addon_short_total_krw:,.0f}원 "
                     f"(전략__모드/코인별: {_addon_short_breakdown}) — 관측용 집계, "
                     f"하드 가드 도입 여부는 이 숫자를 보고 사람이 판단")
            try:
                storage.set_meta(conn, "losing_addon_short_stats", {
                    "window_minutes": _LOSING_ADDON_BUY_LOG_INTERVAL_SEC // 60,
                    "total": _addon_short_total,
                    "total_krw": _addon_short_total_krw,
                    "by_strategy_coin": {
                        f"{_s}/{_c}": _n
                        for (_s, _c), _n in _losing_addon_short_counts.items()
                    },
                    "by_strategy_coin_krw": {
                        f"{_s}/{_c}": _krw
                        for (_s, _c), _krw in _losing_addon_short_krw.items()
                    },
                    "updated_at": now,
                })
            except Exception as e:
                # 이 메타 저장도 진단/노출용일 뿐이므로 실패해도 매매 사이클을
                # 막지 않는다 — set_progress()와 동일한 원칙.
                log.warning(f"losing_addon_short_stats 메타 저장 실패(무시하고 계속 진행): {e}")
        _losing_addon_short_counts.clear()
        _losing_addon_short_krw.clear()

    # 전략별 reset 윈도 시작 시각 차이를 1시간마다 관측 — 강제 동기화는
    # 하지 않고(_record_reset_started() docstring 참고) 가시성만 추가한다.
    _last_logged_reset_window = _reset_window_stats["last_logged"]
    if _last_logged_reset_window is None:
        _reset_window_stats["last_logged"] = _now_mono_conf
    elif (_now_mono_conf - _last_logged_reset_window) >= _RESET_WINDOW_LOG_INTERVAL_SEC:
        _reset_started_at_by_strategy: dict[str, datetime] = {}
        for _strat in STRATEGY_NAMES:
            try:
                _meta = storage.get_meta(conn, f"reset_started_at:{_strat}")
            except Exception:
                _meta = None
            if _meta and _meta.get("started_at"):
                try:
                    _reset_started_at_by_strategy[_strat] = datetime.fromisoformat(_meta["started_at"])
                except (TypeError, ValueError):
                    pass
        if len(_reset_started_at_by_strategy) >= 2:
            _earliest_strat = min(_reset_started_at_by_strategy, key=_reset_started_at_by_strategy.get)
            _latest_strat = max(_reset_started_at_by_strategy, key=_reset_started_at_by_strategy.get)
            _gap_sec = (
                _reset_started_at_by_strategy[_latest_strat] - _reset_started_at_by_strategy[_earliest_strat]
            ).total_seconds()
            if _gap_sec >= _RESET_WINDOW_WARN_GAP_SEC:
                log.warning(
                    f"[reset 윈도 동기화 관측] 전략별 reset 포트폴리오 시작 시각이 "
                    f"최대 {_gap_sec / 3600:.1f}시간 어긋나 있음 (가장 이른 전략 "
                    f"{_earliest_strat}, 가장 늦은 전략 {_latest_strat}) — reset "
                    f"포트폴리오끼리의 단기 성과 비교가 동일 기간 비교가 아닐 수 "
                    f"있음, 강제 동기화 여부는 사람이 판단"
                )
            try:
                storage.set_meta(conn, "reset_window_sync_stats", {
                    "started_at_by_strategy": {
                        _s: _dt.isoformat() for _s, _dt in _reset_started_at_by_strategy.items()
                    },
                    "max_gap_hours": _gap_sec / 3600,
                    "warn_threshold_hours": _RESET_WINDOW_WARN_GAP_SEC / 3600,
                    "updated_at": now,
                })
            except Exception as e:
                log.warning(f"reset_window_sync_stats 메타 저장 실패(무시하고 계속 진행): {e}")
        _reset_window_stats["last_logged"] = _now_mono_conf

    # 정상 완료 시 progress.stage를 "cycle_running"에 멈춰두지 않고 "idle"로
    # 되돌린다 — 그동안은 다음 사이클 시작(위 379행 "collecting")까지 약 55초+
    # 동안 대시보드가 실제로는 대기 중인데도 "신호 계산/매매 중"으로 표시됐다
    # (analysis_team execution 리포트 2026-11-22_1518 발견점 #2).
    set_progress("idle", "대기 중")
    return _fetch_elapsed


# retrain_lstm()이 코인별 학습을 순차 진행하는 동안(여러 코인이 같은 날
# force_full로 겹치면 data_fetcher.py의 공유 rate limiter 때문에 최대 7~8분까지
# 늘어날 수 있음) main()의 while 루프가 retrain_lstm() 호출 동안 멈춰 있어
# run_one_cycle() 자체가 돌지 않고, 그 안의 손절/강제청산 체크도 그 구간
# 내내 완전히 정지한다 — 포지션이 손절선을 크게 넘겨도 재학습이 끝날 때까지
# 방치되는 구조적 안전장치 공백이었다 (analysis_team execution 리포트
# 2026-11-29_1221 발견점 #1, synthesizer Top3 #1). 재학습 자체를 별도
# 스레드로 분리하는 근본적 해법은 모델 파일을 신호 계산과 동시에 읽고/쓰는
# 새로운 동시성 버그를 들일 위험이 있어(같은 리포트의 리스크/트레이드오프
# 항목), 1차 대응으로는 코인 하나의 학습이 끝날 때마다 현재가만 가볍게
# 재조회해(캔들 200개를 다시 받는 fetch_all_latest_candles가 아니라 ticker API
# 하나만 호출하는 data_fetcher.fetch_all_latest_prices) 이미 열려 있는
# 포지션의 손절/강제청산만 확인하는 축소판 체크를 끼워넣는다. 신호
# 계산(BUY/SELL, 추가매수 등)은 전혀 하지 않으므로 매매 판단 로직 자체는
# 건드리지 않고, 재학습 중에도 최소 코인 수만큼(최대 6회) 손절 체크 기회가
# 생긴다. 이 함수 자체의 모든 예외(현재가 조회 실패, DB 연결 실패 등)는
# 삼켜서 재학습 진행을 절대 막지 않는다.
#
# 위 "코인 하나의 학습이 끝날 때마다"만으로는 재학습 중 실제로 가장 긴
# 공백 구간을 덮지 못한다 — retrain_lstm()은 코인별 학습 루프에 들어가기
# 전에 data_fetcher.fetch_all_minute_history()로 90일치 데이터를 통째로
# 먼저 수집하며, 이 단계가 force_full이 여러 코인에 겹치면 공유 rate
# limiter 때문에 최대 7~8분까지 걸릴 수 있다(위 함수 docstring, 같은 파일
# 참고). 그동안은 이 가드가 단 한 번도 호출되지 않아, 정작 재학습 전체에서
# 가장 오래 멈추는 구간이 보호 대상에서 빠져 있었다 (analysis_team
# execution 리포트 2026-11-30_1821 발견점 #1, synthesizer Top3 #1).
# fetch_all_minute_history()의 on_progress 콜백(코인마다 페이지 10개,
# 약 1~2초 간격으로 반복 호출됨)에서 이 가드를 매번 돌리면 ticker
# 재조회(네트워크)와 DB 조회가 과도히 잦아지므로, 최소 이 간격(초)을 두고
# 쓰로틀한다 — synthesizer가 지적한 "가드 호출은 가볍게 유지"라는 트레이드
# 오프를 따른 값이며, 정밀한 실시간성보다 "수 분간 완전히 무방비 상태"를
# 없애는 데 목적이 있다.
_FETCH_PHASE_GUARD_INTERVAL_SEC = 120

# 데이터 수집 단계뿐 아니라 "코인 하나의 fitting(epoch 루프)" 구간에도 같은
# 공백이 있다 — _on_epoch 콜백은 set_progress만 호출하고 가드를 부르지
# 않아서, 한 코인의 학습(8 epoch)이 평소보다 오래 걸리면(CPU 폴백, 메모리
# 스왑 등) 그 구간 동안은 위 fetch 단계 쓰로틀도, 코인 완료 후 체크(아래
# retrain_lstm() 본문의 _retrain_stop_loss_guard() 호출)도 적용되지 않는다
# (analysis_team execution 리포트 2026-12-01_1217 발견점 #1, synthesizer
# Top3 #1). fetch 단계와 동일하게 "가드 호출은 가볍게 유지"라는 설계를
# 따르되, 보통 epoch 하나보다는 짧게 돌 수 있도록 fetch 단계보다 약간
# 촘촘한 간격을 쓴다.
_EPOCH_PHASE_GUARD_INTERVAL_SEC = 90


def _retrain_stop_loss_guard() -> int:
    """재학습 코인별 학습 루프 중간에 호출하는 축소판 손절/강제청산 체크.
    run_one_cycle()의 신호 계산/거래 집계 등은 전혀 하지 않고, 모든 전략x모드
    포트폴리오에 대해 지금 들고 있는 포지션의 손절선 이탈 여부만 본다.

    반환값은 이번 호출에서 실제로 손절/강제청산이 발동한 (전략, 모드, 코인)
    건수다 — retrain_lstm()이 재학습 세션 전체에 걸쳐 이 값을 누적해, "재학습
    중 신호 계산이 멈춰 있는 동안 실제로 손절가드가 몇 번 발동했는지"를
    운영 로그로 남길 수 있게 한다 (analysis_team execution 리포트
    2026-12-02_1218 구체적 제안, synthesizer Top3 #2). 신호 계산/거래 집계
    로직은 전혀 건드리지 않는 순수 관측 추가라 기존 호출부(아래
    retrain_lstm() 3곳)는 반환값을 무시해도(옛 None 반환과 동일하게
    취급) 동작에 영향이 없다."""
    triggered_count = 0
    try:
        # 기본 timeout/retries(10/3) 대신 완화된 값을 준다 — 이 가드는 "보조적
        # 선택적 체크"라 일시적 네트워크 지연에 조금 더 취약해져 "이번엔 체크
        # 못 함"으로 넘어가는 횟수가 늘 수 있지만, 매매 판단 로직 자체에는
        # 영향이 없다(analysis_team execution 리포트 2026-11-29_1818
        # 리스크/트레이드오프). fetch_all_latest_prices()가 내부적으로
        # ThreadPoolExecutor로 6코인을 동시 호출하도록 바뀌어 순차 누적 지연도
        # 함께 제거된다.
        prices_krw = data_fetcher.fetch_all_latest_prices(timeout=5, retries=2)
    except Exception as e:
        log.warning(f"[재학습 중 손절가드] 현재가 재조회 실패(무시하고 재학습 계속): {e}")
        _record_db_error("retrain_stop_loss_guard.fetch_prices", e)
        return triggered_count
    if not prices_krw:
        return triggered_count  # 전 코인 현재가 조회 실패 — data_fetcher가 이미 코인별로 로그를 남김
    now = datetime.now(timezone.utc).isoformat()
    try:
        with storage.connect() as conn:
            for strat_name in STRATEGY_NAMES:
                for mode in PORTFOLIO_MODES:
                    key = portfolio_key(strat_name, mode)
                    try:
                        doc = storage.get_portfolio(conn, key)
                        if not doc:
                            continue
                        pf = Portfolio.from_doc(doc)
                        triggered = False
                        for coin, price in prices_krw.items():
                            if coin not in pf.slots:
                                continue
                            stop_reason = pf.check_stop_loss_and_liquidation(coin, price)
                            if stop_reason:
                                triggered = True
                                triggered_count += 1
                                log.warning(f"[재학습 중 손절가드/{key}] {stop_reason}")
                        if triggered:
                            storage.set_portfolio(conn, key, pf.to_doc(), now)
                            _trades = pf.new_trades_as_dicts()
                            if _trades:
                                storage.add_trades(conn, key, _trades)
                    except Exception as e:
                        log.exception(f"[재학습 중 손절가드/{key}] 처리 중 에러(이 포트폴리오만 "
                                       f"건너뜀, 재학습 자체는 계속): {e}")
                        _record_db_error(f"retrain_stop_loss_guard({key})", e)
    except Exception as e:
        log.warning(f"[재학습 중 손절가드] DB 연결 실패(무시하고 재학습 계속): {e}")
        _record_db_error("retrain_stop_loss_guard.connect", e)
    return triggered_count


def retrain_lstm() -> bool:
    """LSTM 재학습 1회 실행.

    주의: 커넥션을 파라미터로 받지 않는다. 데이터 수집(네트워크 I/O, 수십초~분)과
    학습(8 epoch, 수분)은 DB를 전혀 건드리지 않고 돌고, 결과를 실제로 저장해야
    하는 짧은 순간에만 그때그때 storage.connect()를 연다. 예전에는 이 함수
    전체가 하나의 커넥션을 받아서 처음부터 끝까지 들고 있었는데, 그러면 이
    함수가 도는 몇 분 내내 DB 쓰기 잠금이 풀리지 않아 main_loop 사이클이나
    retrain_now.py를 동시에 돌리면 "database is locked"가 났다."""
    log.info(f"LSTM 재학습 시작 (최근 {HISTORY_DAYS_FOR_TRAIN}일 1분봉)...")
    results = []
    # 이 함수 호출 시점을 기준점으로 삼아, 데이터 수집 단계 동안 손절가드를
    # 마지막으로 돌린 시각을 추적한다(_FETCH_PHASE_GUARD_INTERVAL_SEC 설명
    # 참고). retrain_lstm() 호출마다 새로 초기화되므로 이전 슬롯의 값이
    # 남아 있을 걱정은 없다.
    _last_fetch_guard_check = time.monotonic()
    # 이번 재학습 세션(호출 1회) 동안 _retrain_stop_loss_guard()가 실제로
    # 손절/강제청산을 발동시킨 누적 건수. 신호 계산(BUY/SELL)이 재학습 내내
    # 멈춰 있는 구조적 공백(위 1417행 근처 설명)이 실제로 얼마나 위험한지
    # 판단할 운영 데이터가 지금까지 없었는데, 가드 자체는 이미 세 지점(fetch
    # 단계/epoch 단계/코인 완료 시점)에서 호출되고 있었으니 그 반환값만
    # 모아서 세션 종료 로그에 남긴다 — 신호 계산/거래 집계 로직은 전혀
    # 건드리지 않는 순수 관측 추가다 (analysis_team execution 리포트
    # 2026-12-02_1218 구체적 제안, synthesizer Top3 #2).
    _retrain_guard_trigger_count = 0
    # 재학습 시작 직후~데이터 수집 첫 진행 콜백(_FETCH_PHASE_GUARD_INTERVAL_SEC,
    # 120초) 사이에는 아직 어떤 가드 호출도 발동한 적이 없어 손절/강제청산이
    # 무방비인 구간이 남아 있었다 — 재학습 자체가 90일 데이터 재수집으로 몇 분
    # 이상 걸릴 수 있고, 그 시작부에서 바로 120초가 지나야 첫 가드가 돈다
    # (analysis_team execution 리포트 2026-12-03_1218 구체적 제안 #1,
    # synthesizer Top3 #1). 신호 계산/거래 집계 로직은 전혀 건드리지 않고
    # 재학습 시작 시점에 한 번 더 호출해 이 공백만 메운다.
    _retrain_guard_trigger_count += _retrain_stop_loss_guard()

    # data_fetcher.fetch_all_minute_history()는 더 이상 on_progress 호출
    # 자체를 print_lock으로 직렬화해주지 않는다 — print_lock은 로그 출력
    # 순서 보장용으로만 남기고, 가드 I/O(네트워크 조회 + DB 읽기/쓰기, 수
    # 초~10여 초)가 걸릴 수 있는 on_progress 호출은 그 밖으로 뺐다. 다른
    # 코인 스레드의 순수 로깅이 그동안 지연되는 문제를 없애기 위해서다
    # (analysis_team execution 리포트 2026-12-03_1824 발견점 #1, 구체적
    # 제안, synthesizer Top3 #3). 따라서 여러 코인 스레드가 동시에
    # _on_fetch_progress를 호출할 수 있게 됐고, 아래 nonlocal 변수
    # (_last_fetch_guard_check/_retrain_guard_trigger_count)를 보호하려면
    # 전용 락이 필요하다 — "임계값 체크 + 가드 호출" 구간만 이 락으로
    # 감싸 직렬화한다(가드 자체의 내부 DB/네트워크 처리는 원래도 안전).
    _fetch_guard_lock = threading.Lock()

    def _on_fetch_progress(coin, i, total):
        set_progress("training", f"{coin} 데이터 수집 중... ({i}/{total})",
                     current_coin=coin, coin_index=i, coin_total=total, train_step="fetching")
        nonlocal _last_fetch_guard_check, _retrain_guard_trigger_count
        with _fetch_guard_lock:
            _now_mono_fetch = time.monotonic()
            if _now_mono_fetch - _last_fetch_guard_check >= _FETCH_PHASE_GUARD_INTERVAL_SEC:
                _last_fetch_guard_check = _now_mono_fetch
                _retrain_guard_trigger_count += _retrain_stop_loss_guard()

    # fetch 단계와 train 단계 소요시간을 각각 남긴다. 기존에는 호출부(main()의
    # retrain_lstm() 주변)에서 전체 묶음 소요시간만 로그로 남겨, "사이클이 느려진
    # 게 90일치 재수집 쪽인지 학습 자체인지" 구분할 수 없었다 (analysis_team
    # execution 리포트 2026-11-22_0417 구체적 제안 #3).
    _fetch_started = time.monotonic()
    # on_retry_wait=_touch_heartbeat: 페이지 재시도 대기(최악 약 150초) 중에도
    # 하트비트를 갱신해, 워치독이 "정상적으로 Upbit 레이트리밋에 순응해 기다리는
    # 중"을 "멈춤"으로 오판해 불필요하게 재시작하는 상황을 줄인다. _touch_heartbeat()는
    # 이미 스레드ID를 파일명에 포함해 여러 코인 스레드에서 동시에 불려도 안전하므로
    # (위 _touch_heartbeat() docstring 참고) on_progress처럼 별도 락으로 감쌀 필요가
    # 없다 — 신호 계산/거래 로직은 전혀 건드리지 않는 순수 관측/안정성 보강이다
    # (analysis_team execution 리포트 2026-12-02_1818 발견점 #1, 구체적 제안,
    # synthesizer Top3 #2).
    history = data_fetcher.fetch_all_minute_history(days=HISTORY_DAYS_FOR_TRAIN, on_progress=_on_fetch_progress,
                                                     on_retry_wait=_touch_heartbeat)
    log.info(f"LSTM 재학습: 데이터 수집 {len(history)}개 코인, {time.monotonic() - _fetch_started:.1f}초")
    # history에서 완전히 빠진 코인(네트워크+캐시 수집 모두 실패)을 코인명까지
    # 명시해서 남긴다. 그 전에는 "6개 중 5개" 식 숫자만 로그에 남아, 어떤
    # 코인이 이번 재학습에서 조용히 빠졌는지 run.log만 보고는 바로 알 수 없고
    # run_one_cycle()의 missing_coins 패턴과 달리 사람이 COINS와 직접 대조해야
    # 했다 (analysis_team execution 리포트 2026-11-29_0418 발견점 #2).
    missing = sorted(set(COINS) - set(history.keys()))
    if missing:
        log.warning(f"재학습: {missing} 코인은 이번 슬롯 데이터 수집 자체가 실패해 학습 대상에서 빠짐")

    _train_started = time.monotonic()
    # fetch 단계의 _last_fetch_guard_check와 동일한 패턴 — 코인별 fitting
    # 구간 동안 손절가드를 마지막으로 돌린 시각을 추적한다. retrain_lstm()
    # 호출마다(이 for 루프 진입 직전) 새로 초기화되므로 이전 슬롯 값이 남을
    # 걱정은 없다.
    _last_epoch_guard_check = time.monotonic()
    for i, (coin, df) in enumerate(history.items(), start=1):
        set_progress("training", f"{coin} 모델 학습 중... ({i}/{len(history)})",
                     current_coin=coin, coin_index=i, coin_total=len(history), train_step="fitting")

        def _on_epoch(_coin, epoch_idx, total_epochs, _i=i):
            set_progress("training", f"{_coin} 모델 학습 중... epoch {epoch_idx}/{total_epochs}",
                         current_coin=_coin, coin_index=_i, coin_total=len(history), train_step="fitting")
            # _on_fetch_progress와 동일한 이유로, fitting(8 epoch) 구간
            # 동안에도 손절가드가 공백 없이 돌도록 쓰로틀 호출한다 (위
            # _EPOCH_PHASE_GUARD_INTERVAL_SEC 설명 참고).
            nonlocal _last_epoch_guard_check, _retrain_guard_trigger_count
            _now_mono_epoch = time.monotonic()
            if _now_mono_epoch - _last_epoch_guard_check >= _EPOCH_PHASE_GUARD_INTERVAL_SEC:
                _last_epoch_guard_check = _now_mono_epoch
                _retrain_guard_trigger_count += _retrain_stop_loss_guard()

        try:
            chain_length = lstm_model.get_finetune_chain_length(coin)
            force_full_retrain = chain_length >= FINETUNE_CHAIN_LENGTH_RESET_THRESHOLD
            if force_full_retrain:
                log.info(f"[retrain/{coin}] finetune_chain_length={chain_length} >= "
                         f"{FINETUNE_CHAIN_LENGTH_RESET_THRESHOLD} — 이번 슬롯은 전체 재학습"
                         f"(finetune=False)으로 전환해 가중치 고착을 방지합니다.")
            r = lstm_model.train_model(coin, df, epochs=8, history_days=HISTORY_DAYS_FOR_TRAIN,
                                        on_epoch=_on_epoch, finetune=not force_full_retrain)
        except Exception as e:
            # 한 코인 학습 실패가 이번 슬롯 전체(retrain_lstm() 전체 예외 전파 ->
            # last_retrain_at 미갱신 -> 다음 사이클에 90일 데이터 재수집+전체 재학습
            # 반복)로 번지지 않도록 코인 단위로 격리한다. run_one_cycle()의
            # 전략/코인 단위 예외 격리(analysis_team 리포트 2026-11-16_1422)와 동일한 패턴.
            # 로그 자체는 run_one_cycle()의 _warned_repeated_exception과 동일한
            # "일정 시간마다 1회만 전체 트레이스" 패턴을 재사용한다 — 이전에는
            # 이 블록만 쓰로틀이 없어, 같은 코인이 여러 슬롯(수개월) 연속 실패하면
            # 전체 스택트레이스가 매 슬롯 중복 적재됐다 (analysis_team execution
            # 리포트 2026-11-23_0418 발견점 #2, synthesizer Top3 #2).
            repeat_key = (coin, type(e).__name__)
            last_logged = _warned_retrain_exception.get(repeat_key)
            now_mono = time.monotonic()
            if last_logged is None or (now_mono - last_logged) >= _RETRAIN_EXCEPTION_LOG_INTERVAL_SEC:
                log.exception(f"[retrain/{coin}] 학습 중 에러, 이 코인만 이번 슬롯 건너뜀: {e}")
                _warned_retrain_exception[repeat_key] = now_mono
            else:
                log.warning(f"[retrain/{coin}] 학습 중 에러 반복 중 (같은 종류 "
                             f"{_RETRAIN_EXCEPTION_LOG_INTERVAL_SEC}초 내 전체 트레이스는 "
                             f"이미 남겼음, 이 코인만 이번 슬롯 건너뜀): {type(e).__name__}: {e}")
            r = {
                "coin": coin,
                "trained": False,
                "finetuned": False,
                "reason": f"exception: {e}",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        results.append(r)
        log.info(f"  {r}")
        # 이 코인 학습이 막 끝난 시점에 전체 포트폴리오의 손절/강제청산만
        # 가볍게 재확인한다 (위 _retrain_stop_loss_guard 설명 참고) — 재학습
        # 나머지 코인 처리는 이 호출과 무관하게 계속된다.
        _retrain_guard_trigger_count += _retrain_stop_loss_guard()
        # 학습할 때마다 누적 기록 (덮어쓰지 않음) — 대시보드에서 정확도 추이를 보기 위함
        # 이 코인 학습이 막 끝난 짧은 순간에만 connect해서 바로 commit+close.
        # add_model_training() 저장 자체에도 try/except를 둔다 — 코인별 학습(위
        # try/except)과 달리 이 블록은 예외 보호가 없어서, 일시적 DB 오류
        # (예: database is locked) 하나가 이 for 루프 밖으로 전파되면 (a) 아직
        # 처리 못한 나머지 코인은 이번 슬롯 학습 자체가 누락되고, (b) 이미 학습까지
        # 끝낸 앞선 코인들도 아래 any_trained 판정에 도달하지 못해 last_lstm_train이
        # 갱신되지 않아 다음 사이클(1분 후)에 전체 코인 재학습이 중복된다
        # (analysis_team execution 리포트 2026-11-23_0117 발견점 #1).
        try:
            with storage.connect() as conn:
                storage.add_model_training(conn, {
                    "coin": coin,
                    "timestamp": r.get("timestamp", datetime.now(timezone.utc).isoformat()),
                    "model_type": (
                        ("lstm_finetune" if r.get("finetuned") else "lstm_initial")
                        if r.get("trained") else "lstm_failed"
                    ),
                    "feature_cols": lstm_model.FEATURE_COLS,
                    "seq_len": r.get("seq_len", lstm_model.SEQ_LEN),
                    "history_days": HISTORY_DAYS_FOR_TRAIN,
                    "data_start": r.get("data_start"),
                    "data_end": r.get("data_end"),
                    "n_samples": r.get("n_samples"),
                    "n_train": r.get("n_train"),
                    "n_val": r.get("n_val"),
                    "val_accuracy": r.get("val_accuracy"),
                    "epochs": r.get("epochs"),
                    "trained": r.get("trained", False),
                    "reason": r.get("reason", ""),
                })
        except Exception as e:
            # 모델 가중치는 이미 저장됐을 수 있음(lstm_model.train_model 내부에서
            # 별도로 저장) — 여기서 잡는 예외는 "학습 기록(DB row)" 저장 실패일 뿐이다.
            log.exception(f"[retrain/{coin}] 학습 기록 저장 실패, 이 코인만 이번 슬롯 기록 누락"
                           f"(모델 가중치는 저장되었을 수 있음): {e}")
            # run_one_cycle의 SAVEPOINT 실패와 마찬가지로, DB 쓰기 반복 실패를
            # 대시보드에서 볼 수 있게 기록한다 (analysis_team execution 리포트
            # 2026-11-30_0618 발견점 #1, synthesizer Top3 #1).
            _record_db_error(f"retrain_lstm.add_model_training({coin})", e)
        else:
            _clear_db_error()

    # analysis_team 리포트 2026-11-21_2118(execution/synthesizer Top3 #1): results가
    # 전부 trained=False(예: 데이터 수집 전체 실패, 코인별 예외 전부 발생)여도
    # 여기서 무조건 last_lstm_train을 갱신하면 "실패인데 성공처럼" 기록되어
    # retrain_is_due()가 다음 슬롯(최대 2시간24분 후)까지 재시도를 막아버린다.
    # 실제로 하나라도 학습이 성공했을 때만 갱신해서, 전면 실패 시 다음 사이클
    # (1분 후)에 바로 재시도할 수 있게 한다.
    any_trained = any(r.get("trained") for r in results)
    if any_trained:
        # 위 add_model_training() 저장과 마찬가지로, 이 set_meta 호출도 일시적 DB
        # 오류(예: database is locked)에 노출되면 예외가 retrain_lstm() 밖으로
        # 전파된다. 그러면 호출부(main()의 except Exception, 아래쪽)가 "코인 학습이
        # 전부 끝났는데도" 이번 슬롯 전체를 실패로 오인해 _RETRAIN_FAILURE_BACKOFF만큼
        # 재시도를 미루고, last_retrain_at도 갱신되지 않아 다음 시도 때 90일치
        # 재수집+전체 재학습이 불필요하게 한 번 더 반복된다. 모델 가중치는 이미
        # 저장된 상태이므로 메타 저장 실패는 조용히 로그만 남기고 any_trained=True를
        # 그대로 반환한다 (analysis_team execution 리포트 2026-11-29_0318 발견점 #1,
        # synthesizer Top3 #1).
        try:
            with storage.connect() as conn:
                storage.set_meta(conn, "last_lstm_train", {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "results": results,
                })
        except Exception as e:
            log.exception(
                "학습은 전부 성공했으나 last_lstm_train 메타 저장 실패 "
                f"(모델 가중치는 이미 저장됨, 다음 사이클에 메타 저장만 재시도될 수 있음): {e}"
            )
            # add_model_training과 동일한 이유로 대시보드 DB 에러 배너에 반영
            # (analysis_team execution 리포트 2026-11-30_0618 발견점 #1,
            # synthesizer Top3 #1).
            _record_db_error("retrain_lstm.last_lstm_train", e)
        else:
            _clear_db_error()
    else:
        log.warning("이번 재학습 슬롯에서 코인이 전부 학습 실패 — last_lstm_train 메타를 갱신하지 않고 다음 사이클에 재시도합니다.")
    log.info(f"LSTM 재학습: 학습(fitting) 단계 {time.monotonic() - _train_started:.1f}초")
    # 재학습 중 신호 계산이 멈춰 있는 동안(위 1417행 근처 구조적 공백 설명)
    # 축소판 손절가드가 이번 세션에서 실제로 몇 번 발동했는지 한 줄로 남긴다
    # — 다음 analysis_team 회차부터 이 숫자를 운영 로그로 누적해, 재학습
    # 블로킹이 실제로 손절 타이밍에 영향을 줬는지 사람이 판단할 근거가
    # 생긴다 (analysis_team execution 리포트 2026-12-02_1218 구체적 제안,
    # synthesizer Top3 #2).
    log.info(f"LSTM 재학습: 재학습 중 손절가드 발동 {_retrain_guard_trigger_count}건")
    set_progress("idle", "학습 완료, 대기 중")
    return any_trained


def main():
    log.info("=== crypto-sim-trading 로컬 루프 시작 ===")
    log.info(f"대상 코인: {COINS}")
    log.info(f"전략: {STRATEGY_NAMES}")

    # 중요: 커넥션을 while 루프 전체에서 재사용하지 않는다. storage.connect()는
    # with 블록을 빠져나갈 때(= 루프 전체가 끝날 때)만 commit하는 context
    # manager라서, 여기서 한 번만 열면 프로그램이 종료될 때까지 하나의 쓰기
    # 트랜잭션이 영원히 안 끝난 채로 유지된다 — 그동안 dashboard.py 등 다른
    # 프로세스가 같은 trading.db에 쓰려고 하면 "database is locked"가 난다.
    # 그래서 사이클/재학습 등 "한 단위의 작업"마다 매번 새로 connect해서
    # 그 단위가 끝나면 즉시 commit+close 하도록 바꿨다.

    # 최초 1회: LSTM 모델이 하나도 없으면 바로 학습부터.
    # while 루프 안의 재학습은 try/except로 보호되지만 이 최초 학습은
    # 보호가 없어서, 데이터 수집 실패 등으로 예외가 나면 프로그램 전체가
    # 죽는 문제가 있었다 — 모델 없이도 일단 매매 루프(신호는 HOLD로만
    # 나가지만 조건식 전략은 정상 동작)는 돌 수 있게 여기서도 막는다.
    # 예전엔 any(...)로 "코인 중 하나라도 모델이 있으면" 최초 학습을 건너뛰어서,
    # 특정 코인(예: ADA) 모델 파일만 손상/삭제돼도 그 코인은 다음 정기 재학습
    # 슬롯(최대 2시간24분 후)까지 계속 FileNotFoundError만 내고 있었다.
    # 코인별로 결손을 확인해, 하나라도 없으면 (retrain_lstm()이 COINS 전체를
    # 다시 학습하므로) 최초 학습을 수행한다 (analysis_team execution 리포트
    # 2026-11-16_1718 제안).
    # exists()만 보면 0바이트/손상된 .pt 파일도 "있음"으로 통과해버려, 그
    # 코인은 최초 학습 대상에서 영구히 빠지고 사이클마다 반복 예외(쓰로틀
    # 처리됨)로만 계속 조용히 실패했다. can_load_model()이 실제 로드까지
    # 시도해 손상 파일도 "없는 것과 동일하게" 최초 학습 대상에 포함시킨다
    # (analysis_team execution 리포트 2026-11-28_2318 발견점 #3, 구체적 제안
    # #3, synthesizer Top3 #1).
    missing_models = [c for c in COINS if not lstm_model.can_load_model(c)]
    if missing_models:
        log.info(f"저장된 LSTM 모델이 없거나 로드 불가(손상)한 코인: {missing_models} — 최초 학습을 먼저 수행합니다 (몇 분 걸릴 수 있음)...")
        global _in_retrain, _retrain_backoff_until
        _in_retrain = True
        try:
            retrain_lstm()  # 이 안에서 last_lstm_train 메타를 저장함 (내부에서 짧게 connect)
        except Exception as e:
            # while 루프 안의 재학습 실패(아래 1255행 근처)는 _RETRAIN_FAILURE_BACKOFF를
            # 거는데, 최초(bootstrap) 학습은 실패해도 백오프를 걸지 않아 바로 아래
            # "while 루프 진입 -> retrain_is_due(None)이 True -> 즉시 재시도"로 이어지는
            # 공백이 있었다(최소 1회분의 "보호 없는 즉시 재시도"). 같은 백오프를 걸어
            # while 루프와 동일하게 보호한다 (analysis_team execution 리포트
            # 2026-11-29_0622 발견점 #2, synthesizer Top3 #1).
            _retrain_backoff_until = datetime.now() + _RETRAIN_FAILURE_BACKOFF
            _persist_retrain_backoff_until(_retrain_backoff_until)
            log.exception(
                f"최초 LSTM 학습 중 에러 (LSTM 없이 조건식 전략만으로 계속 진행) — "
                f"{_retrain_backoff_until.strftime('%H:%M:%S')}까지는 재시도하지 않습니다: {e}"
            )
        finally:
            _in_retrain = False
            _warned_missing_model.clear()  # 학습을 시도했으니 결손 상태가 바뀌었을 수 있어 경고 기록 초기화

    # 메모리 변수가 아니라 storage에 저장된 마지막 재학습 시각으로
    # 시작한다 — main_loop.py를 재시작해도 "이번 슬롯을 이미 했는지"를 안다.
    # (바로 위에서 최초 학습을 했다면 그 기록이 여기서 바로 "방금"으로 잡힌다.)
    # while 루프 안의 모든 storage.connect() 호출(사이클/재학습/prune)은 각자
    # try/except로 보호돼 있는데, 이 최초 조회는 보호가 없어서 DB 파일 손상이나
    # 디스크 I/O 에러가 나면 while 루프에 들어가기도 전에 프로세스 전체가 죽는
    # 문제가 있었다 (analysis_team execution 리포트 2026-11-22_0221). 실패해도
    # None으로 두고 계속 진행 — 최초 재학습 타이밍이 다소 늦어질 뿐(다음 사이클에
    # retrain_is_due(None)이 True가 되어 곧 재학습됨) 매매 자체는 영향받지 않는다.
    # 무한 재시도로 흐르지 않도록(매 사이클 반복 조회가 아니라) 여기서 최초
    # 1회만 수행하는 범위로 제한한다.
    try:
        with storage.connect() as conn:
            last_retrain_at = last_retrain_at_from_storage(conn)
            last_prune_date = last_predictions_prune_date_from_storage(conn)
            # last_retrain_at과 마찬가지로 메모리가 아니라 storage에서 복원한다 —
            # 그렇지 않으면 재학습이 반복 실패하는 도중 프로세스가 재시작될 때마다
            # (예: OOM으로 죽어 watchdog이 재기동) 백오프가 초기화돼 버려, "크래시 ->
            # 백오프 없이 즉시 재시도 -> 재크래시" 루프에 빠질 수 있었다
            # (analysis_team execution 리포트 2026-11-29_0622 발견점 #1,
            # synthesizer Top3 #1).
            _retrain_backoff_until = retrain_backoff_until_from_storage(conn)
    except Exception as e:
        log.exception(f"마지막 재학습/prune 기록 조회 중 에러 (초기값 없이 계속 진행): {e}")
        last_retrain_at = None
        last_prune_date = None
        _retrain_backoff_until = None
    if last_retrain_at:
        log.info(f"마지막 LSTM 재학습: {last_retrain_at} (저장된 기록 기준)")
    if _retrain_backoff_until and _retrain_backoff_until > datetime.now():
        log.info(f"재학습 실패 백오프가 저장된 기록 기준으로 아직 유효합니다 — "
                 f"{_retrain_backoff_until.strftime('%H:%M:%S')}까지는 재학습을 재시도하지 않습니다.")
    log.info(f"LSTM 재학습 스케줄: 매일 {', '.join(f'{h:02d}:{m:02d}' for h, m in RETRAIN_TIMES_LOCAL)} (하루 {len(RETRAIN_TIMES_LOCAL)}회)")

    while not _stop:
        _cycle_started = time.monotonic()  # 이번 사이클(수집+매매, 필요시 재학습) 소요시간 측정용
        # run_one_cycle()이 측정해 돌려주는 "캔들 수집" 구간 소요시간(초). 예외가
        # 나서 run_one_cycle()이 값을 반환하지 못하면 None으로 남아 아래 경고
        # 로그에서 조용히 생략된다 (analysis_team execution 리포트 2026-11-22_2118
        # 발견점 #2, synthesizer Top3 #1).
        _fetch_elapsed_this_cycle: float | None = None
        try:
            with storage.connect() as conn:
                _fetch_elapsed_this_cycle = run_one_cycle(conn)
        except Exception as e:
            # 코인/전략 단위 예외(위 440행 근처)와 lstm 재학습(아래 _warned_missing_model
            # 초기화 부근)은 모두 "반복되는 예외는 1시간에 1회만 전체 트레이스" 쓰로틀이
            # 있는데, 이 사이클 최상위 except만 빠져 있었다. storage.connect() 자체가
            # 디스크 오류 등으로 계속 실패하는 가장 심각한 상황에서는 60초마다(하루 최대
            # 1440회) 전체 스택트레이스가 무한정 쌓일 수 있었다 — 이 파일 전체가 피하려
            # 한 로그 폭주가 가장 치명적인 장애 경로에서만 빠져 있던 역설 (analysis_team
            # execution 리포트 2026-11-22_0517 발견점 #2, synthesizer Top3 #2). 기존
            # _warned_repeated_exception 딕셔너리를 그대로 재사용하되, 사이클 전체는
            # 특정 (전략, 코인)에 묶이지 않으므로 키의 앞 두 자리를 "_cycle" 고정값으로
            # 채워 451행 패턴과 동일한 모양을 유지한다.
            repeat_key = ("_cycle", "_cycle", type(e).__name__)
            last_logged = _warned_repeated_exception.get(repeat_key)
            now_mono = time.monotonic()
            if last_logged is None or (now_mono - last_logged) >= _REPEATED_EXCEPTION_LOG_INTERVAL_SEC:
                log.exception(f"사이클 실행 중 에러 (스킵하고 계속): {e}")
                _warned_repeated_exception[repeat_key] = now_mono
            else:
                log.warning(f"사이클 실행 중 에러 반복 중 (같은 종류 "
                             f"{_REPEATED_EXCEPTION_LOG_INTERVAL_SEC}초 내 전체 트레이스는 "
                             f"이미 남겼음, 스킵하고 계속): {type(e).__name__}: {e}")

        now_local = datetime.now()
        # _elapsed(아래 650행 근처) 경고 로그가 재학습 때문에 느려진 사이클까지
        # 중복으로 찍지 않도록, 이번 반복에서 재학습을 시도했는지를 별도로
        # 기록한다. retrain_is_due(last_retrain_at)는 재학습 성공 시 last_retrain_at이
        # 바로 갱신돼 그 이후에는 "지금 당장 재학습이 필요한가"만 답할 뿐
        # "이번 반복에서 재학습을 했는가"를 알 수 없어 별도 플래그가 필요하다.
        _retrain_attempted_this_iteration = False
        # 재학습과 마찬가지로, 하루 1회 prune(아래 "today_str" 블록)도 순수 DB
        # 작업이지만 650행 근처의 _elapsed 측정 구간 안에서 실행되므로, 그날의
        # 한 사이클만 "느려지는 조짐"처럼 보여 거짓 경고를 낼 수 있다. prune은
        # 네트워크 호출이 없어 실제 드리프트(네트워크 지연 등) 신호를 가릴
        # 위험은 낮다 (analysis_team execution 리포트 2026-11-22_0318, synthesizer
        # Top3 #3).
        _prune_attempted_this_iteration = False
        if retrain_is_due(last_retrain_at) and (
            _retrain_backoff_until is None or now_local >= _retrain_backoff_until
        ):
            _retrain_attempted_this_iteration = True
            # 재학습 동안 run_one_cycle()이 동기적으로 멈추는 공백 구간의 실제 길이를
            # run.log에서 가늠할 수 있도록 소요 시간을 기록한다.
            # (analysis_team 리포트 2026-11-16_1521_execution.md)
            #
            # 이 블록이 끝나기 전까지(아래 retrain_lstm() 동기 호출 동안)
            # run_one_cycle()의 손절/강제청산 체크(476번째 줄 근처)도 함께
            # 멈춘다는 사실은 기존에는 종료 시점 소요시간 로그(아래 742번째
            # 줄)에만 간접적으로 드러났다. 시작 시점에도 명시적으로 남겨
            # 두 로그가 시작/종료 한 쌍을 이루게 한다. 순수 로깅이라 매매
            # 로직에는 영향 없음 (analysis_team execution 리포트
            # 2026-11-22_0818 발견점 #1/구체적 제안, synthesizer Top3 #2).
            log.info("LSTM 재학습 시작 — 완료까지 매매 신호 계산 및 손절/강제청산 체크가 "
                     "일시 중단됩니다 (예상 수분~수십분).")
            _retrain_started = time.monotonic()
            _in_retrain = True
            try:
                # retrain_lstm()이 내부에서 "하나라도 학습 성공" 여부를 반환한다
                # (analysis_team 리포트 2026-11-21_2118). 전부 실패했으면 이번
                # 슬롯을 "완료"로 치지 않고 last_retrain_at을 그대로 둬서, 다음
                # 사이클(1분 후)에 retrain_is_due()가 다시 True가 되게 한다.
                any_trained = retrain_lstm()  # 내부에서 단계별로 짧게 connect — 재학습 도는 동안 DB를 안 잡음
                if any_trained:
                    last_retrain_at = now_local
                    _retrain_backoff_until = None
                    _persist_retrain_backoff_until(None)
                else:
                    _retrain_backoff_until = datetime.now() + _RETRAIN_FAILURE_BACKOFF
                    _persist_retrain_backoff_until(_retrain_backoff_until)
                    log.warning(
                        "이번 재학습 슬롯 전체 실패 — last_retrain_at을 갱신하지 않지만, "
                        f"{_retrain_backoff_until.strftime('%H:%M:%S')}까지는 재시도하지 않고 "
                        "매매 사이클만 정상 진행합니다 (무한 재시도로 사이클이 멈추는 것을 방지)."
                    )
            except Exception as e:
                _retrain_backoff_until = datetime.now() + _RETRAIN_FAILURE_BACKOFF
                _persist_retrain_backoff_until(_retrain_backoff_until)
                log.exception(
                    f"LSTM 재학습 중 에러: {e} — "
                    f"{_retrain_backoff_until.strftime('%H:%M:%S')}까지는 재시도하지 않고 "
                    "매매 사이클만 정상 진행합니다."
                )
            finally:
                _in_retrain = False
                log.info(f"LSTM 재학습 소요 시간: {time.monotonic() - _retrain_started:.1f}초 "
                          f"(이 구간 동안 매매 사이클은 멈춰 있었음)")
                _warned_missing_model.clear()  # 재학습을 시도했으니 결손 상태가 바뀌었을 수 있어 경고 기록 초기화

        today_str = now_local.strftime("%Y-%m-%d")
        if last_prune_date != today_str:
            # 하루 1회만(날짜가 바뀐 첫 사이클에서) predictions 보관주기 정리를
            # 실행한다. 거래/손절 판단에 쓰는 로직은 전혀 건드리지 않고,
            # 이미 확정된(resolved=1) 오래된 예측 기록만 지운다.
            _prune_attempted_this_iteration = True
            _prune_started = time.monotonic()
            try:
                with storage.connect() as conn:
                    n_pruned = storage.prune_predictions(conn, keep_days=PREDICTIONS_PRUNE_KEEP_DAYS)
                    # predictions와 동일한 비일관성(append-only 무한 누적)이 snapshots에도
                    # 있어 같은 유지보수 시점에 같이 정리한다 (analysis_team 리포트
                    # 2026-11-21_2221_storage.md).
                    n_pruned_snapshots = storage.prune_snapshots(conn, keep_days=SNAPSHOTS_PRUNE_KEEP_DAYS)
                    # model_trainings도 predictions/snapshots와 같은 유지보수 시점에
                    # 함께 정리한다 (analysis_team 리포트 2026-11-22_0221_storage.md,
                    # synthesizer Top3 #1). trained=0(실패 기록)만 대상이라 모델
                    # 성능 추이(trained=1)는 전혀 영향받지 않는다.
                    n_pruned_trainings = storage.prune_model_trainings(conn, keep_days=MODEL_TRAININGS_PRUNE_KEEP_DAYS)
                    # predictions 중 resolved=0(미확정) 상태로 코인이 거래 유니버스에서
                    # 빠지거나 가격 피드가 영구 중단돼 영원히 안 확정되는 "고아" 행도
                    # 같은 유지보수 시점에 함께 정리한다 (analysis_team 리포트
                    # 2026-11-22_1124_storage.md, synthesizer Top3 #2). resolve_predictions()의
                    # 정상 확정 로직(위 prune_predictions와 달리 resolved=0만 대상)에는
                    # 영향 없음 — 이미 7일 넘게 안 확정된 행만 지운다.
                    n_pruned_stale_unresolved = storage.prune_stale_unresolved_predictions(
                        conn, keep_days=STALE_UNRESOLVED_PREDICTIONS_KEEP_DAYS)
                    # slot_values도 predictions/snapshots/model_trainings와 같은 유지보수
                    # 시점에 함께 정리한다 (analysis_team storage 리포트 2026-11-22_2018
                    # 발견점 #1, synthesizer Top3 #2). 매매 판단에는 전혀 쓰이지 않는
                    # 순수 진단용 시계열이라 지워도 거래 로직에 영향 없음.
                    n_pruned_slot_values = storage.prune_slot_values(conn, keep_days=SLOT_VALUES_PRUNE_KEEP_DAYS)
                    # 위 5개 DELETE를 먼저 커밋해야 한다 — 같은 커넥션에 미완료 쓰기
                    # 트랜잭션이 열려 있는 상태로 PRAGMA wal_checkpoint(TRUNCATE)를 호출하면
                    # SQLite가 "database table is locked"를 던져 매일 prune이 실패하고
                    # DELETE가 전부 롤백됐다 (analysis_team storage 리포트 2026-12-03_0018
                    # 발견점 #1, 재현 스크립트로 100% 확인됨, synthesizer Top3 #1). with 블록
                    # 종료 시에도 다시 commit()이 호출되지만 그때는 이미 체크포인트 뒤라 늦는다.
                    conn.commit()
                    # WAL 파일도 함께 줄인다 — 다른 커넥션이 몰려 있으면 부분적으로만
                    # 체크포인트되고 예외 없이 끝나므로 트레이딩 사이클에 안전하다.
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                    # SQLite는 auto_vacuum=NONE(기본값)이라 DELETE로 prune해도 지워진
                    # 페이지가 freelist로만 남고 파일 자체 크기(db_file_size_mb())는
                    # 줄지 않는다. VACUUM 없이도 "파일 크기는 그대로지만 재사용 가능한
                    # 빈 페이지는 늘었다"를 구분할 수 있도록 관측만 추가한다 — PRAGMA
                    # 조회뿐이라 매매/학습 로직에는 영향 없음 (analysis_team storage
                    # 리포트 2026-11-29_0018 발견점 #1, synthesizer Top3 #2).
                    _freelist_count = conn.execute("PRAGMA freelist_count").fetchone()[0]
                    # auto_vacuum=INCREMENTAL로 새로 만들어진 DB(storage.connect() 참고)에서는
                    # freelist로 돌아간 빈 페이지를 이 호출로 파일 끝에서부터 돌려줘
                    # db_file_size_mb()가 실제로 줄어들게 한다. auto_vacuum=NONE인 기존
                    # trading.db에서는 이 PRAGMA가 즉시 빈 결과로 끝나는 사실상 no-op이라
                    # 안전하다 — 매매/학습 로직과 무관한 순수 유지보수 호출 (analysis_team
                    # storage 리포트 2026-12-06_0617 발견점 #1, synthesizer Top3 #1).
                    # 주의: PRAGMA incremental_vacuum은 결과 row 하나당 페이지 1개씩을
                    # 비우는 구조라, sqlite3 모듈이 cursor를 끝까지 소비(fetchall)하지
                    # 않으면 첫 스텝(페이지 1개)만 비우고 멈춘다 — 직접 재현 확인함.
                    # fetchall()로 끝까지 비운다.
                    conn.execute("PRAGMA incremental_vacuum").fetchall()
                    # trading.db 자체에 대한 백업 경로가 전혀 없어, 디스크 손상/실수
                    # 삭제/WAL 체크포인트 도중 전원 차단 시 이 프로젝트가 장기간
                    # 누적해온 전략별 성과/모델 정확도 비교 데이터 전체가 복구
                    # 불가능하게 사라질 수 있었다. storage.backup_database()는 내부에서
                    # 별도의 소스/대상 커넥션을 열고 바로 닫으므로(sqlite3 Online
                    # Backup API) 지금 열려 있는 이 쓰기 커넥션(conn)의 WAL/락과
                    # 간섭하지 않는다. 백업이 실패해도 위에서 이미 commit()된
                    # predictions 등 prune 결과에는 영향이 없도록 별도 try/except로
                    # 감싼다 (analysis_team storage 리포트 2026-12-06_0017 발견점 #1,
                    # synthesizer Top3 #3).
                    try:
                        _backup_path = storage.backup_database()
                        _n_backups_pruned = storage.prune_backups(keep_days=DB_BACKUP_KEEP_DAYS)
                        log.info(f"trading.db 백업 완료: {_backup_path} "
                                 f"(오래된 백업 {_n_backups_pruned}개 정리, keep_days={DB_BACKUP_KEEP_DAYS})")
                    except Exception as e:
                        log.warning(f"trading.db 백업 실패 (predictions 등 보관주기 정리는 "
                                    f"이미 완료됨, 다음날 재시도): {e}")
                    # trades는 1차 원장이라 prune 대상이 아니라 영구 누적되는데,
                    # 지금까지는 db_file_size_mb()(전체 파일 크기, MB)만 추세로
                    # 남아 다른 prune 대상 외 테이블(trading.db 자체의 WAL/freelist
                    # 등) 증가와 섞여 보였다. trades는 삭제 대상이 아니므로 "파일
                    # 크기"보다 "행 수 증가율"이 향후 아카이빙 여부를 사람이
                    # 판단할 근거로 더 직접적이다. COUNT(*)가 테이블이 커지면
                    # 가벼운 쿼리가 아니라는 점(storage.trades_row_count()
                    # docstring)은 이미 알려져 있지만, 매 사이클이 아니라 지금처럼
                    # 하루 1회 prune 시점에만 호출하므로 그 트레이드오프가 문제되지
                    # 않는다 (analysis_team storage 리포트 2026-11-29_1818 구체적
                    # 제안, synthesizer 참고).
                    _trades_row_count = storage.trades_row_count(conn)
                    storage.set_meta(conn, "last_predictions_prune", {
                        "date": today_str,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "rows_deleted": n_pruned,
                        "snapshots_rows_deleted": n_pruned_snapshots,
                        "model_trainings_rows_deleted": n_pruned_trainings,
                        "stale_unresolved_predictions_rows_deleted": n_pruned_stale_unresolved,
                        "slot_values_rows_deleted": n_pruned_slot_values,
                    })
                last_prune_date = today_str
                _prune_elapsed = time.monotonic() - _prune_started
                log.info(f"predictions 보관주기 정리 완료: {n_pruned}건 삭제 (keep_days={PREDICTIONS_PRUNE_KEEP_DAYS}), "
                         f"snapshots {n_pruned_snapshots}건 삭제 (keep_days={SNAPSHOTS_PRUNE_KEEP_DAYS}), "
                         f"model_trainings {n_pruned_trainings}건 삭제 (keep_days={MODEL_TRAININGS_PRUNE_KEEP_DAYS}, trained=0만 대상), "
                         f"미확정 고아 predictions {n_pruned_stale_unresolved}건 삭제 (keep_days={STALE_UNRESOLVED_PREDICTIONS_KEEP_DAYS}), "
                         f"slot_values {n_pruned_slot_values}건 삭제 (keep_days={SLOT_VALUES_PRUNE_KEEP_DAYS}), "
                         f"소요 {_prune_elapsed:.1f}초")
                # trades는 1차 원장이라 의도적으로 prune 대상에서 제외돼 영구
                # 누적되므로, 지금까지는 db_file_size_mb()로 사람이 수동
                # 확인해야만 전체 파일 크기 추세를 알 수 있었다. 이미 하루 1회
                # 도는 이 유지보수 시점에 자동으로 함께 로그를 남겨, 수동 확인
                # 없이도 장기 추세를 run.log에서 확인할 수 있게 한다 (analysis_team
                # storage 리포트 2026-11-28_2118 발견점 #3, 구체적 제안 #2).
                log.info(f"trading.db 크기: {storage.db_file_size_mb():.1f}MB (trades 등 "
                         f"prune 대상 외 테이블 포함 전체 파일 크기), freelist_count={_freelist_count} "
                         f"(재사용 가능한 빈 페이지 수 — 파일 크기가 그대로여도 이 값이 늘었다면 "
                         f"prune으로 지워진 공간이 freelist로 회수된 것), "
                         f"trades_row_count={_trades_row_count} (1차 원장, prune 대상 아님 — "
                         f"행 수 증가 추세로 향후 아카이빙 필요 여부 판단용)")
                # trades_row_count는 위에서 매일 로그로만 남아, 사람이 run.log를
                # 직접 뒤져봐야만 아카이빙 시점을 알 수 있었다. PRUNE_ELAPSED_WARN_
                # THRESHOLD_SEC과 동일한 패턴으로 임계치 초과 시에만 경고 로그를
                # 남긴다 — trades는 여전히 지우지 않고(1차 원장), 사람이 판단할
                # 시점이 됐다는 신호만 보낸다 (analysis_team storage 리포트
                # 2026-11-30_0020 발견점 #1, synthesizer Top3 #1).
                if _trades_row_count > TRADES_ROW_COUNT_WARN_THRESHOLD:
                    log.warning(f"trades 테이블 행 수가 {_trades_row_count}건으로 임계값 "
                                f"{TRADES_ROW_COUNT_WARN_THRESHOLD}건을 초과함 — trades는 1차 원장이라 "
                                f"자동 삭제 대상이 아니므로, 아카이빙 등 별도 조치가 필요한지 사람이 "
                                f"판단할 시점")
                # 60초 주기 드리프트 경고(CYCLE_ELAPSED_WARN_THRESHOLD_SEC)는 prune 사이클을
                # 의도적으로 제외하므로, prune 자체가 느려지는 상황은 별도 경고로 남긴다.
                if _prune_elapsed > PRUNE_ELAPSED_WARN_THRESHOLD_SEC:
                    log.warning(f"predictions/snapshots 보관주기 정리가 {_prune_elapsed:.1f}초 걸림 "
                                f"(임계값 {PRUNE_ELAPSED_WARN_THRESHOLD_SEC}초 초과) — 디스크 I/O 저하나 "
                                f"장기 미실행 후 첫 정리일 수 있음")
            except Exception as e:
                log.exception(f"predictions/snapshots 보관주기 정리 중 에러 (다음 사이클에 재시도): {e}")

        retrain_left = _fmt_remaining(time_until_next_retrain(last_retrain_at, _retrain_backoff_until))
        analysis_left = _fmt_remaining(time_until_next_cloud_analysis())
        log.info(f"다음 LSTM 재학습까지 {retrain_left} | 다음 클라우드 분석팀 실행까지 {analysis_left}")

        # 고정 "60번 sleep(1)"이었을 때는 실제 주기가 "이번 사이클 작업시간(수집+매매,
        # 필요시 재학습) + 60초"가 되어, 평균 처리시간이 몇 초만 돼도 하루 1440사이클
        # 누적 시 분~시간 단위로 벌어졌다(사이클이 죽는 건 아니고 서서히 밀리는 것).
        # 이번 사이클 시작부터 지금까지 걸린 시간만큼 빼서 60초 주기에 맞춘다 —
        # 재학습이 섞인 사이클처럼 이미 60초를 넘겼으면 남는 시간이 0이라 바로 다음
        # 사이클로 넘어간다 (analysis_team execution 리포트 2026-11-16_1718 제안).
        _elapsed = time.monotonic() - _cycle_started
        # 재학습이 섞이지 않은 평상시 사이클인데도 임계치를 넘겼다면, 재학습과
        # 무관한 원인(네트워크 지연 누적, 전략/코인 수 증가 등)으로 처리시간이
        # 60초 주기에 근접하고 있다는 조짐이라 경고를 남긴다 (analysis_team
        # execution 리포트 2026-11-22_0018, synthesizer Top3 #1). 재학습이 있었던
        # 사이클은 610행 근처에서 이미 소요시간을 별도로 로깅하므로 중복 경고를
        # 피하기 위해 여기서는 제외한다.
        if (not _retrain_attempted_this_iteration and not _prune_attempted_this_iteration
                and _elapsed > CYCLE_ELAPSED_WARN_THRESHOLD_SEC):
            # 사이클 전체 소요시간(_elapsed) 중 "캔들 수집" 구간이 차지한 비중을
            # 같이 보여줘서, 지연 원인이 네트워크(수집) 쪽인지 전략계산/DB쓰기
            # 쪽인지 로그만 보고 1차로 구분할 수 있게 한다 (analysis_team
            # execution 리포트 2026-11-22_2118 발견점 #2, synthesizer Top3 #1).
            _fetch_info = (f" (캔들 수집 {_fetch_elapsed_this_cycle:.1f}초 포함)"
                           if _fetch_elapsed_this_cycle is not None else "")
            log.warning(f"사이클 처리에 {_elapsed:.1f}초 소요(60초 중){_fetch_info} — "
                        f"{CYCLE_ELAPSED_WARN_THRESHOLD_SEC}초 임계치 초과, 60초 주기에 근접")
        # 경고 임계치를 넘기기 전까지는 _elapsed가 로그에 전혀 남지 않는 공백을
        # 메운다 (_cycle_elapsed_stats 선언부 설명 참고). 위 경고와 동일하게
        # 재학습/정리가 섞인 사이클은 집계에서 제외해 "평상시" 기준을 유지한다.
        if not _retrain_attempted_this_iteration and not _prune_attempted_this_iteration:
            _cycle_elapsed_stats["count"] += 1
            _cycle_elapsed_stats["sum"] += _elapsed
            _cycle_elapsed_stats["max"] = max(_cycle_elapsed_stats["max"], _elapsed)
            _now_mono_cycle = time.monotonic()
            _last_logged_cycle = _cycle_elapsed_stats["last_logged"]
            if _last_logged_cycle is None:
                _cycle_elapsed_stats["last_logged"] = _now_mono_cycle
            elif (_now_mono_cycle - _last_logged_cycle) >= CYCLE_ELAPSED_STATS_LOG_INTERVAL_SEC:
                _avg_elapsed = _cycle_elapsed_stats["sum"] / _cycle_elapsed_stats["count"]
                log.info(f"[사이클 소요시간 관측] 최근 {CYCLE_ELAPSED_STATS_LOG_INTERVAL_SEC // 60}분간 "
                         f"평상시 사이클 {_cycle_elapsed_stats['count']}회 — 평균 {_avg_elapsed:.1f}초, "
                         f"최대 {_cycle_elapsed_stats['max']:.1f}초 (60초 중, 경고 임계치 "
                         f"{CYCLE_ELAPSED_WARN_THRESHOLD_SEC}초)")
                # 이 관측치가 지금까지 run.log에만 남아, dashboard.py(별도 프로세스 —
                # trading.db만 읽고 main_loop의 메모리는 공유하지 않는다)에는 전혀
                # 노출되지 않았다. CYCLE_ELAPSED_STATS_LOG_INTERVAL_SEC(10분)마다
                # 1행만 UPSERT하는 가벼운 쓰기라 추가 경합은 무시할 수준이고,
                # confidence_stats(위 set_progress 근처 패턴)와 동일하게 meta
                # 테이블을 경유해 프로세스 간에 공유한다 (analysis_team storage 리포트
                # 2026-12-01_0617 발견점 #4, synthesizer Top3 #3). 진단/부가 기능이라
                # set_progress()와 동일한 원칙으로 실패해도 매매 사이클은 막지 않는다.
                try:
                    with storage.connect() as _stats_conn:
                        storage.set_meta(_stats_conn, "cycle_elapsed_stats", {
                            "avg_sec": _avg_elapsed,
                            "max_sec": _cycle_elapsed_stats["max"],
                            "count": _cycle_elapsed_stats["count"],
                            "warn_threshold_sec": CYCLE_ELAPSED_WARN_THRESHOLD_SEC,
                            "updated_at": datetime.now(timezone.utc).isoformat(),
                        })
                except Exception:
                    log.warning("cycle_elapsed_stats meta 저장 실패 — 매매 사이클은 계속 진행",
                                exc_info=True)
                _cycle_elapsed_stats["count"] = 0
                _cycle_elapsed_stats["sum"] = 0.0
                _cycle_elapsed_stats["max"] = 0.0
                _cycle_elapsed_stats["last_logged"] = _now_mono_cycle
        _sleep_remaining = max(0.0, CYCLE_INTERVAL_SEC - _elapsed)
        _slept = 0.0
        while _slept < _sleep_remaining:
            if _stop:
                break
            chunk = min(1.0, _sleep_remaining - _slept)
            time.sleep(chunk)
            _slept += chunk

    log.info("=== 루프 정상 종료 ===")


if __name__ == "__main__":
    main()
