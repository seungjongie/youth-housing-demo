# 청년 주거 금융 도우미 — Streamlit + LangGraph

[English](README.md) | 한국어

## 실행 방법
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 구성
- `models.py`      : State 스키마(`ChatAgentState`) + 대출상품 상수 테이블
- `calc_engine.py` : 예산 산출/Hard Filter/시맨틱 매칭/대출 심사/조건완화/기회비용 비교 — 전부 순수 파이썬 (LLM 미개입)
- `data.py`        : 더미 매물 30건(성북/관악/마포) + 종로구 실거래가 60건(`real_data.py`)을 합친 매물 DB
- `real_data.py`   : 팀 공유 데이터 로더 — 종로구 실거래가 → `Listing`, 페르소나 100명 → `FinanceInfo`(QA용)
- `regions.py`     : 서울 25개 자치구 + 실제 행정구역 경계 폴리곤 기반 인접 관계
- `graph.py`       : LangGraph `StateGraph` (interrupt 2곳: 예산/임차유형 확인, 조건 슬롯필링)
- `app.py`         : Streamlit 프론트엔드 (마이데이터 조회 데모 → 그래프를 `Command(resume=...)`로 구동)

## 흐름
마이데이터 조회(고객ID 선택, 데모) → ①재정 정보 확정
→ ②예산 확인·임차유형 interrupt → ③조건 슬롯필링 interrupt
→ ④SQL Hard Filter → ⑤Semantic Filter(임베딩)
→ ⑥a 매칭+업셀 2갈래(전세자금대출/월세대출) / ⑥b 조건완화 재검색(최대 1회) → ⑥c Fallback
→ ⑦최종 리포트 (매칭 결과 / 대출 시뮬레이션 / 기회비용 비교 / no_match 시 완화 제안)

## 왜 LangGraph인가

"어차피 단계별로 순서대로 실행되는 코드인데 왜 LangGraph를 쓰나"라는 질문의 답은 **순차 실행 자체가 아니라, 이
그래프에 실제로 존재하는 분기·루프·인터럽트 3가지 비선형 요소**에 있다.

| 요소 | 코드 위치 | 왜 `if`문만으로는 부족한가 |
|---|---|---|
| **분기** | `route_after_filter()` — 매칭 결과(+업셀 후보 유무)로 `case1_kb_match_node`/`case2_kb_expand_node` 분기 | 분기 자체는 `if`문으로도 가능하다. 다만 **어느 쪽으로 가든 `preference`/`retry_count`/`matched_listings` 등 여러 단계의 상태값을 하나의 State 스키마로 계속 들고 다녀야 한다** — LangGraph는 이 상태 전이를 노드 단위로 명시적으로 추적한다. |
| **루프** | `case2_kb_expand_node → route_after_expand() → search_housing_node`로 되돌아가는 엣지, `retry_count`로 최대 2회 제한 | 조건 완화 후 검색 파이프라인(④~⑤)에 **재진입**해야 하는데, 이미 확정된 `finance_info` 등은 유지한 채 `preference`만 바뀐 상태로 다시 들어가야 한다. 이 재진입을 별도 로직 없이 엣지 정의만으로 표현한다. |
| **인터럽트** | `recommend_budget_node`(예산/임차유형 확인), `collect_preference_node`(조건 슬롯필링) 안의 `interrupt()` | 그래프 실행을 **중간에 멈추고 그 시점 State를 체크포인터에 저장, 사용자 입력을 기다렸다가 정확히 그 지점부터 재개**한다. 이게 LangGraph의 핵심 기능이고, 순차 코드로 짜려면 상태 저장/복원을 직접 구현해야 한다. |

부가적으로, no_match 리포트에서 "직접 조정해서 재검색"을 누르면 세션을 새로 시작하지 않고 `update_state(as_node=...)`로
체크포인트를 특정 노드 시점으로 되돌려 재실행한다 — 이것도 체크포인터 없이는 자연스럽게 구현하기 어렵다.

> 정리하면, LangGraph 도입의 타당성은 "단계가 있다" 자체가 아니라 **분기 + 루프 + 인터럽트 + 상태 재진입/재개를
> 모두 하나의 State 스키마로 일관되게 관리해야 한다**는 요구사항에서 나온다. (상세 근거는 `TECHNICAL_SPEC.md` 2.4절)

## 데이터 소스
- 매물: 더미 30건(가상) + 종로구 실거래가 60건(국토부 공공데이터 샘플, `filter_jongno.py`로 유형당 15건씩 최신순 샘플링)
- 페르소나: `customer_persona.csv` 100명 — 실 서비스 UI에는 노출하지 않고 그래프 스모크테스트 전용으로 사용
- 자치구 인접 관계: GitHub `southkorea/seoul-maps` 경계 GeoJSON을 shapely로 맞닿음 판정해서 계산 (근사치 아님)

## 참고
- LLM 자연어 파싱 노드는 없다 — 자유 텍스트 조건은 로컬 `sentence-transformers`(`jhgan/ko-sroberta-multitask`) 임베딩
  기반 하이브리드 시맨틱 매칭으로 처리한다 (정규식 부정어 분리 + 코사인 유사도).
- 대출 심사/DSR/기회비용 비교 등 금액 계산은 100% 결정론적 파이썬 함수다 (할루시네이션 방지를 위해 LLM 미개입).
- 자세한 아키텍처/설계 근거/알려진 한계는 `TECHNICAL_SPEC.md` 참고.
