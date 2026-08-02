# 청년 주거 금융 도우미 — 기술 설명서 및 서비스 아키텍처

> 본 문서는 프로토타입 구현체(`youth-housing-demo`, Streamlit + LangGraph)를 기준으로 작성된 기술 문서입니다.
> 코드에 실제로 존재하는 로직/상수/함수명을 그대로 인용했으며, 아직 구현되지 않은 부분(MyData 연동, 실매물 데이터 등)은
> "향후 로드맵" 절에 별도로 명시했습니다.

---

## 1. 서비스 개요

### 1.1 한 줄 정의
청년(만 19~34세)의 소득·지출·자산 정보를 바탕으로 **적정 주거 예산을 산출**하고, 조건에 맞는 매물을 찾아
**정책/시중 청년 대출 상품과 결합**해 실행 가능한 주거 플랜을 제시하는 대화형(에이전트형) 금융 의사결정 지원 서비스.

### 1.2 문제 정의
청년 1인 가구가 임차를 준비할 때 겪는 3단계 의사결정 단절을 해결 대상으로 삼는다.

| 단계 | 기존 문제 | 본 서비스의 접근 |
|---|---|---|
| ① 예산 산정 | "내가 얼마짜리 집을 구할 수 있는지" 스스로 계산하기 어려움 (RIR, 유동자산, 대출한도가 각각 따로 노는 정보) | 소득·지출·자산 → 여유자금(RIR 30% 상한 기준) → 추천 월세/최대 보증금을 자동 산출 |
| ② 매물 탐색 | 정형 조건(가격/평수)과 비정형 취향("역세권, 반지하 제외")을 동시에 만족하는 매물을 찾기 번거로움 | SQL형 Hard Filter + 임베딩 기반 Semantic 매칭의 2단계 파이프라인 |
| ③ 대출 결합 | 어떤 청년 대출 상품이 자신에게 유리한지, 대출을 받는 게 나은지 투자를 유지하는 게 나은지 스스로 비교하기 어려움 | 자격 조건 기반 상품 자동 선별 + 대출이자 vs 투자 기회비용 비교 리포트 |

### 1.3 핵심 설계 원칙
1. **계산은 100% 결정론적 파이썬 함수** (`calc_engine.py`) — LLM이 금액/금리/자격 판정을 직접 산출하지 않는다 (할루시네이션 차단).
2. **의사결정 근거를 항상 함께 제시** — "왜 이 상품인지", "왜 매칭이 안 됐는지", "얼마나 부족한지"를 수치로 노출한다.
3. **재입력 최소화** — 조건이 안 맞아도 재정 정보부터 다시 입력하게 하지 않고, 대화 맥락(그래프 상태)을 유지한 채 조건만 조정한다.

---

## 2. 전체 시스템 아키텍처

### 2.1 구성 요소

```
┌──────────────────────────┐        ┌───────────────────────────────┐
│  Streamlit Frontend       │        │  LangGraph StateGraph            │
│  (app.py)                 │◄──────►│  (graph.py)                      │
│  - 마이데이터 조회(데모)    │ invoke │  - 9개 노드, 2개 interrupt        │
│  - 목록 화면 ↔ 매물 상세    │ resume │  - MemorySaver 체크포인터         │
│    페이지 (view state)     │        │                                   │
│  - KB 스타일 테마 CSS       │        │                                   │
└───────────┬──────────────┘        └───────────┬───────────────────┘
            │ loads (앱 시작 시)                   │ calls
            ▼                                     ▼
┌──────────────────────────┐        ┌───────────────────────────────┐
│  data.py / real_data.py   │        │  calc_engine.py (순수 함수)      │
│  - 더미 매물 30건            │        │  - 예산/필터/시맨틱매칭/대출심사    │
│  - 종로구 실거래가 60건      │───────►│  - 기회비용 비교/조건완화 제안      │
│  - 페르소나 100명(QA 전용)  │  uses  │  - 매물 1건 단위 온디맨드 재계산    │
└──────────────────────────┘        └───────────┬───────────────────┘
                                                  │ uses
                     ┌────────────────────────────┼────────────────────────────┐
                     ▼                            ▼                            ▼
          ┌─────────────────┐         ┌─────────────────────┐      ┌──────────────────┐
          │ models.py         │         │ regions.py             │      │ sentence-         │
          │ State/상수 스키마   │         │ 서울 25개구 + 실제 경계   │      │ transformers       │
          └─────────────────┘         │ 폴리곤 기반 인접매핑      │      │ (로컬 임베딩 모델)  │
                                       └─────────────────────┘      └──────────────────┘
```

> `calc_engine.py`의 계산 함수(`calculate_kb_loan_advantage`, `decide_wolse_loan_priority`,
> `compare_loan_vs_opportunity_cost`)는 그래프 노드 안에서만 쓰이는 게 아니라, **프론트엔드가 매물 상세
> 페이지를 렌더링할 때도 직접 호출**한다 (8.1절) — 사용자가 어떤 매물을 고르든 그 매물 기준으로 다시
> 계산해야 하는데, 이건 그래프 재실행 없이 순수 함수 호출만으로 충분하기 때문이다.

### 2.2 그래프 실행 흐름 (LangGraph StateGraph)

```mermaid
flowchart TD
    START([START]) --> A[① analyze_finance_node]
    A --> B["② recommend_budget_node<br/>(interrupt: 예산확인/임차유형)"]
    B --> C["③ collect_preference_node<br/>(interrupt 반복: 지역/평수/관리비/자유조건)"]
    C --> D[④ search_housing_node<br/>SQL형 Hard Filter]
    D --> E[⑤ filter_text_cond_node<br/>임베딩 Semantic 매칭]
    E -->|"예산 내 매물 있음<br/>OR 대출로 커버되는 업셀 후보 있음"| F1[⑥a case1_kb_match_node<br/>업셀 2갈래 + 월세대출 안내]
    E -->|"매물도 업셀 후보도 없음"| F2[⑥b case2_kb_expand_node<br/>대출한도 기반 조건 완화]
    F2 -->|retry_count < 2| D
    F2 -->|retry_count >= 2| F3[⑥c case2b_fallback_node]
    F1 --> G[⑦ generate_report_node]
    F3 --> G
    G --> END([END])
```

### 2.3 세션/상태 재개(Resume) 아키텍처
LangGraph의 `MemorySaver` 체크포인터를 `thread_id` 단위로 사용한다. 두 가지 재개 패턴이 공존한다.

| 패턴 | 트리거 | 구현 |
|---|---|---|
| **interrupt → resume** | 그래프 실행 중 `interrupt()` 호출 시 | `compiled_graph.invoke(Command(resume=답변), config)` |
| **checkpoint 되돌리기 → 재실행** | `END`(no_match 리포트)까지 도달한 뒤, 사용자가 조건만 바꿔 재검색하고 싶을 때 | `compiled_graph.update_state(config, {"preference": 새조건, "retry_count": 0}, as_node="collect_preference_node")` 후 `compiled_graph.invoke(None, config)` |

두 번째 패턴이 이번 개발에서 추가한 핵심 UX 개선점이다. `finance_info`, `budget_recommendation` 등 이전 단계의 State는
그대로 보존한 채 `collect_preference_node` 직후로 체크포인터를 되돌려 `search_housing_node`부터 재실행하므로,
**세션(재정 정보 입력)을 처음부터 다시 하지 않고 조건만 바꿔 재검색**할 수 있다.

### 2.4 왜 LangGraph인가

"각 단계를 그냥 순서대로 실행되는 코드로 짜면 되는데 왜 LangGraph인가"라는 질문에 대한 답은 **선형 실행 자체가
아니라, 이 그래프에 실제로 존재하는 분기·루프·인터럽트 3가지 비선형 요소**에 있다. 코드상 실제 근거는 다음과 같다.

| 요소 | 코드상 위치 | 순수 `if`문/순차 코드로 대체가 어려운 이유 |
|---|---|---|
| **분기 (조건부 라우팅)** | `route_after_filter()` — 매칭 결과(및 업셀 후보 유무)에 따라 `case1_kb_match_node` / `case2_kb_expand_node`로 분기 | 단순 분기라면 `if`문으로도 가능하지만, 여기서는 **어느 노드로 가든 이후 `preference`/`retry_count`/`matched_listings` 등 여러 상태값을 동일한 State 스키마로 계속 들고 다녀야 한다**. `StateGraph`는 이 상태 전이를 노드 단위로 명시적으로 관리해, 그래프 자체가 "지금 어떤 State를 들고 어느 지점에 있는지"를 추적 가능한 대상으로 만든다. |
| **루프 (재진입)** | `case2_kb_expand_node → route_after_expand() → search_housing_node`로 되돌아가는 엣지, `retry_count`로 최대 2회 제한 | 조건 완화 후 같은 검색 파이프라인(④~⑤단계)을 **다시 진입**해야 하는데, 이때도 `finance_info`처럼 앞단에서 이미 확정된 State는 유지한 채 `preference`만 바뀐 상태로 재진입해야 한다. LangGraph는 이 재진입을 별도 분기 로직 없이 엣지 정의만으로 표현한다. |
| **인터럽트** | `recommend_budget_node`(예산/임차유형 확인), `collect_preference_node`(조건 슬롯필링) 내부의 `interrupt()` 호출 | 그래프 실행을 **중간에 멈추고, 그 시점의 State를 체크포인터에 저장한 뒤, 사용자 입력을 기다렸다가 정확히 그 지점부터 재개**한다. 이게 LangGraph의 핵심 기능이며, 순차 코드로 구현하려면 상태 저장/복원 로직을 직접 다 짜야 한다. |

부가적으로, 2.3절에서 설명한 **체크포인트 되돌리기(`update_state` + `as_node`)** 기반 재검색 기능도 순수 순차 코드로는
구현이 번거로운 부분이다 — "이미 완료된 실행 히스토리 중 특정 노드 시점으로 되돌아가서 이후를 다시 실행"하는 것은
LangGraph의 체크포인터가 있어야 자연스럽게 성립한다.

> 정리: 이 프로젝트에서 LangGraph 도입의 타당성은 "단계가 있다" 자체가 아니라, **분기 + 루프 + 인터럽트 + 상태
> 재진입/재개를 모두 하나의 State 스키마로 일관되게 관리해야 한다**는 요구사항에서 나온다.

---

## 3. 기술 스택

| 레이어 | 기술 | 비고 |
|---|---|---|
| 프론트엔드 | Streamlit ≥ 1.38 (실제 검증: 1.60.0) | 폼 기반 위젯 + 커스텀 CSS 테마 |
| 오케스트레이션 | LangGraph ≥ 0.2.28 (실제 검증: 1.2.9) | `StateGraph`, `interrupt`, `Command(resume=...)`, `update_state` |
| 체크포인터 | `langgraph.checkpoint.memory.MemorySaver` | 인메모리 (재배포 시 세션 초기화됨 — 3절 참고) |
| 임베딩 | `sentence-transformers` ≥ 3.0, 모델 `jhgan/ko-sroberta-multitask` | 로컬 실행, API 키 불필요 |
| 계산 엔진 | 순수 Python (외부 의존성 없음) | `calc_engine.py` |
| 배포 | GitHub(Private repo) + Streamlit Community Cloud | 무료 티어 |

### 3.1 AI/ML 사용 내역 상세 — 어떤 입력을, 어떤 모델이, 어떻게 처리하는가

**결론부터: 이 서비스는 런타임에 생성형 LLM(GPT, Claude 등)을 호출하지 않습니다.** 원 설계 문서의 핵심 원칙이
"LLM이 금액/금리/자격 판정 같은 계산을 직접 수행하지 않는다(할루시네이션 방지)"이며, 자연어 파싱이 필요한 지점도
Streamlit 구조화 폼으로 대체했습니다(`README.md` 명시 원칙).

**단 하나 존재하는 AI 모델 사용처: 고객이 "문장"으로 입력하는 비정형 희망조건 처리**

③ 희망 조건 입력 화면(`app.py`의 `render_preference_step()`)에는 지역/평수/관리비 같은 정형 입력 외에
**자유 문장 입력창**이 있습니다.

```python
unstructured_conditions = st.text_area(
    "추가로 원하는 조건 (자유롭게 입력, 선택)",
    placeholder="예: 햇빛 잘 드는 역세권 원룸, 반지하 제외",
)
```

이 문장이 `HousingPreference.unstructured_conditions`로 그래프 State에 들어가고, ⑤ `filter_text_cond_node`에서
`compute_semantic_match_score()`(`calc_engine.py`)가 아래 파이프라인으로 처리합니다.

```
고객 문장 입력                                    "햇빛 잘 드는 역세권 원룸, 반지하 제외"
        │
        ▼
① 규칙 기반 문장 분리 (_split_conditions, 정규식)
        │  "제외/빼고/말고/아닌/없이/안되는/불가" 트리거 앞 명사구를 부정 키워드로 분리
        ▼
   긍정 문구: "햇빛 잘 드는 역세권 원룸"      부정 키워드: ["반지하"]
        │                                        │
        │                                        ▼
        │                              매물 description에 "반지하" 포함? → 즉시 0.0 (하드 제외)
        ▼
② 임베딩 모델로 벡터화 (sentence-transformers)
        │  긍정 문구, 매물 description 각각을 768차원 벡터로 변환
        ▼
③ 코사인 유사도 계산 (두 벡터의 내적, unit-norm이므로 내적=코사인유사도)
        │
        ▼
   score >= 0.75(SEMANTIC_MATCH_THRESHOLD) → 매칭 성공
```

| 항목 | 내용 |
|---|---|
| 사용 라이브러리 | `sentence-transformers` (Python, UKPLab/SBERT 계열 프로젝트) |
| 사용 모델 | `jhgan/ko-sroberta-multitask` (Hugging Face Hub 공개 모델) |
| 모델 성격 | **RoBERTa 기반 문장 인코더(Sentence Encoder)** — 벡터 변환만 수행, 텍스트 "생성" 기능 없음 (LLM과 구분됨) |
| 처리 대상 | 고객이 직접 입력한 자유 문장(`unstructured_conditions`) ↔ 매물 `description` |
| 실행 위치 | 로컬 (자체 서버 내 추론), 외부 API 호출 없음 |
| 내부 의존 라이브러리 | `torch`(PyTorch, 추론 엔진), `transformers`(모델 로딩), `huggingface_hub`(모델 다운로드/캐싱) |
| 임베딩 차원 | 768 |
| API 키 필요 여부 | 불필요 |
| 최초 실행 시 | Hugging Face Hub에서 모델 가중치(약 400MB~1GB) 자동 다운로드 후 로컬 캐시 |
| 부정 표현 처리 | 임베딩이 아닌 별도 정규식 규칙(`_NEGATION_TRIGGERS`)으로 처리 (6.3절 사유 설명) |
| 성능 최적화 | `@lru_cache`로 동일 문장 재임베딩 방지 (매물 90건 반복 비교 시 중복 연산 제거) |

**검토했지만 채택하지 않은 대안**
- **Voyage AI API** (Anthropic이 공식 추천하는 임베딩 전문 업체): API 키·네트워크·과금이 필요해 로컬 실행이
  가능한 `sentence-transformers`를 최종 채택. (트레이드오프 상세는 4번 작업 설계 논의 참고)
- **생성형 LLM 기반 자연어 파싱**: 애초에 원 설계 문서가 "LLM 미사용, 구조화 폼으로 대체"를 명시적 원칙으로
  두어 처음부터 배제.

**개발 과정에서의 AI 활용 (서비스 런타임과는 무관, 참고용)**
본 프로젝트의 코드 리팩토링/기능 추가는 Claude(Anthropic)를 활용한 페어 프로그래밍으로 진행되었습니다.
공모전 규정상 AI 활용 내역 고지가 필요할 경우 이 문단을 근거로 활용할 수 있습니다.

### 3.2 "AI를 사용했는가"에 대한 정확한 포지셔닝

**결론: AI를 사용하되, 적용 범위를 의도적으로 한정했습니다.**

| 구분 | AI 사용 여부 | 근거 |
|---|---|---|
| 고객의 자연어 취향 이해 (비정형 조건 매칭) | ✅ 사용 | 딥러닝 기반 문장 임베딩 모델(3.1절)로 의미 유사도를 실제로 계산 — 단순 키워드 매칭이 아닌 자연어 이해(NLU) |
| 예산 산출 / 대출 자격 심사 / DSR / 기회비용 비교 | ❌ 미사용 (의도적) | 100% 결정론적 파이썬 함수 (`calc_engine.py`) — 금액·금리처럼 틀리면 안 되는 값을 AI가 "그럴듯하게 생성"하지 않도록 설계 원칙으로 배제 |
| 자연어 챗봇/대화형 응답 생성 | ❌ 미사용 | 생성형 LLM(GPT/Claude류) 런타임 호출 없음 |

정리하면, "AI를 안 썼다"도 "AI로만 만들었다"도 둘 다 부정확한 설명입니다. 정확한 표현은:

> **"고객의 자연어 취향 이해에는 AI(딥러닝 임베딩) 기술을, 금액이 걸린 금융 계산에는 검증 가능한 결정론적 로직을
> 적용한 하이브리드 구조"**

이 구분은 오히려 설계 강점으로 제시할 수 있습니다. 생성형 LLM에게 "월 이자 얼마인가요"를 직접 계산시키는 서비스는
할루시네이션(존재하지 않는 금리·오답 계산)으로 사용자에게 잘못된 재무 정보를 줄 위험이 있습니다. 본 서비스는
**AI가 필요한 지점(자연어 이해)에만 AI를 쓰고, 정확성이 생명인 지점(금융 계산)은 AI를 배제**한 것이 의도된
설계 판단이라는 점을 어필할 수 있습니다.

---

## 4. State 및 데이터 모델 상세 (`models.py`)

### 4.1 `ChatAgentState` (그래프 전역 State)

| 필드 | 타입 | 설명 |
|---|---|---|
| `finance_info` | `FinanceInfo` | 사용자 재무 정보 |
| `budget_recommendation` | `dict` | ①에서 산출된 예산 추천 결과 |
| `preference` | `HousingPreference` | 희망 조건 (임차유형/지역/예산/평수/관리비/자유조건) |
| `all_listings` | `List[Listing]` | 전체 매물 DB (더미 30건 + 종로구 실거래가 60건 = 90건, 7.1절) |
| `candidate_listings` | `List[Listing]` | Hard Filter 통과 매물 |
| `matched_listings` | `List[Listing]` | Semantic 매칭까지 통과한 최종 매물 |
| `kb_loan_simulation` | `Optional[dict]` | 전세자금대출 업셀 시뮬레이션 |
| `wolse_loan_simulation` | `Optional[dict]` | 월세대출 보너스 시뮬레이션 |
| `wolse_upsell_simulation` | `Optional[dict]` | 월세 업셀 + 월세대출 시뮬레이션 |
| `final_report` | `Optional[dict]` | 최종 리포트 |
| `retry_count` | `int` | 조건 완화 재검색 횟수 (최대 1회 = 2회차부터 fallback) |

### 4.2 `FinanceInfo`

| 필드 | 단위 | 설명 | MyData 연동 예정 여부 |
|---|---|---|---|
| `age` | 세 | 나이 | ✕ (본인인증 단계에서 확보) |
| `monthly_income` | 만원 | 월 소득 | ✅ |
| `monthly_expense` | 만원 | 월 지출 | ✅ |
| `liquid_assets` | 만원 | 유동 자산 | ✅ |
| `credit_score_band` | `우수/양호/보통` | 신용등급 | ✅ (CB사 연동) |
| `monthly_recurring_investment` | 만원 | 매달 적립식 투자액 | ✅ (포트폴리오 연동) |
| `investment_product_type` | `str` | 투자 상품 카테고리 (5절 참고) | ⚠️ 임시 — MyData 연동 전 카테고리 평균값 사용 |
| `investment_expected_return_rate` | 연 % | 기대수익률 (직접입력이 카테고리 기본값보다 우선) | ⚠️ 임시 |
| `existing_debt_monthly_payment` | 만원 | 기존 대출 월 상환액 (DSR 계산에 합산) | ✅ |

### 4.3 `HousingPreference`

| 필드 | 타입 | 설명 |
|---|---|---|
| `lease_type` | `전세 / 월세` | |
| `region` | `List[str]` | 희망 자치구 (복수 선택, 빈 리스트 = 전체) |
| `deposit` | `int` (만원) | 희망 보증금 |
| `monthly_rent` | `int` (만원) | 희망 월세 (월세일 때만 사용) |
| `min_size` | `float` (㎡) | 최소 평수 |
| `max_admin_fee` | `int` (만원) | 최대 관리비 |
| `unstructured_conditions` | `str` | 자유 텍스트 취향 (예: "햇빛 잘 드는 역세권 원룸, 반지하 제외") |

### 4.4 `Listing`
`id, region, deposit, monthly_rent, size_m2, admin_fee, lease_type, description, built_year, floor` — 현재는
`data.py`의 더미 매물 30건(서울 성북구/관악구/마포구) + `real_data.py`의 종로구 실거래가 60건, 총 90건을
`build_all_listings()`로 합쳐서 사용한다 (7.1절). 실 서비스 전환 시 KB 부동산 제휴 API로 데이터 소스만
교체할 계획이다 (7.1a절).

---

## 5. LangGraph 노드별 상세 로직 (`graph.py`)

### ① `analyze_finance_node`
`finance_info`가 State에 없으면 `interrupt({"type": "collect_finance_info"})`로 입력을 요청한다. (현재 UI에서는 시작 화면 폼에서 항상 채워서 넘기므로 이 interrupt는 실질적으로 트리거되지 않는다.)

### ② `recommend_budget_node` — interrupt: `confirm_budget_and_lease_pref`
`calculate_affordable_budget()`으로 예산을 계산한 뒤 사용자에게 확인/전세·월세 선택을 interrupt로 요청.
응답으로 받은 `lease_type/deposit/monthly_rent`를 `preference`에 반영.

### ③ `collect_preference_node` — interrupt: `collect_preference_slots` (반복)
`REQUIRED_PREFERENCE_SLOTS = ["region", "min_size", "max_admin_fee"]`가 모두 채워질 때까지 반복 interrupt.
`unstructured_conditions`은 필수 슬롯이 아니라 선택 입력이며, 이 노드를 거칠 때 `preference.update(answer)`로 함께 반영된다.

### ④ `search_housing_node` — SQL형 Hard Filter
`all_listings`에 `passes_hard_filter()`를 적용해 `candidate_listings` 산출.

### ⑤ `filter_text_cond_node` — Semantic Filter
`candidate_listings`에 `is_semantic_match()`를 적용해 `matched_listings` 산출.
`route_after_filter()`가 매칭 결과 유무에 따라 ⑥a/⑥b로 분기.

### ⑥a `case1_kb_match_node` — 매칭 성공 시 3갈래 동시 시뮬레이션
| 갈래 | 트리거 조건 | 사용 함수 |
|---|---|---|
| 월세대출 보너스 | `lease_type == "월세"` 이고 매칭 매물 존재 | `decide_wolse_loan_priority()` |
| 보증금 업셀 | 보증금만 초과하고 월세는 예산 이내인 매물 존재 | `find_deposit_upsell_candidate()` + `calculate_kb_loan_advantage()` |
| 월세 업셀 | 월세만 초과하는 매물 존재 | `find_wolse_upsell_candidate()` + `decide_wolse_loan_priority()` |

### ⑥b `case2_kb_expand_node` — 조건 완화 재검색 (최대 1회)
`expand_preference()`가 ⓐ자격되는 대출상품 한도까지 `deposit`을 확장하고 ⓑ `max_admin_fee`를 +5만원 한다.
`route_after_expand()`가 `retry_count >= 2`일 때 ⑥c로, 아니면 ④로 되돌린다 (무한루프 방지).

### ⑥c `case2b_fallback_node`
빈 딕셔너리를 반환하며, 실제 no_match 리포트 생성은 ⑦에 위임한다.

### ⑦ `generate_report_node`
- `no_match` 판정: 매칭 매물도, 업셀 시뮬레이션도 전부 없을 때.
- `unavailable_regions`: 희망 지역 중 애초에 매물 데이터 자체가 없는 자치구 목록 (`get_available_regions()`와 비교).
- `no_match`일 때만 `relaxation_suggestions`: `suggest_relaxation()` 결과.
- `matched`일 때만 `opportunity_cost_analysis`: `build_opportunity_cost_analysis()` 결과.

---

## 6. 핵심 계산 엔진 상세 (`calc_engine.py`)

### 6.1 예산 산출 — `calculate_affordable_budget()`
```
free_cash = monthly_income - monthly_expense
recommended_monthly_rent = round(free_cash * 0.3)          # RIR 30% 상한 기준
affordable_deposit_max   = liquid_assets + monthly_income * 12 * 3.0
```
※ 국토교통부 주거실태조사 기준 청년가구 평균 RIR은 18.9~22.2%이며, 30%는 **상한선** 기준으로 안내한다 (UI에 명시).

### 6.2 Hard Filter — `passes_hard_filter()`
지역/최소평수/최대관리비/보증금/(월세일 때만)월세, 5개 조건을 각각 `_check_region/_check_min_size/_check_max_admin_fee/_check_deposit/_check_monthly_rent` 함수로 분리했다. 이렇게 분리해 둔 이유는 6.5절의 "정확한 부족 금액" 계산에서 **조건 하나만 제외하고 통과 여부를 재사용**하기 위함이다 (`_passes_all_except()`).

지역(region) 조건은 리스트이며, `자치구명 in listing.region` 부분 문자열 매칭으로 다중 지역을 OR 조건으로 판정한다.

### 6.3 비정형 조건 매칭 — 하이브리드 Semantic Search
`compute_semantic_match_score()`는 순수 임베딩이 아니라 **키워드 하드 제외 + 임베딩 코사인 유사도**의 2단계 하이브리드다.

**1단계 — 부정 조건 하드 제외 (규칙 기반)**
정규식으로 `제외/빼고/말고/아닌/없이/안되는/불가` 트리거 앞의 명사구를 추출해 `excluded_terms`로 분리한다.
매물 `description`에 해당 키워드가 문자열로 존재하면 **유사도 계산 없이 즉시 0.0** 처리한다.
> 채택 이유: bi-encoder 코사인 유사도는 "반지하 제외"와 "반지하 원룸"을 오히려 가깝게 임베딩하는 경향이 있어(부정문 처리에 취약), 부정 조건은 임베딩에 맡기지 않는다.

**2단계 — 긍정 취향 임베딩 비교**
남은 긍정 문구를 `jhgan/ko-sroberta-multitask` 모델로 임베딩(정규화 벡터) 후 매물 설명 임베딩과 내적(코사인 유사도) 계산.
`SEMANTIC_MATCH_THRESHOLD = 0.75` 이상이면 매칭. 동일 텍스트 재계산을 막기 위해 `@lru_cache`로 임베딩 결과를 캐싱한다.
`unstructured_conditions`가 비어 있으면 조건 없음으로 간주해 항상 1.0 (구버전 Placeholder와 하위호환).

### 6.4 업셀 후보 탐색 — `find_deposit_upsell_candidate()` / `find_wolse_upsell_candidate()`
예산을 초과하되 **초과분이 가장 작은 매물 1건**을 선택한다. 안전장치로 `MAX_UPSELL_DEPOSIT_RATIO = 2.0`,
`MAX_UPSELL_RENT_RATIO = 2.0` — 즉 원 예산의 2배를 넘는 매물은 애초에 후보에서 제외한다 (터무니없는 업셀 제안 차단).

### 6.5 조건 완화 제안 — `suggest_relaxation()` (no_match 리포트 개선의 핵심)
5가지 완화 후보를 각각 "정확히 몇 건이 나오는지" 계산해서 반환한다 (막연한 비율이 아니라 실측치).

| # | 완화 종류 | 계산 방식 |
|---|---|---|
| 1 | 관리비 조건 제거 | `max_admin_fee = None`으로 재필터링 후 카운트 |
| 2 | 인접 자치구까지 확대 | `SEOUL_DISTRICT_ADJACENCY`로 확장한 지역 리스트로 재필터링 (⚠️ 근사 데이터, 10절 참고) |
| 3 | 최소 평수 5㎡ 완화 | `min_size - 5`로 재필터링 |
| 4 | **보증금 부족액 정밀 계산** | `_min_shortfall(preference, all_listings, "deposit")`: 보증금 조건만 제외하고 나머지를 통과하는 매물들의 `deposit - budget` 중 **최솟값**을 "정확히 N만원만 부족합니다"로 제시 |
| 5 | **월세 부족액 정밀 계산** | 동일 로직을 `monthly_rent`에 적용 (월세 선호일 때만) |

각 후보는 `patch` 필드(예: `{"deposit": 2000}`)를 함께 반환하며, 프론트엔드는 이 patch를 그대로 `preference`에 병합해
**원클릭 재검색**에 사용한다 (8.2절).

> 설계 변경 이력: 최초 구현은 "예산을 20% 늘리면"처럼 정률(%) 기반 완화였으나, 실측 근거 없이 막연하다는 피드백을 받아
> **"정확히 N만원만 부족합니다"** 방식(4·5번)으로 교체했다.

### 6.6 대출 상품 심사 — `select_best_loan_product()`
자격 조건을 만족하는 후보 중 `effective_rate`가 가장 낮은 상품을 자동 선택한다. 모든 상품이 탈락하면 `None`을 반환해
**근거 없는 대출 제안을 원천 차단**한다.

| 상품 | 자격 조건 | 금리 | 한도 |
|---|---|---|---|
| 청년전용 버팀목 전세자금대출 | 만 19~34세, 연소득 5,000만원 이하 | 소득구간별 2.2~3.3% - 신용등급 우대할인(최대 0.5%p) | `min(보증금 × 80%, 2억원)` |
| KB 청년 맞춤형 전세자금대출 | 만 19~34세 (소득 제한 없음) | 4.5% 고정 | `min(보증금 × 90%, 2억원)` |

신용등급 우대할인: 우수 100%/양호 50%/보통 0% 적용 비율 × 상한 0.5%p.

### 6.7 청년전용 보증부월세대출 — `calculate_wolse_loan_benefit()`
대상 요건(전용 60㎡ 이하 · 보증금 6,500만원 이하 · 월세 70만원 이하)을 만족하는 매물에 한해:
- 보증금 대출: `min(보증금, 4,500만원)` × 1.3%
- 월세 대출: `min(월세, 50만원)`, 이 중 20만원까지 무이자, 초과분만 1.0%
- `net_monthly_cashflow_improvement = 대출 충당 월세 원금 - 이번달 이자` (원금은 계약 종료 시 정산)

### 6.8 KB 청년 맞춤형 월세자금대출 — `calculate_kb_wolse_loan()`
한도 1,200만원, 기본금리 3.99% - 이자지원 0.3%p. 신용등급별 최종금리: 우수 3.19% / 양호 3.44% / 보통 3.69%.

### 6.9 월세대출 우선순위 판정 — `decide_wolse_loan_priority()`
1. 무소득자 → 연령 조건 충족 시 KB 청년 맞춤형 월세자금대출 즉시 연결
2. 소득자 → 청년전용 보증부월세대출(정책상품) 우선 심사
3. 정책상품 자격 미달 → 연령 조건 충족 시 KB 청년 맞춤형 월세자금대출로 재시도
4. 연령 조건도 미달 → `unavailable`

### 6.10 DSR(총부채원리금상환비율) — `calculate_kb_loan_advantage()`
```
total_monthly_debt_service = 신규 대출 월이자 + existing_debt_monthly_payment
dsr_ratio = total_monthly_debt_service / monthly_income
dsr_warning = dsr_ratio > DSR_WARNING_RATIO(0.40)
```
> 설계 변경 이력: 최초 구현은 신규 대출 이자만으로 DSR을 계산해 실제보다 낮게 나오는 문제가 있었다.
> `existing_debt_monthly_payment` 필드를 신설하며 분자에 합산하도록 수정했다.

### 6.11 대출 실행 vs 투자 유지 기회비용 비교 — `build_opportunity_cost_analysis()` / `compare_loan_vs_opportunity_cost()`

**핵심 설계 포인트: 대출 성격에 따라 비교 원금 기준을 다르게 잡는다.**

| 대출 유형 | 자금 성격 | 기회비용 계산에 쓰는 원금 |
|---|---|---|
| 전세자금대출 (`kb_loan_simulation`) | 목돈(lump sum) | **대출 원금(`loan_amount`)** — "이 목돈을 계속 투자했다면" |
| 청년전용 보증부월세대출 (`wolse_*_simulation`, `decision == "bojeungbu"`) | 월 단위 흐름 | **월 적립식 투자액(`monthly_recurring_investment`)** — "이 적립액을 계속 투자했다면" |

```
월 기회비용 = opportunity_principal × (기대수익률 / 12)
loan_is_better = 대출 월이자 < 월 기회비용
```

> **설계 변경 이력 (중요, 실제 발견한 버그 수정)**: 최초 구현은 대출 유형과 무관하게 항상 "월 적립식 투자액"만을
> 원금으로 사용했다. 그 결과 대출원금(수천만원) 이자와 월 적립액(수십만원) 한 달 수익을 비교하게 되어,
> **대출 이자가 얼마든 항상 "투자 정리가 유리"로만 결론이 나는 논리 오류**가 있었다. 테스트 과정에서 발견해
> 대출 유형별로 비교 원금을 분리하는 현재 구조로 수정했다.

`investment_expected_return_rate`가 없으면 `investment_product_type` 기반 카테고리 평균값을 폴백으로 사용한다
(`get_default_investment_return_rate()`, 표는 아래 6.12절). 두 값 모두 없거나 `monthly_recurring_investment`가
0 이하면 **비교 자체를 생략**한다 (근거 없는 결론 방지).

결과 dict에는 `monthly_loan_interest, opportunity_principal, opportunity_principal_label,
investment_expected_return_rate, monthly_opportunity_gain, conclusion(loan_better/liquidate_better), message,
disclaimers`가 포함되며, 디스클레이머(세전 기준, 수수료/세금 미반영, 원금손실 위험, 대출 실행가능 여부는 별개)는
리포트에 항상 함께 노출한다.

### 6.12 투자 상품 카테고리별 기본 기대수익률

| 카테고리 | 기본 기대수익률(연) |
|---|---|
| 예금/적금 | 3.0% |
| 채권형 | 4.0% |
| 국내주식형 | 6.0% |
| 해외주식형(S&P500 등) | 7.0% |
| 개별종목/기타 | 없음 (변동성이 커서 대표값 산정 부적절 → 직접 입력 필수) |

> **향후 계획**: 이 표는 MyData 포트폴리오 연동 전까지 쓰는 임시 근사치다. 실 서비스에서는 사용자가 실제 보유한
> 상품별 실측/공시 수익률로 `investment_expected_return_rate`를 자동으로 채워야 한다 (`models.py` 내 NOTE 주석으로 명시).
>
> QA용 페르소나 100명(7.2절)도 이 표를 그대로 재사용한다 — 개인별 실현 수익률이 아니라 자산배분 비중이
> 가장 큰 카테고리로 매핑해서, 근거 없는 수익률 대신 이 표의 카테고리 평균을 쓴다.

---

## 7. 지역 데이터 (`regions.py`)

- `SEOUL_DISTRICTS`: 서울 25개 자치구 전체 리스트.
- `SEOUL_DISTRICT_ADJACENCY`: 자치구 간 인접 관계. GitHub `southkorea/seoul-maps`(juso/2015, 자치구 경계
  GeoJSON 단순화 버전)의 실제 행정구역 경계 폴리곤을 `shapely`로 맞닿음(intersects, 약 30m 버퍼) 판정해서
  계산한 값이다. `_RAW_ADJACENCY`는 이 계산 결과를 그대로 반영했고, `_symmetrize()`는 데이터 소스가 바뀌어도
  안전하도록 남겨둔 보정 단계다 (intersects 자체가 대칭 관계라 지금은 사실상 no-op).
- 경계 폴리곤 원본과 1회성 계산 스크립트는 저장소에 포함하지 않았다 (종로구 실거래가 샘플링 스크립트와 동일한
  방침, 7.1절). 서울 25개 자치구 경계는 1990년대 이후 고정이라 2015년 기준 데이터로도 현재와 동일하다.

### 7.1 매물 데이터 (`data.py` / `real_data.py`) — 더미 30건 + 실거래가 60건

`build_all_listings()`(`data.py`)가 두 소스를 합쳐 전체 매물 DB(90건)를 만든다.

| 소스 | 건수 | 지역 | 성격 |
|---|---|---|---|
| `build_dummy_listings()` | 30건 | 성북구/관악구/마포구 | 가상 시드 데이터 (하드코딩) |
| `load_jongno_listings()` (`real_data.py`) | 60건 | 종로구 | **실제 국토부 실거래가 공공데이터** 샘플 |

- 실거래가 원본(전월세 아파트/오피스텔/연립다세대/단독다가구 4종, 각 수천 건)은 팀원 공유 저장소
  (`uni-Choi/KB-`, `euna` 브랜치)에서 가져왔다. `filter_jongno.py`(1회성 스크립트, repo에는 미포함)로
  `시군구 == "종로구"` 행만 남기고 최신 거래일 순으로 각 유형당 15건씩 샘플링해
  `data/raw/*_jongno_sample.csv`로 정규화했다.
- **⚠️ "실거래가"는 이미 체결된 과거 거래 내역이지, 지금 계약 가능한 매물 목록이 아니다.** 데모/공모전
  목적상 "이런 조건의 매물이 실제로 존재했다" 근거로 사용하고 있으며, 실 서비스 전환 시에는 현재 임대
  가능한 매물을 제공하는 LH/SH·부동산 플랫폼 API 연동으로 교체해야 한다.
- 관리비(`admin_fee`) 정보가 실거래가 데이터에 없어 전 건 `0`으로 채웠다 — `max_admin_fee` 필터를 항상
  통과한다는 의미이므로, 실제로는 관리비를 이유로 걸러져야 할 매물이 걸러지지 않을 수 있다 (10절).

### 7.1a MVP 아키텍처 vs 실제 서비스 아키텍처 (KB 부동산 API 연동 후)

**지금(MVP)은 매물 데이터가 파이썬 리스트다.** ④ `search_housing_node`가 "SQL형 Hard Filter"라고 부르는
것도 실제 DB 쿼리가 아니라 이 리스트를 파이썬으로 순회하며 조건을 비교하는 것이다.

```mermaid
flowchart LR
    subgraph DATA["매물 데이터 — 파이썬 in-memory 리스트"]
        D1["더미 30건<br/>성북/관악/마포"]
        D2["종로구 실거래가 샘플 60건<br/>data.go.kr 공공데이터"]
    end
    D1 --> ALL[all_listings]
    D2 --> ALL
    ALL --> SQL["④ search_housing_node<br/>파이썬 순회로 조건 비교<br/>(지역·평수·보증금·월세·관리비)"]
    SQL --> EMB["⑤ filter_text_cond_node<br/>로컬 sentence-transformers<br/>임베딩 재정렬 (자유 텍스트만)"]
    EMB --> RESULT[matched_listings]
```

**실제 서비스는 이 데이터 소스를 KB 부동산 제휴 API로 교체하는 것**이 목표다(11절 로드맵). 이때 그래프
구조나 임베딩 재정렬 로직은 바꿀 필요가 없다 — 정형 조건은 파이썬 순회 대신 API 쿼리 파라미터로 넘기고,
API가 이미 걸러서 반환한 후보군 위에 지금과 동일한 임베딩 재정렬만 적용하면 된다.

```mermaid
flowchart LR
    USER["사용자 조건<br/>(지역/평수/보증금/월세 + 자유 텍스트)"] --> API["KB 부동산 제휴 API<br/>정형 조건을 쿼리 파라미터로 전달"]
    API --> CAND["API가 반환한 후보 매물<br/>(수십~수백 건 규모)"]
    CAND --> EMB2["⑤ filter_text_cond_node<br/>동일한 로컬 임베딩 재정렬<br/>(코드 변경 없음)"]
    EMB2 --> RESULT2[matched_listings]
```

즉 바뀌는 건 **④ 단계가 '파이썬 필터링'에서 'API 호출'로 대체되는 것 하나뿐**이고, ⑤ 단계(임베딩 재정렬)와
그래프 전체 흐름(2.2절)은 그대로 유지된다. 벡터DB도 이 시점에 새로 필요해지지 않는다 — API가 반환하는
후보군 자체가 이미 구조화된 소규모 집합이라, 로컬 코사인 유사도 재정렬로 충분하다(SQL 필터 + 임베딩 재정렬
하이브리드 범위를 벗어나지 않는다).

**참고: 벡터DB로 전부 처리하는 버전 (검토했으나 채택하지 않음)**

정형 조건까지 포함해서 매물 전체를 임베딩하고 벡터DB 하나로 유사도 검색을 하는 구조도 이론적으로는 가능하다.
비교를 위해 구조만 남겨둔다.

```mermaid
flowchart LR
    LISTINGS["전체 매물<br/>(지역·평수·보증금까지 텍스트로 변환)"] --> EMB3["임베딩화<br/>(정형+비정형 구분 없이 전부)"]
    EMB3 --> VDB[("벡터DB<br/>Pinecone / Weaviate 등")]
    USER3["사용자 조건<br/>(정형+비정형 전부 하나의 쿼리 임베딩)"] --> VDB
    VDB --> RESULT3["유사도 Top-K<br/>(정형 조건도 '비슷함'으로만 판정)"]
```

**채택하지 않는 이유 두 가지:**
1. **부정확해진다** — 보증금 3,000만원 조건을 벡터 유사도로 판정하면 2,900만원과 3,500만원이 "비슷한 값"으로
   뭉뚱그려질 수 있다. 정형 조건은 원래 정확히 비교 가능한 값이라 SQL형 필터가 항상 더 정확하다.
2. **이 규모에서는 불필요한 인프라다** — 매물이 지금 90건, KB API 연동 이후에도 한 번 검색당 후보는 수백 건
   규모일 것으로 예상된다. 벡터DB(ANN 인덱스)는 수천\~수백만 건급에서 진가를 발휘하는 인프라라, 이 규모에서는
   별도 서비스를 배포/운영하는 비용만 늘어나고 로컬 코사인 유사도 재정렬 대비 이득이 없다.

### 7.2 페르소나 목업 데이터 (`real_data.py`, QA/스모크테스트 전용) — 100명

`load_persona_finance_infos()`가 `data/mock/customer_persona.csv`(팀원 `euna` 브랜치 산출물, 100명 합성
페르소나)를 `FinanceInfo` 100건으로 변환한다. **실 서비스 UI에는 페르소나 선택 기능이 없으므로(1차
리팩터링에서 제거), 이 로더는 화면에 노출되지 않고 개발자가 그래프 전체 흐름을 검증하는 스모크테스트
용도로만 쓴다.**

주요 매핑 규칙:
- `monthly_income` = `연소득_부부합산_만원 / 12` (부부합산 연소득을 월 단위로 근사 환산)
- `liquid_assets` = `보유자산_목돈_만원` 그대로
- `credit_score_band`: CSV에 신용등급 컬럼이 없어 전원 `"보통"` 기본값 (CB사 연동 전까지의 임시 처리, 10절)
- `monthly_recurring_investment` = `0` 고정: `총투자금액_만원`은 누적 목돈이지 매달 얼마씩 적립하는지
  알 수 없어, 억지로 월 단위로 환산하지 않고 `0`으로 두었다. 그 결과 `compare_loan_vs_opportunity_cost()`가
  이 값이 없으면 비교 자체를 생략하도록 짜여 있어(6.11절), 페르소나 100명 전원 자연스럽게 기회비용 비교
  대상에서 빠진다.
- `investment_product_type`: **개인별 실현 수익률(`투자수익률_퍼센트`)은 쓰지 않는다.** 한 사람의 실현
  수익률은 확률적으로 한 번 뽑힌 결과값(`rng.normal` 노이즈)일 뿐 미래 기대수익률의 근거가 될 수 없기
  때문이다. 대신 개인이 실제로 어디에 얼마나 배분했는지(`투자_예금비율/채권비율/국내주식비율/해외주식비율`)는
  신뢰할 수 있는 사실 정보이므로, **네 자산군 중 비중이 가장 큰 카테고리**를 그 사람의 투자 성향으로 보고
  기존 카테고리 평균 기대수익률 테이블(6.12절)에 그대로 매핑한다. 즉 "무엇을 들고 있는가"로는 개인화하되,
  "얼마 벌었었는가"로는 개인화하지 않는다.

---

## 8. 프론트엔드 아키텍처 (`app.py`)

### 8.1 화면 구성
그래프 interrupt에 대응하는 화면 외에, 리포트 화면 안에는 그래프 재실행 없이 `st.session_state.view`
("list"/"detail")만으로 전환하는 화면이 하나 더 있다 (매물 상세 페이지).

| 단계 | 화면 | 대응 interrupt / 전환 방식 |
|---|---|---|
| 0 | 마이데이터 조회(데모) — 고객ID 선택 → 재정 정보 카드 → "이 정보로 시작하기" | 없음 (최초 invoke, `finance_info` 확정) |
| 2 | 예산 추천 확인 + 임차유형/희망금액 | `confirm_budget_and_lease_pref` |
| 3 | 희망 조건 입력 (25개구 다중선택 + 자유 텍스트) | `collect_preference_slots` |
| 7-list | 최종 리포트 — 매물 목록(매칭 + 대출로 커버되는 초과 매물) / no_match | 없음 (END) |
| 7-detail | 매물 1건 상세 리포트 (한 장짜리) | 목록에서 매물 클릭 → `st.session_state.view = "detail"` (그래프 재실행 없음) |

0번 화면은 실 서비스 UI에는 수기 입력 폼을 두지 않는다 — `real_data.py`의 페르소나 100명 중 하나를 골라
그 사람의 `FinanceInfo`를 그대로 초기 State에 넣고 그래프를 시작한다. 이는 MyData 연동 이후의 실제
사용자 경험(본인 인증만 하면 재정 정보는 이미 채워져 있음)을 미리 시뮬레이션한 것이며, 화면에도 "데모용
마이데이터 목업"이라는 사실을 그대로 노출한다 (3.2절의 AI 포지셔닝과 같은 맥락의 정직성 원칙).

### 8.2 매물 상세 페이지 (7-detail) — 그래프 재실행 없는 온디맨드 재계산
목록 화면의 매물 카드(예산 내 매칭 매물이든, 대출로 커버되는 초과 매물이든 동일하게)를 누르면
`st.session_state.detail_target`에 어떤 매물인지 기록하고 `view`를 `"detail"`로 바꿔 `st.rerun()`한다.
상세 페이지는 그래프를 다시 실행하지 않고 `calc_engine.py`의 순수 함수를 **그 매물 하나에 대해서만**
직접 호출해서 렌더링한다:

| 매물 종류 | 호출 함수 |
|---|---|
| 예산 내 매칭 매물 (임차유형=월세) | `decide_wolse_loan_priority(finance_info, listing)` |
| 예산 내 매칭 매물 (임차유형=전세) | `calculate_kb_loan_advantage(listing, preference, finance_info)` |
| 보증금 초과 업셀 매물 | 그래프가 이미 계산해둔 `kb_loan_simulation` 재사용 |
| 월세 초과 업셀 매물 | 그래프가 이미 계산해둔 `wolse_upsell_simulation` 재사용 |

기회비용 비교(6.11절)도 리포트 전체에서 한 번만 계산하던 방식에서, **지금 보고 있는 그 시뮬레이션 기준으로**
`compute_opportunity_cost_for_sim()`이 매번 다시 계산하는 방식으로 바뀌었다 — 여러 매물을 번갈아 눌러봐도
각자 자기 매물의 대출조건에 맞는 비교 결과를 보여준다.

### 8.3 no_match 리포트의 "원클릭 재검색" UX
`suggest_relaxation()`이 반환한 각 제안 옆에 **[적용]** 버튼을 렌더링한다. 클릭 시:
```python
new_preference = {**final_preference, **suggestion["patch"]}
resume_search_with_preference(new_preference)   # update_state(as_node="collect_preference_node") 후 invoke(None, config)
```
"직접 조정해서 다시 검색" 폼(지역/평수/관리비/보증금/월세/자유조건 전체 수기 조정)은 no_match와 매칭 성공
리포트 화면(7-list) 양쪽에 공통으로 제공해, 자동 제안이 없거나 매칭에 성공한 뒤에도 조건을 더 좁혀보고
싶을 때 재정 정보 재입력 없이 바로 재검색할 수 있다.

### 8.4 KB 스타뱅킹 스타일 테마
`inject_kb_theme()`에서 CSS 커스텀 프로퍼티로 디자인 토큰을 정의하고 Streamlit 내부 DOM(`data-testid` 기반)에 적용한다.

| 토큰 | 값 |
|---|---|
| `--kb-accent` (Primary) | `#FFBC00` |
| `--kb-bg` (Background) | `#F4F5F7` |
| `--kb-surface` (Card) | `#FFFFFF` |
| `--kb-text` | `#26282C` |
| `--kb-text-secondary` | `#767B83` |

적용 대상: 배경, 헤딩, `st.metric`(카드화), `st.container(border=True)`(카드화, 매물 카드 등), 버튼(Primary=KB 옐로우 필),
알림 박스, 입력창 라운드 처리(12px), 사이드바, expander(카드화). `.streamlit/config.toml`에도 동일 팔레트를
`[theme]`으로 등록해 Streamlit 자체 위젯 색상까지 일관되게 맞췄다.

> **범위 한계**: Streamlit은 위젯 기반 프레임워크라 방문 요청받은 "메인 홈 대시보드"(자산카드/4x2 퀵메뉴/배너/하단탭)
> 구조를 그대로 재현하지는 않는다. 색상·카드 모양·타이포그래피 등 스타일 언어만 8.1절의 화면들에 이식했다.
> 대시보드형 레이아웃 자체가 필요하면 별도 정적 페이지(현재 디자인 프리뷰로 별도 제작함) 또는 React Native 등
> 컴포넌트 기반 프레임워크로의 전환이 필요하다.

---

## 9. 배포 아키텍처

```
로컬 개발 (VS Code, .venv)
        │ git push
        ▼
GitHub Private Repository (seungjongie/youth-housing-demo, branch: master)
        │ Streamlit GitHub App 연동
        ▼
Streamlit Community Cloud (무료 티어)
        │
        ▼
공개 URL (예: your-app.streamlit.app) — 뷰어 접근 범위는 App Settings → Sharing에서 별도 제어
```

- **저장소 비공개(Private)** + **앱 뷰어 접근 제어(App Settings → Sharing → 특정 이메일만 허용)** 의 2단계로
  공모전 아이디어 노출을 최소화했다.
- 무료 티어 리소스 제약(메모리/빌드시간) 대비 `sentence-transformers`(torch 포함) 의존성이 무거운 편이라,
  빌드 실패 시 CPU 전용 torch 휠 지정 등의 경량화가 필요할 수 있다.
- `MemorySaver`는 인메모리 체크포인터이므로 **앱이 재시작(재배포/슬립 후 웨이크업)되면 진행 중인 세션이 초기화**된다.
  실 서비스 전환 시 Redis/Postgres 등 영속 체크포인터로 교체가 필요하다 (12절).

---

## 10. 알려진 한계 및 디스클레이머

| 항목 | 현재 상태 | 영향 |
|---|---|---|
| 매물 데이터 | 더미 30건(성북/관악/마포) + 실거래가 60건(종로구, 7.1절) | 그 외 21개구는 "매물 준비 중" 안내만 가능 |
| 실거래가 데이터의 성격 | 이미 체결된 과거 거래 내역 (7.1절) | "현재 계약 가능한 매물"이 아니라 "존재했던 조건" 근거로만 사용 |
| 매물 관리비 데이터 | 종로구 실거래가 매물은 전 건 `admin_fee=0` (7.1절) | 관리비 상한 필터가 사실상 항상 통과됨 |
| 페르소나 신용등급 | CSV에 없어 전원 `"보통"` 기본값 (7.2절) | 페르소나 스모크테스트의 대출 금리 결과가 다소 낙관/보수적으로 쏠릴 수 있음 |
| 자치구 인접 데이터 | 실제 경계 폴리곤 계산값 (7절) | 해소됨 — 2015년 기준 GeoJSON이지만 자치구 경계 자체가 고정이라 정확도 문제 없음 |
| 비정형 조건 부정 처리 | 정규식 키워드 매칭 | "반지하는 별로예요" 같은 트리거 단어가 없는 완곡한 부정 표현은 못 잡음 |
| 임베딩 모델 | 로컬 sentence-transformers | Voyage AI 등 상용 API 대비 미묘한 의미 차이 포착력은 낮을 수 있음 |
| 기회비용 비교 | 세전, 수수료/세금/중도해지 페널티 미반영, 단리 근사 | 정밀 재무 자문이 아닌 참고용 지표 |
| 신용등급 우대금리 규칙 | 임의 규칙(우수 100%/양호 50%/보통 0%) | 실제 은행 심사 기준과 다를 수 있음 |
| 체크포인터 | 인메모리(`MemorySaver`) | 서버 재시작 시 세션 유실 |

---

## 11. 향후 로드맵

1. **MyData 연동**: `monthly_income/monthly_expense/liquid_assets/credit_score_band/monthly_recurring_investment/
   existing_debt_monthly_payment` 등 TODO 마킹된 필드를 실제 MyData API 연동으로 자동 채움.
2. **투자 포트폴리오 실측 수익률**: 카테고리 평균 테이블(6.12절)을 MyData 포트폴리오 연동 기반 실측치로 교체.
3. **실매물 데이터 연동**: KB 부동산 제휴 API로 `data.py`/`real_data.py`의 더미+실거래가 샘플 데이터 교체.
   정형 조건(지역/평수/보증금)은 API 쿼리 파라미터로 위임하고, 비정형 취향 임베딩 재정렬(⑤ 단계)은 코드
   변경 없이 그대로 유지 — 아키텍처는 바뀌지 않고 데이터 소스만 교체된다 (7.1a절 두 구조도 참고).
4. **자치구 경계 데이터 정밀화**: `regions.py`의 근사 인접 매핑을 실제 행정구역 경계 데이터로 교체 (팀원 작업 진행 중).
5. **영속 체크포인터 전환**: `MemorySaver` → Redis/Postgres 기반으로 교체해 세션 영속성 확보.
6. **임베딩 고도화**: 부정어 처리 규칙의 형태소 분석기 기반 정교화, 또는 Voyage AI 등 상용 임베딩으로 업그레이드 검토.
7. **UI 고도화**: 필요 시 대시보드형 홈 화면을 별도 프론트엔드(React Native 등)로 분리 구현.
