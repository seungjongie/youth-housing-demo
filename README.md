# 청년 주거 금융 도우미 - Streamlit + LangGraph 데모

## 실행 방법
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 구성
- `models.py`      : State 스키마(ChatAgentState) + 대출상품 상수 테이블
- `calc_engine.py` : 문서 섹션 2 전체 계산/판정 로직 (순수 파이썬, LLM 미개입)
- `data.py`        : TEST_PERSONAS 5종 + 더미 매물 30건
- `graph.py`       : LangGraph StateGraph (interrupt 2곳: 예산/임차유형 확인, 조건 슬롯필링)
- `app.py`         : Streamlit 프론트엔드 (그래프를 Command(resume=...)로 구동)

## 흐름
페르소나 선택 → ①재정 확인/②예산 확인·임차유형 interrupt → ③조건 슬롯필링 interrupt
→ ④SQL Hard Filter → ⑤Semantic Filter → ⑥a 매칭+업셀 2갈래 / ⑥b 조건완화 재검색(1회) → ⑥c Fallback
→ ⑦최종 리포트

## 검증 완료 사항
- 첫 invoke 시 finance_info 기반으로 recommend_budget_node에서 interrupt 발생 확인
- Command(resume=...) 로 collect_preference_node 진입 및 슬롯필링 interrupt 확인
- 매칭 성공 케이스: case1_kb_match_node → 보증금 업셀(전세자금대출) + 월세대출 동시 산출 확인
- 매칭 실패 케이스: case2_kb_expand_node 재검색 1회(retry_count 0→1→2) 후 case2b_fallback_node → no_match 리포트 확인

## 참고
- 이번 구현은 실제 LLM 자연어 파싱 노드 대신 Streamlit 폼으로 구조화 입력을 받습니다
  (문서의 "LLM 자연어 파싱" 역할을 폼 입력으로 대체, 계산 엔진 자체는 문서 스펙 그대로 구현).
- 시맨틱 매칭(`compute_semantic_match_score`)은 문서 명시대로 현재 Placeholder(항상 1.0)입니다.
- 매물/자산 데이터는 문서의 TEST_PERSONAS + 더미 매물(서울 성북구/관악구/마포구, 30건)을 사용합니다.
