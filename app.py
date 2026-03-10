import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# ─────────────────────────────────────────
# 0. 페이지 설정
# ─────────────────────────────────────────
st.set_page_config(page_title='서울 아파트 분석',page_icon='icon.png',layout='wide')
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# ─────────────────────────────────────────
# 1. 사이드바 (파일 업로드 먼저!)
# ─────────────────────────────────────────
st.sidebar.title('서울 아파트 분석')
page = st.sidebar.radio('페이지 선택', ['대시보드', '가격 예측', '데이터'])
uploaded = st.sidebar.file_uploader('CSV 파일 업로드', type='csv')

if not uploaded:
    st.info('왼쪽 사이드바에서 CSV 파일을 업로드하세요.')
    st.stop()

# ─────────────────────────────────────────
# 2. 데이터 로드
# ─────────────────────────────────────────
@st.cache_data
def load_data(file_bytes: bytes) -> pd.DataFrame:
    import io
    try:
        df = pd.read_csv(io.BytesIO(file_bytes), encoding='utf-8-sig')
    except Exception:
        df = pd.read_csv(io.BytesIO(file_bytes), encoding='cp949')

    # 영어 -> 한국어 컬럼 변환
    rename_map = {
        'dealAmount' : '거래금액',
        'excluUseAr' : '전용면적',
        'buildYear'  : '건축년도',
        'floor'      : '층',
        'dealMonth'  : '월',
        'dealYear'   : '년',
        'dealDay'    : '일',
        'aptNm'      : '아파트',
        'umdNm'      : '법정동',
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # 수치형 변환
    for col in ['거래금액', '전용면적', '층', '건축년도', '월']:
        if col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].astype(str).str.replace(',', '').str.strip()
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # 파생변수
    df['건물나이'] = 2024 - df['건축년도']
    df['㎡당가격'] = (df['거래금액'] / df['전용면적']).round(1)
    df['평당가격']  = (df['거래금액'] / (df['전용면적'] / 3.3058)).round(1)
    df['고층여부'] = (df['층'] >= 15).astype(int)
    df['신축여부'] = (df['건물나이'] <= 10).astype(int)

    return df

file_bytes = uploaded.read()
df = load_data(file_bytes)

# ─────────────────────────────────────────
# 3. 모델 학습
# ─────────────────────────────────────────
@st.cache_resource
def train_model(_df: pd.DataFrame):
    le = LabelEncoder()
    d = _df.copy()
    d['자치구코드'] = le.fit_transform(d['자치구'].astype(str))

    feats = ['전용면적', '건축년도', '층', '월', '건물나이', '고층여부', '신축여부', '자치구코드']
    dm = d[feats + ['거래금액']].dropna()
    X = dm[feats]
    y = dm['거래금액']

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    model = GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X_tr, y_tr)

    y_pred = model.predict(X_te)
    r2  = round(r2_score(y_te, y_pred), 4)
    mae = round(mean_absolute_error(y_te, y_pred), 1)
    return model, le, feats, r2, mae

with st.spinner('모델 학습 중...'):
    model, le, features, r2, mae = train_model(df)

# ─────────────────────────────────────────
# 4. 대시보드
# ─────────────────────────────────────────
if page == '대시보드':
    st.title('대시보드')

    c1, c2, c3 = st.columns(3)
    with c1:
        months = sorted(df['월'].dropna().unique().tolist())
        sel_months = st.multiselect('거래월', months, default=months)
    with c2:
        districts = sorted(df['자치구'].dropna().unique().tolist())
        sel_dist = st.multiselect('자치구', districts, default=districts)
    with c3:
        pmin, pmax = int(df['거래금액'].min()), int(df['거래금액'].max())
        sel_range = st.slider('가격 범위 (만원)', pmin, pmax, (pmin, pmax), step=1000)

    fdf = df[
        df['월'].isin(sel_months) &
        df['자치구'].isin(sel_dist) &
        df['거래금액'].between(*sel_range)
    ]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric('거래 건수',     f"{len(fdf):,}건")
    k2.metric('평균 거래금액', f"{fdf['거래금액'].mean():,.0f}만원")
    k3.metric('중앙 거래금액', f"{fdf['거래금액'].median():,.0f}만원")
    k4.metric('평균 전용면적', f"{fdf['전용면적'].mean():.1f}㎡")

    st.markdown('---')
    col1, col2 = st.columns(2)

    with col1:
        st.subheader('자치구별 중앙 거래금액')
        gu = fdf.groupby('자치구')['거래금액'].median().sort_values()
        fig, ax = plt.subplots(figsize=(6, 7))
        ax.barh(gu.index, gu.values / 10000, color='steelblue')
        ax.set_xlabel('중앙 거래금액 (억원)')
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with col2:
        st.subheader('월별 평균 거래금액')
        mon = fdf.groupby('월')['거래금액'].mean()
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(mon.index, mon.values / 10000, marker='o', color='steelblue')
        ax.set_xlabel('월'); ax.set_ylabel('평균 거래금액 (억원)')
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    st.subheader('전용면적 vs 거래금액')
    samp = fdf.sample(min(3000, len(fdf)), random_state=42)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.scatter(samp['전용면적'], samp['거래금액'] / 10000, alpha=0.3, s=8, color='steelblue')
    ax.set_xlabel('전용면적 (㎡)'); ax.set_ylabel('거래금액 (억원)')
    plt.tight_layout()
    st.pyplot(fig); plt.close()

# ─────────────────────────────────────────
# 5. 가격 예측
# ─────────────────────────────────────────
elif page == '가격 예측':
    st.title('아파트 가격 예측')
    st.caption(f'모델: GradientBoosting  |  R2: {r2}  |  MAE: {mae:,.0f}만원')

    c1, c2 = st.columns(2)
    with c1:
        sel_gu    = st.selectbox('자치구', sorted(df['자치구'].dropna().unique()))
        sel_area  = st.number_input('전용면적 (㎡)', 10.0, 300.0, 84.0, 0.1)
        sel_floor = st.number_input('층', 1, 70, 10)
    with c2:
        sel_year  = st.number_input('건축년도', 1970, 2024, 2010)
        sel_month = st.selectbox('거래월', list(range(1, 13)))

    if st.button('예측하기', type='primary'):
        age = 2024 - sel_year
        inp = pd.DataFrame([{
            '전용면적': sel_area, '건축년도': sel_year, '층': sel_floor,
            '월': sel_month, '건물나이': age,
            '고층여부': int(sel_floor >= 15), '신축여부': int(age <= 10),
            '자치구코드': le.transform([sel_gu])[0],
        }])
        pred = model.predict(inp)[0]

        r1, r2c, r3, r4 = st.columns(4)
        r1.metric('예측 거래금액', f'{pred:,.0f}만원')
        r2c.metric('억원 환산',    f'{pred/10000:.2f}억원')
        r3.metric('㎡당 가격',     f'{pred/sel_area:,.0f}만원')
        r4.metric('평당 가격',     f'{pred/(sel_area/3.3058):,.0f}만원')

# ─────────────────────────────────────────
# 6. 데이터
# ─────────────────────────────────────────
elif page == '데이터':
    st.title('데이터')
    st.subheader('상위 200행')
    st.dataframe(df.head(200), use_container_width=True)
    st.subheader('전체 통계')
    st.dataframe(df.describe().round(2), use_container_width=True)
