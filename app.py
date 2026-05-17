import streamlit as st
import pandas as pd
import plotly.express as px

# --- PAGE SETUP ---
st.set_page_config(page_title="Woman Safety Analysis", layout="wide")

# --- LOAD DATA ---
@st.cache_data
def load_data():
    df = pd.read_csv('crimes_against_women_2001-2014.csv')
    df['STATE/UT'] = df['STATE/UT'].str.upper()
    return df[df['DISTRICT'] != 'TOTAL']

df = load_data()

# --- DARK THEME CSS (LIKE YOUR IMAGE) ---
st.markdown("""
<style>

/* ===== BACKGROUND ===== */
.stApp {
    background: linear-gradient(135deg, #0a0f2c, #1a1f4d, #3b0a45);
    color: white;
}

/* ===== TITLE BOX ===== */
.title-box {
    border: 1px solid rgba(255,255,255,0.2);
    border-radius: 12px;
    padding: 15px;
    background: rgba(255,255,255,0.05);
    backdrop-filter: blur(10px);
    margin-bottom: 20px;
}

/* ===== DROPDOWN ===== */
div[data-baseweb="select"] {
    background-color: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.2) !important;
    border-radius: 8px;
}
div[data-baseweb="select"] * {
    color: white !important;
}

/* ===== CARDS ===== */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255, 255, 255, 0.05) !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    border-radius: 15px !important;
    padding: 20px !important;
    backdrop-filter: blur(12px);
    box-shadow: 0px 4px 20px rgba(0,0,0,0.4);
}

/* ===== KPI TEXT ===== */
div[data-testid="stMetricValue"] {
    color: white !important;
    font-weight: 900 !important;
    font-size: 28px !important;
}
div[data-testid="stMetricLabel"] {
    color: rgba(255,255,255,0.7) !important;
}

/* ===== HEADINGS ===== */
h1, h2, h3, h4 {
    color: white !important;
    text-align: center;
}

</style>
""", unsafe_allow_html=True)

# --- HEADER ---
st.markdown("<div class='title-box'><h1>Woman Safety Analysis</h1></div>", unsafe_allow_html=True)

# --- FILTERS ---
col_f1, col_f2 = st.columns(2)

with col_f1:
    years = ["All"] + sorted(df['Year'].unique().tolist())
    sel_year = st.selectbox("Year", years)

with col_f2:
    states = ["All"] + sorted(df['STATE/UT'].unique().tolist())
    sel_state = st.selectbox("STATE/UT", states)

# --- FILTER LOGIC ---
filt_df = df.copy()
if sel_year != "All":
    filt_df = filt_df[filt_df['Year'] == sel_year]

if sel_state != "All":
    filt_df = filt_df[filt_df['STATE/UT'] == sel_state]

# --- KPI CARDS ---
st.markdown("<br>", unsafe_allow_html=True)
k1, k2, k3, k4 = st.columns(4)

def kpi_card(title, value):
    st.markdown(f"""
    <div style="
        text-align:center;
        height:120px;
        display:flex;
        flex-direction:column;
        justify-content:center;
        align-items:center;
    ">
        <div style="font-size:32px; font-weight:800;">{value}</div>
        <div style="font-size:14px; color:#6b7280;">{title}</div>
    </div>
    """, unsafe_allow_html=True)

with k1:
    with st.container(border=True):
        kpi_card("Sum of Rape", "386K")

with k2:
    with st.container(border=True):
        kpi_card("Sum of Kidnapping", "498K")

with k3:
    with st.container(border=True):
        kpi_card("Sum of Assault", "767K")

with k4:
    with st.container(border=True):
        kpi_card("Sum of Dowry", "126K")

# --- CHART STYLE ---
def apply_theme_chart(fig):
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        legend=dict(font=dict(color='white'))
    )

    fig.update_xaxes(
        tickfont=dict(color='white'),
        gridcolor='rgba(255,255,255,0.1)'
    )

    fig.update_yaxes(
        tickfont=dict(color='white'),
        gridcolor='rgba(255,255,255,0.1)'
    )

    return fig

colors = [
    "#3b82f6",  # blue
    "#6366f1",  # indigo
    "#ec4899",  # pink
    "#f59e0b"   # orange
]

# --- ROW 2 ---
col_left, col_right = st.columns([1, 2])

# DONUT
with col_left:
    with st.container(border=True):
        st.markdown("<h4>Number Of Crimes</h4>", unsafe_allow_html=True)

        crime_sums = [
            filt_df['Rape'].sum(),
            filt_df['Kidnapping and Abduction'].sum(),
            filt_df['Assault on women with intent to outrage her modesty'].sum(),
            filt_df['Dowry Deaths'].sum()
        ]

        fig_donut = px.pie(
            values=crime_sums,
            names=["Rape", "Kidnap", "Assault", "Dowry"],
            hole=0.6,
            color_discrete_sequence=colors
        )

        fig_donut = apply_theme_chart(fig_donut)
        fig_donut.update_layout(height=350)

        st.plotly_chart(fig_donut, use_container_width=True)

# BAR CHART
with col_right:
    with st.container(border=True):
        st.markdown("<h4>Top State</h4>", unsafe_allow_html=True)

        state_data = filt_df.groupby('STATE/UT').sum().reset_index().sort_values('Rape').tail(10)

        fig_bar = px.bar(
            state_data,
            y='STATE/UT',
            x=[
                'Rape',
                'Kidnapping and Abduction',
                'Dowry Deaths',
                'Assault on women with intent to outrage her modesty'
            ],
            orientation='h',
            color_discrete_sequence=colors
        )

        fig_bar = apply_theme_chart(fig_bar)
        fig_bar.update_layout(height=350)

        st.plotly_chart(fig_bar, use_container_width=True)

# --- ROW 3 ---
with st.container(border=True):
    st.markdown("<h4>Crime Trends Over Time</h4>", unsafe_allow_html=True)

    trend_data = filt_df.groupby('Year').sum().reset_index()

    fig_line = px.line(
        trend_data,
        x='Year',
        y=[
            'Rape',
            'Kidnapping and Abduction',
            'Dowry Deaths',
            'Assault on women with intent to outrage her modesty'
        ],
        color_discrete_sequence=colors
    )

    fig_line = apply_theme_chart(fig_line)
    fig_line.update_layout(height=400)

    st.plotly_chart(fig_line, use_container_width=True)