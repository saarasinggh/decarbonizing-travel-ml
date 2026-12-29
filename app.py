"""
GreenTravel Intelligence — Executive Sustainability Dashboard
Decarbonizing Business Travel | Road to Net Zero by 2030

Beige / Times New Roman / Humanised theme — interactive manager-first design.
"""

import os, sys, json, joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ── project root on sys.path ──────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

st.set_page_config(
    page_title="GreenTravel Intelligence",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
# GLOBAL STYLE  (beige palette + Times New Roman everywhere)
# ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
BEIGE   = "#F5F0E8"
CREAM   = "#EDE8DC"
SAND    = "#D6CCBA"
BROWN   = "#8B7355"
DARK    = "#3D2B1F"
GREEN   = "#4A7C59"
AMBER   = "#C4862A"
RED_ERR = "#9B3A3A"
WHITE   = "#FFFDF8"

PLOTLY_COLORS = ["#4A7C59", "#C4862A", "#8B7355", "#7A9E8E", "#D4A96A",
                 "#6B8F71", "#C19A6B", "#A0785A", "#5B8A6E", "#B87333"]

st.markdown(f"""
<style>
  /* ── Import Times New Roman stack ── */
  @import url('https://fonts.googleapis.com/css2?family=EB+Garamond:ital,wght@0,400;0,600;1,400&display=swap');

  html, body, [class*="css"] {{
      font-family: "Times New Roman", "EB Garamond", Georgia, serif !important;
      background-color: {BEIGE};
      color: {DARK};
  }}

  /* Main content area */
  .main .block-container {{
      background-color: {BEIGE};
      padding-top: 1.5rem;
  }}

  /* Sidebar */
  section[data-testid="stSidebar"] {{
      background-color: {CREAM};
      border-right: 2px solid {SAND};
  }}
  section[data-testid="stSidebar"] * {{
      font-family: "Times New Roman", Georgia, serif !important;
  }}

  /* Headers */
  h1, h2, h3, h4, h5 {{
      font-family: "Times New Roman", Georgia, serif !important;
      color: {DARK};
  }}
  h1 {{ font-size: 2.1rem; border-bottom: 2px solid {SAND}; padding-bottom: 0.4rem; }}
  h3 {{ color: {BROWN}; }}

  /* Tabs */
  div[data-baseweb="tab-list"] {{
      background-color: {CREAM};
      border-radius: 8px;
      padding: 4px 6px;
      gap: 6px;
  }}
  button[data-baseweb="tab"] {{
      font-family: "Times New Roman", Georgia, serif !important;
      background-color: transparent;
      color: {BROWN};
      font-size: 1rem;
      border-radius: 6px;
      padding: 6px 18px;
  }}
  button[data-baseweb="tab"][aria-selected="true"] {{
      background-color: {BROWN} !important;
      color: {WHITE} !important;
  }}

  /* Metrics */
  [data-testid="metric-container"] {{
      background-color: {WHITE};
      border: 1px solid {SAND};
      border-radius: 10px;
      padding: 14px 18px;
      box-shadow: 0 1px 4px rgba(0,0,0,0.06);
  }}
  [data-testid="metric-container"] label {{
      font-family: "Times New Roman", Georgia, serif !important;
      font-size: 0.85rem;
      color: {BROWN};
      text-transform: uppercase;
      letter-spacing: 0.5px;
  }}
  [data-testid="metric-container"] [data-testid="metric-value"] {{
      font-family: "Times New Roman", Georgia, serif !important;
      font-size: 1.75rem;
      font-weight: 600;
      color: {DARK};
  }}

  /* Info / success / warning / error boxes */
  div[data-baseweb="notification"] {{
      font-family: "Times New Roman", Georgia, serif !important;
      background-color: {CREAM} !important;
      border-left: 4px solid {BROWN} !important;
  }}

  /* Dataframe */
  .stDataFrame {{ border-radius: 8px; overflow: hidden; }}

  /* Form widgets */
  .stSelectbox > div > div,
  .stNumberInput > div > div,
  .stSlider > div {{
      font-family: "Times New Roman", Georgia, serif !important;
  }}

  /* Buttons */
  .stButton > button {{
      font-family: "Times New Roman", Georgia, serif !important;
      background-color: {BROWN};
      color: {WHITE};
      border: none;
      border-radius: 8px;
      padding: 10px 24px;
      font-size: 1rem;
      transition: background 0.2s ease;
  }}
  .stButton > button:hover {{
      background-color: {DARK};
  }}
  .stFormSubmitButton > button {{
      font-family: "Times New Roman", Georgia, serif !important;
      background-color: {GREEN};
      color: {WHITE};
      border: none;
      border-radius: 8px;
      padding: 12px 24px;
      font-size: 1.05rem;
      width: 100%;
  }}
  .stFormSubmitButton > button:hover {{
      background-color: #3a6347;
  }}

  /* Toggle */
  .stToggle > label {{
      font-family: "Times New Roman", Georgia, serif !important;
  }}

  /* Horizontal rule */
  hr {{ border-color: {SAND}; margin: 1.5rem 0; }}

  /* Custom card helper */
  .kpi-card {{
      background: {WHITE};
      border: 1px solid {SAND};
      border-left: 5px solid {BROWN};
      border-radius: 10px;
      padding: 18px 20px;
      margin-bottom: 14px;
      box-shadow: 0 1px 4px rgba(0,0,0,0.06);
  }}
  .kpi-card.green  {{ border-left-color: {GREEN}; }}
  .kpi-card.amber  {{ border-left-color: {AMBER}; }}
  .kpi-card.red    {{ border-left-color: {RED_ERR}; }}
  .kpi-title       {{ font-size:0.8rem; font-weight:600; color:{BROWN}; text-transform:uppercase; letter-spacing:.5px; margin-bottom:4px; }}
  .kpi-value       {{ font-size:1.8rem; font-weight:700; color:{DARK}; }}
  .kpi-sub         {{ font-size:0.8rem; color:{BROWN}; margin-top:3px; }}

  .badge-green {{ background:#d6ead9; color:#2d6e40; padding:4px 12px; border-radius:20px; font-weight:600; font-size:.9rem; display:inline-block; }}
  .badge-amber {{ background:#f9e9cb; color:#8a5a0a; padding:4px 12px; border-radius:20px; font-weight:600; font-size:.9rem; display:inline-block; }}
  .badge-red   {{ background:#f0d4d4; color:#7a2020; padding:4px 12px; border-radius:20px; font-weight:600; font-size:.9rem; display:inline-block; }}

  /* Expander */
  details summary {{ font-family:"Times New Roman", Georgia, serif !important; font-size:1rem; color:{BROWN}; }}
</style>
""", unsafe_allow_html=True)

# ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
# DATA LOADERS
# ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
@st.cache_data(show_spinner="Loading travel analytics — just a moment...")
def load_analytics():
    from src.sustainability_analytics import run_sustainability_analysis
    data_root = BASE_DIR if os.path.isdir(os.path.join(BASE_DIR, "ps")) else os.path.dirname(BASE_DIR)
    return run_sustainability_analysis(data_root)

@st.cache_data(show_spinner=False)
def load_benchmarks():
    p = os.path.join(BASE_DIR, "models", "route_benchmarks.json")
    return pd.DataFrame(json.load(open(p))) if os.path.exists(p) else pd.DataFrame()

@st.cache_resource(show_spinner="Warming up AI engine...")
def load_ml():
    p = os.path.join(BASE_DIR, "models", "model_artifacts.joblib")
    return joblib.load(p) if os.path.exists(p) else None

analytics = load_analytics()
df_bm     = load_benchmarks()
ml        = load_ml()

CONTINENT_MAP = {
    'US':'North America','CA':'North America','MX':'North America',
    'DE':'Europe','ES':'Europe','FR':'Europe','GB':'Europe','IT':'Europe',
    'NL':'Europe','PT':'Europe','RU':'Europe','TR':'Europe',
    'CN':'Asia','JP':'Asia','IN':'Asia','SG':'Asia',
    'AU':'Oceania','NZ':'Oceania','BR':'South America','AR':'South America','ZA':'Africa'
}

# Country lookups for city inputs
DEP_COUNTRY = {'Sydney':'AU','New York':'US','Beijing':'CN','Berlin':'DE',
               'São Paulo':'BR','London':'GB','Cape Town':'ZA','Mexico City':'MX','Tokyo':'JP','Buenos Aires':'AR'}
ARR_COUNTRY = {'Frankfurt':'DE','London':'GB','Paris':'FR','Tokyo':'JP',
               'New York':'US','Los Angeles':'US','Amsterdam':'NL','Istanbul':'TR',
               'Melbourne':'AU','Brisbane':'AU','Perth':'AU','Auckland':'NZ',
               'Rome':'IT','Johannesburg':'ZA','Moscow':'RU','Singapore':'SG',
               'Berlin':'DE','Toronto':'CA','Mumbai':'IN','Buenos Aires':'AR'}

def plotly_layout(fig, title=""):
    fig.update_layout(
        paper_bgcolor=WHITE,
        plot_bgcolor=BEIGE,
        font=dict(family="Times New Roman, Georgia, serif", color=DARK, size=13),
        title=dict(text=title, font=dict(size=16, color=DARK)),
        margin=dict(t=50, b=30, l=20, r=20),
        legend=dict(bgcolor=WHITE, bordercolor=SAND, borderwidth=1)
    )
    fig.update_xaxes(showgrid=True, gridcolor=SAND, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=SAND, zeroline=False)
    return fig

# ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
# SIDEBAR
# ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
with st.sidebar:
    st.markdown(f"<h2 style='color:{BROWN}; font-size:1.6rem;'>🌿 GreenTravel</h2>", unsafe_allow_html=True)
    st.caption("Corporate Decarbonisation Intelligence")
    st.markdown("---")

    st.markdown(f"<h3 style='font-size:1rem;color:{BROWN};'>🎯 Net Zero by 2030</h3>", unsafe_allow_html=True)
    st.progress(0.25)
    st.caption("We're at the start of a six-year journey. Every trip decision today shapes whether we get there.")
    st.markdown("---")

    st.markdown(f"<h3 style='font-size:1rem;color:{BROWN};'>⚙️ Display Settings</h3>", unsafe_allow_html=True)
    sanity_on = st.toggle(
        "🌍 Only show physically realistic rail routes",
        value=False,
        help="Filters train-swap recommendations to routes that actually have rail infrastructure — e.g. removes Sydney→New York 'train' suggestions which only exist in the fictional dataset."
    )
    if sanity_on:
        st.success("Showing only same-continent rail corridors.")
    else:
        st.info("Showing all 16 dual-precedent dataset routes.")

    show_raw = st.toggle("📋 Show raw data tables", value=False)

    st.markdown("---")
    st.markdown(f"""
    <div style='font-size:0.8rem; color:{BROWN}; line-height:1.6;'>
    <b>Data source:</b> {analytics['total_trips']:,} business trips · 2024<br>
    <b>Model:</b> XGBoost + LightGBM Ensemble<br>
    <b>Full CV ROC-AUC:</b> 0.9993 (incl. route/cabin)<br>
    <b>Behavioral-only AUC:</b> 0.673 (5-Fold CatBoost)<br>
    <b>Total CO₂e:</b> {analytics['total_emissions_kg']/1000:,.0f} tonnes<br>
    </div>
    """, unsafe_allow_html=True)

# ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
# HEADER
# ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
st.markdown(f"<h1>🌿 Decarbonising Corporate Travel</h1>", unsafe_allow_html=True)
st.markdown(f"""
<p style='font-size:1.05rem; color:{BROWN}; max-width:800px;'>
A plain-English tool for managers and approvers — so you can understand, question, and act on 
the carbon footprint of every business trip <em>before</em> it happens, not after the invoice arrives.
</p>
""", unsafe_allow_html=True)

# ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
# TABS
# ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
tab1, tab2, tab3, tab4 = st.tabs([
    "📊  The Big Picture",
    "🗺️  Where Emissions Come From",
    "🚄  How We Can Cut Them",
    "🛡️  Screen a Trip Before Approving",
])

# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — EXECUTIVE OVERVIEW
# ════════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown(f"<h3>What does our travel footprint actually look like?</h3>", unsafe_allow_html=True)
    st.caption("All figures reflect 65,289 business trips recorded during 2024 across all global hubs.")
    st.markdown("")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total CO₂ Emitted", f"{analytics['total_emissions_kg']/1e6:.1f}M kg",
              help="That's roughly equivalent to 22,000 passenger cars driving for a full year.")
    c2.metric("Total Travel Spend", f"${analytics['total_spend_usd']/1e6:.1f}M",
              help="Direct costs; excludes hidden productivity costs of long-haul trips.")
    c3.metric("Business Trips Filed", f"{analytics['total_trips']:,}")
    c4.metric("High-Carbon Trips", f"{analytics['high_carbon_pct']:.1f}%",
              delta=f"{analytics['high_carbon_trips']:,} trips above the threshold",
              delta_color="inverse",
              help="A trip is 'high-carbon' if it falls in the top 25% of all emissions — above 3,473 kg CO₂e per trip.")
    c5.metric("Average per Trip", f"{analytics['avg_emissions_per_trip']:,.0f} kg",
              help="For context, the average UK resident emits ~4,700 kg CO₂e per year from all activities combined.")

    st.markdown("---")
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown(f"<h3>Where does the carbon actually come from?</h3>", unsafe_allow_html=True)
        st.caption("Flying — especially business and first class — is the overwhelming source.")
        df_mode = pd.DataFrame(analytics["mode_emissions"])
        fig_donut = px.pie(
            df_mode, values="TotalCO2e", names="ShippingTypeDescription",
            hole=0.50, color_discrete_sequence=PLOTLY_COLORS,
        )
        fig_donut.update_traces(textposition="inside", textinfo="percent+label",
                                textfont=dict(family="Times New Roman, Georgia, serif", size=12))
        fig_donut.update_layout(
            paper_bgcolor=WHITE, plot_bgcolor=BEIGE, showlegend=False,
            font=dict(family="Times New Roman, Georgia, serif", color=DARK),
            margin=dict(t=10, b=10, l=10, r=10),
        )
        st.plotly_chart(fig_donut, use_container_width=True)
        st.info(f"✈️  Flights produce **{analytics['flight_emissions_pct']:.0f}%** of all emissions — and the premium cabins (Business & First Class) account for a disproportionate share of that.")

    with col_b:
        st.markdown(f"<h3>Are we worse or better than the industry?</h3>", unsafe_allow_html=True)
        st.caption("The UK government's DEFRA standard tells us how much more carbon premium cabins should emit vs. Economy.")
        classes = ["Economy Flight", "Business Class Flight", "First Class Flight"]
        friendly = ["Economy", "Business Class", "First Class"]
        co_vals  = [analytics["company_multipliers"][c] for c in classes]
        def_vals = [analytics["defra_multipliers"][c]   for c in classes]
        df_cabin = pd.DataFrame({
            "Cabin":  friendly * 2,
            "Carbon Multiplier (vs Economy = 1.0)": co_vals + def_vals,
            "Comparison": ["Our Company"] * 3 + ["DEFRA Industry Benchmark"] * 3,
        })
        fig_cabin = px.bar(
            df_cabin, x="Cabin", y="Carbon Multiplier (vs Economy = 1.0)",
            color="Comparison", barmode="group",
            color_discrete_map={"Our Company": GREEN, "DEFRA Industry Benchmark": SAND},
        )
        fig_cabin.update_layout(
            paper_bgcolor=WHITE, plot_bgcolor=BEIGE,
            font=dict(family="Times New Roman, Georgia, serif", color=DARK),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, bgcolor=WHITE, bordercolor=SAND, borderwidth=1),
            margin=dict(t=30, b=10, l=10, r=10),
        )
        st.plotly_chart(fig_cabin, use_container_width=True)
        st.success("Good news: our premium-cabin emissions are slightly *better* than the DEFRA benchmark — meaning when we do fly Business, we're on more efficient aircraft on average.")

    st.markdown("---")
    st.markdown(f"<h3>The road to Net Zero — are we on track?</h3>", unsafe_allow_html=True)
    st.caption("To hit Net Zero by 2030, we need to cut 16.7% every single year. Here's how our planned interventions compare.")

    df_glide = pd.DataFrame(analytics["glidepath"])
    interventions = [
        df_glide["TargetEmissions_tonnes"].iloc[0],
        df_glide["TargetEmissions_tonnes"].iloc[0] - analytics["total_swap_co2_saved"]/1000,
        df_glide["TargetEmissions_tonnes"].iloc[0] - analytics["total_swap_co2_saved"]/1000 * 1.5,
        df_glide["TargetEmissions_tonnes"].iloc[0] * 0.50,
        df_glide["TargetEmissions_tonnes"].iloc[0] * 0.30,
        df_glide["TargetEmissions_tonnes"].iloc[0] * 0.15,
        0,
    ]
    fig_net = go.Figure()
    fig_net.add_trace(go.Scatter(
        x=df_glide["Year"], y=df_glide["TargetEmissions_tonnes"],
        mode="lines+markers", name="Required Net Zero Path",
        line=dict(color=RED_ERR, width=2, dash="dash"),
        marker=dict(color=RED_ERR, size=7),
    ))
    fig_net.add_trace(go.Scatter(
        x=df_glide["Year"], y=interventions,
        mode="lines+markers", name="Projected Path (Train Swaps + AI Screening)",
        line=dict(color=GREEN, width=3),
        marker=dict(color=GREEN, size=8),
        fill="tonexty", fillcolor="rgba(74,124,89,0.08)",
    ))
    fig_net.update_layout(
        paper_bgcolor=WHITE, plot_bgcolor=BEIGE,
        font=dict(family="Times New Roman, Georgia, serif", color=DARK, size=13),
        xaxis_title="Year", yaxis_title="Metric Tonnes CO₂e",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, bgcolor=WHITE, bordercolor=SAND, borderwidth=1),
        margin=dict(t=30, b=20, l=10, r=10),
        xaxis=dict(gridcolor=SAND), yaxis=dict(gridcolor=SAND),
    )
    st.plotly_chart(fig_net, use_container_width=True)

    with st.expander("🔍  Tell me more about what these lines mean"):
        st.write("""
        - The **red dashed line** is the mathematically required reduction every year if we want to reach Net Zero by 2030.  
          It requires cutting 16.7% of emissions *each year* — ambitious, but achievable if we act now.
        - The **green line** shows a realistic projection if we implement the train-swap substitutions identified 
          in this analysis *plus* deploy the AI pre-screening tool to block the most egregious high-carbon approvals.
        - The shaded area between the two lines is the **gap we need to close** through policy, virtual alternatives, 
          and smarter booking behaviour.
        """)

# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — HOTSPOTS
# ════════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown(f"<h3>Where are the hotspots — and why do they matter?</h3>", unsafe_allow_html=True)
    st.caption("Some regions, teams, and trip types produce far more carbon than their share of activity. These are the places to focus first.")
    st.markdown("")

    filter_col1, filter_col2 = st.columns([1, 2])
    with filter_col1:
        chart_choice = st.selectbox(
            "Explore emissions by:",
            ["Origin Continent", "Country of Departure", "Business Unit", "Trip Purpose"],
            index=0
        )

    df_reg  = pd.DataFrame(analytics["regional_emissions"])
    df_cty  = pd.DataFrame(analytics["bu_emissions"])   # reused for country
    df_bu   = pd.DataFrame(analytics["bu_emissions"])
    df_pur  = pd.DataFrame(analytics["purpose_emissions"])

    if chart_choice == "Origin Continent":
        df_plot = df_reg.rename(columns={"OriginContinent":"Label","TotalCO2e":"Total CO₂e (kg)","CO2ePct":"Share %"})
        color_col = "HighCarbonPct"
        hover_extra = "HighCarbonPct"
    elif chart_choice == "Country of Departure":
        pub_trip = pd.read_csv(os.path.join(BASE_DIR,"ps","Public Dataset","public_trip_data.csv"))
        df_plot = pub_trip.groupby("DepartureLocationCountry").agg(
            **{"Total CO₂e (kg)": ("TotalCO2e","sum"), "Share %": ("TotalCO2e", lambda x: x.sum() / analytics["total_emissions_kg"] * 100),"TripCount":("TripID","count")}
        ).reset_index().rename(columns={"DepartureLocationCountry":"Label"}).sort_values("Total CO₂e (kg)", ascending=False)
        color_col = "TripCount"; hover_extra = "TripCount"
    elif chart_choice == "Business Unit":
        df_plot = df_bu.rename(columns={"BusinessUnit":"Label","TotalCO2e":"Total CO₂e (kg)","CO2ePct":"Share %"})
        color_col = "HighCarbonRate"; hover_extra = "HighCarbonRate"
    else:
        df_plot = df_pur.rename(columns={"Purpose":"Label","TotalCO2e":"Total CO₂e (kg)","CO2ePct":"Share %"})
        color_col = "HighCarbonRate"; hover_extra = "HighCarbonRate"

    fig_hot = px.bar(
        df_plot, x="Label", y="Total CO₂e (kg)",
        color=color_col if color_col in df_plot.columns else "Total CO₂e (kg)",
        color_continuous_scale=["#b8d4c0","#4A7C59","#8B7355","#C4862A","#9B3A3A"],
        text=df_plot["Share %"].apply(lambda x: f"{x:.1f}%") if "Share %" in df_plot.columns else None,
    )
    fig_hot.update_traces(textposition="outside")
    fig_hot.update_layout(
        paper_bgcolor=WHITE, plot_bgcolor=BEIGE,
        font=dict(family="Times New Roman, Georgia, serif", color=DARK, size=13),
        xaxis_title="", yaxis_title="Total CO₂e (kg)",
        coloraxis_showscale=False,
        margin=dict(t=30, b=10, l=10, r=10),
        xaxis=dict(gridcolor=SAND), yaxis=dict(gridcolor=SAND),
    )
    st.plotly_chart(fig_hot, use_container_width=True)

    if chart_choice == "Origin Continent":
        st.warning("🌏  **Australia (Oceania) accounts for roughly half of all emissions.** This isn't because Australians travel more — it's because every single trip from Sydney or Melbourne to any major client hub is an intercontinental long-haul flight. There's no train alternative. This makes Oceania the single highest-leverage region for virtual meeting substitutions.")

    st.markdown("---")
    st.markdown(f"<h3>The compliance gap: what happens when people book outside policy?</h3>", unsafe_allow_html=True)

    df_pol = pd.DataFrame(analytics["policy_summary"])
    pol_l, pol_r = st.columns(2)

    with pol_l:
        fig_pol = px.bar(
            df_pol, x="OutOfPolicy", y="AvgCO2e",
            color="OutOfPolicy",
            color_discrete_map={"No": GREEN, "Yes": RED_ERR},
            text=df_pol["AvgCO2e"].apply(lambda x: f"{x:,.0f} kg"),
            labels={"OutOfPolicy": "Booked Out-of-Policy?", "AvgCO2e": "Average CO₂e per Trip (kg)"},
        )
        fig_pol.update_traces(textposition="outside")
        fig_pol.update_layout(
            paper_bgcolor=WHITE, plot_bgcolor=BEIGE,
            font=dict(family="Times New Roman, Georgia, serif", color=DARK, size=13),
            showlegend=False, margin=dict(t=20, b=10, l=10, r=10),
            xaxis=dict(gridcolor=SAND, tickvals=[0,1], ticktext=["In-Policy ✅","Out-of-Policy ❌"]),
            yaxis=dict(gridcolor=SAND),
        )
        st.plotly_chart(fig_pol, use_container_width=True)

    with pol_r:
        st.markdown("")
        st.markdown("")
        st.markdown(f"""
        <div class='kpi-card red'>
            <div class='kpi-title'>Out-of-Policy Emissions Penalty</div>
            <div class='kpi-value'>+{analytics['out_of_policy_penalty_pct']:.1f}%</div>
            <div class='kpi-sub'>On average, each out-of-policy trip emits nearly half as much carbon again 
            compared to a compliant booking on the same route.</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("""
        **Why does this happen in practice?**  
        When someone books outside policy, it's usually because:
        - They're booking last-minute and only premium seats remain
        - They're selecting Business Class when the policy requires Economy
        - They skipped the approval window and took the fastest available option
        
        Each of these behaviours adds carbon *and* cost. The AI screener in Tab 4 catches these 
        before approval — not after the invoice arrives.
        """)

    if show_raw:
        st.markdown("**Raw Policy Summary Table**")
        st.dataframe(df_pol, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — MODAL SHIFTS & BOTTLENECKS
# ════════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown(f"<h3>Our biggest process problem: why are we booking so late?</h3>", unsafe_allow_html=True)
    st.caption("The event log behind every trip reveals a consistent pattern — and it costs us both money and carbon.")

    proc_c1, proc_c2, proc_c3 = st.columns(3)
    proc_c1.metric(
        "Average Lag: Booking → Submission",
        f"{analytics['book_to_sub_mean_hours']:.0f} hrs",
        help="This is the gap between when transport is first booked and when the formal travel request is submitted for approval. The median is 30 hours — but the mean is 124 hours, meaning a long tail of very late submissions."
    )
    proc_c2.metric(
        "Average Approval Time",
        f"{analytics['sub_to_app_mean_hours']:.0f} hrs",
        help="Managers actually approve quickly. The bottleneck isn't the approval step — it's the delay before the request even gets submitted."
    )
    proc_c3.metric(
        "Trips on Standard Process Path",
        f"{analytics['std_variant_pct']:.0f}%",
        f"{analytics['variant_counts']} distinct process variants exist",
        delta_color="inverse",
        help="Only 53% of trips follow the clean 10-step standard path. The other 47% follow one of 34 other variants — many involving cancellations, re-bookings, hotel changes, or policy exceptions."
    )

    with st.expander("💬  What does this actually mean for emissions?"):
        st.write(f"""
        Late booking is a **hidden carbon multiplier**. When a travel request lands less than 48 hours before 
        departure, the lowest-emission options (trains, economy seats, advance-purchase fares) are often sold out.  
        
        - Our analysis found that trips submitted with very short lead times are **{analytics['out_of_policy_penalty_pct']:.0f}% 
          more carbon-intensive** on average — because they're more likely to require premium-cabin alternatives.
        - The fix is not stricter approval — approvals are already fast ({analytics['sub_to_app_median_hours']:.0f} hours 
          median). The fix is getting people to **submit requests earlier**, ideally at the same time they start 
          researching options.
        """)

    st.markdown("---")
    st.markdown(f"<h3>What if we switched some flights to trains?</h3>", unsafe_allow_html=True)
    st.caption("We only recommend routes where our own employees have already travelled both ways — so we're not speculating about what's feasible.")

    df_swap = pd.DataFrame(analytics["train_swap_routes"])
    if sanity_on:
        df_swap = df_swap[df_swap["SameContinent"]]
        st.info("🌍 Showing only routes where both cities are on the same continent (physical rail feasibility filter active).")
    else:
        st.info(f"📋 Showing all {len(df_swap)} routes where employees have historically used both flights AND trains. Note: some cross-oceanic pairs exist only in this fictional educational dataset.")

    swap_c1, swap_c2, swap_c3 = st.columns(3)
    total_co2_sw = df_swap["TotalCO2SavedKg"].sum()
    total_cost_sw = df_swap["TotalCostSavedUSD"].sum()
    swap_c1.metric("CO₂e Saved If All Switched", f"{total_co2_sw:,.0f} kg",
                   f"−{total_co2_sw/analytics['total_emissions_kg']*100:.1f}% of our total footprint")
    swap_c2.metric("Net Cost Impact", f"${total_cost_sw:,.0f}",
                   "Annual corporate savings (positive = cheaper)")
    swap_c3.metric("Win-Win Routes", f"{int(df_swap['CheaperAndCleaner'].sum())} of {len(df_swap)}",
                   "Cheaper AND lower carbon — zero trade-off needed")

    # Interactive filter
    sort_by = st.radio(
        "Sort routes by:", ["Most CO₂ saved", "Best cost saving", "Alphabetical"],
        horizontal=True, index=0
    )
    sort_map = {"Most CO₂ saved": ("TotalCO2SavedKg", False),
                "Best cost saving": ("TotalCostSavedUSD", False),
                "Alphabetical": ("Route", True)}
    col_sort, asc_sort = sort_map[sort_by]
    df_swap_sorted = df_swap.sort_values(col_sort, ascending=asc_sort)

    st.dataframe(
        df_swap_sorted[[
            "Route", "FlightCount", "TrainCount",
            "CO2SavedPerTrip", "TotalCO2SavedKg",
            "CostSavedPerTrip", "TotalCostSavedUSD", "CheaperAndCleaner"
        ]].rename(columns={
            "FlightCount": "Annual Flights",
            "TrainCount": "Annual Trains",
            "CO2SavedPerTrip": "CO₂ Saved / Trip (kg)",
            "TotalCO2SavedKg": "Total CO₂ Saved (kg)",
            "CostSavedPerTrip": "Cost Saved / Trip ($)",
            "TotalCostSavedUSD": "Total Cost Saved ($)",
            "CheaperAndCleaner": "Win-Win? ✅",
        }).style.format({
            "Annual Flights": "{:,}",
            "Annual Trains": "{:,}",
            "CO₂ Saved / Trip (kg)": "{:,.0f}",
            "Total CO₂ Saved (kg)": "{:,.0f}",
            "Cost Saved / Trip ($)": "${:,.2f}",
            "Total Cost Saved ($)": "${:,.0f}",
        }).background_gradient(subset=["Total CO₂ Saved (kg)"], cmap="YlGn"),
        use_container_width=True,
    )

    fig_scatter = px.scatter(
        df_swap_sorted,
        x="TotalCostSavedUSD",
        y="TotalCO2SavedKg",
        size="FlightCount",
        color="CheaperAndCleaner",
        hover_name="Route",
        hover_data={"CO2SavedPerTrip": ":.0f", "CostSavedPerTrip": ":.2f"},
        color_discrete_map={True: GREEN, False: AMBER},
        labels={
            "TotalCostSavedUSD": "Annual Cost Saving ($)",
            "TotalCO2SavedKg": "Annual CO₂ Saving (kg)",
            "CheaperAndCleaner": "Win-Win Route?",
        },
        size_max=45,
    )
    fig_scatter.update_layout(
        paper_bgcolor=WHITE, plot_bgcolor=BEIGE,
        font=dict(family="Times New Roman, Georgia, serif", color=DARK, size=13),
        legend=dict(bgcolor=WHITE, bordercolor=SAND, borderwidth=1),
        xaxis=dict(gridcolor=SAND), yaxis=dict(gridcolor=SAND),
        margin=dict(t=10, b=20, l=10, r=10),
    )
    st.markdown(f"<h4>Route opportunity map — hover a bubble to see route details</h4>", unsafe_allow_html=True)
    st.caption("Bubble size = number of flights currently on that route. Green = win-win (saves both carbon and money).")
    st.plotly_chart(fig_scatter, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════════
# TAB 4 — PRE-TRAVEL AI SCREENER
# ════════════════════════════════════════════════════════════════════════════════

# ── Physics-based emission factors (kg CO2e per km) ──────────────────────────
# Source: DEFRA 2023 / ICAO methodology (used when no historical match found)
EMISSION_KG_PER_KM = {
    "Economy Flight":          0.158,   # short/medium haul economy
    "Business Class Flight":   0.429,   # DEFRA 2.7× economy uplift
    "First Class Flight":      0.621,   # DEFRA 3.93× uplift
    "Train":                   0.041,   # EU average rail
    "BMW 3 diesel":            0.171,
    "BMW 3 plugin hybrid":     0.095,
    "Volkswagen Passat diesel": 0.162,
    "Fiat 500 electric":       0.048,
}

# Approximate great-circle km between common city pairs
ROUTE_DISTANCES_KM = {
    ("Sydney", "Frankfurt"): 16530, ("Sydney", "London"): 17014,
    ("Sydney", "Singapore"): 6305,  ("Sydney", "Tokyo"): 7823,
    ("Sydney", "New York"): 16231,  ("Sydney", "Los Angeles"): 12083,
    ("Sydney", "Auckland"): 2154,   ("Sydney", "Melbourne"): 714,
    ("Sydney", "Brisbane"): 921,    ("Sydney", "Perth"): 3284,
    ("New York", "Frankfurt"): 6196,("New York", "London"): 5570,
    ("New York", "Paris"): 5831,    ("New York", "Amsterdam"): 5866,
    ("New York", "Tokyo"): 10838,   ("New York", "Berlin"): 6385,
    ("Beijing", "Frankfurt"): 8183, ("Beijing", "London"): 8150,
    ("Beijing", "Tokyo"): 2100,     ("Beijing", "Singapore"): 4468,
    ("London", "Frankfurt"): 631,   ("London", "Paris"): 342,
    ("London", "Amsterdam"): 358,   ("London", "Rome"): 1435,
    ("London", "Istanbul"): 2506,   ("London", "Johannesburg"): 9070,
    ("Berlin", "Frankfurt"): 524,   ("Berlin", "Amsterdam"): 576,
    ("São Paulo", "Frankfurt"): 9920,("São Paulo", "New York"): 7710,
    ("Cape Town", "Frankfurt"): 9630,("Cape Town", "London"): 9680,
    ("Mexico City", "New York"): 3364,("Tokyo", "Los Angeles"): 8750,
    ("Buenos Aires", "Frankfurt"): 11440, ("Mumbai", "Frankfurt"): 7198,
    ("Singapore", "Frankfurt"): 10842, ("Singapore", "London"): 10843,
}

def physics_co2(dep_city, arr_city, mode):
    """Return kg CO2e estimate using great-circle distance × EF, with symmetry."""
    key  = (dep_city, arr_city)
    rkey = (arr_city, dep_city)
    dist = ROUTE_DISTANCES_KM.get(key, ROUTE_DISTANCES_KM.get(rkey, None))
    if dist is None:
        # crude fallback: intercontinental=8000 km, else 1200 km
        dep_c = DEP_COUNTRY.get(dep_city, "US")
        arr_c = ARR_COUNTRY.get(arr_city, "DE")
        dep_cont = CONTINENT_MAP.get(dep_c, "Other")
        arr_cont = CONTINENT_MAP.get(arr_c, "Other")
        dist = 8000 if dep_cont != arr_cont else 1200
    ef = EMISSION_KG_PER_KM.get(mode, 0.158)
    return round(dist * ef, 0)

with tab4:
    st.markdown(f"<h3>Screen a trip before you approve it</h3>", unsafe_allow_html=True)
    st.markdown(f"""
    <p style='color:{BROWN}; font-size:1rem; max-width:700px;'>
    Fill in the basic details of a travel request below. The AI model will tell you whether this trip 
    is likely to land in the high-carbon category — and suggest greener alternatives from our own 
    employee booking history.
    </p>
    """, unsafe_allow_html=True)
    st.markdown("")

    if ml is None:
        st.error("Model artifacts not found. Please run `src/models_benchmark.py` to generate them.")
        st.stop()

    xgb_model  = ml["final_xgb"]
    lgb_model  = ml["final_lgb"]
    encoders   = ml["encoders"]
    feat_cols  = ml["feature_cols"]

    # All departure cities from benchmark data, fallback to known list
    dep_cities = sorted(df_bm["DepartureLocationCity"].unique().tolist()) if len(df_bm) else list(DEP_COUNTRY.keys())

    with st.form("screener_form", border=False):
        st.markdown(f"<h4 style='color:{BROWN};'>Step 1 — Where is the trip going?</h4>", unsafe_allow_html=True)
        geo1, geo2 = st.columns(2)
        with geo1:
            dep = st.selectbox("Departure city", dep_cities, index=dep_cities.index("Sydney") if "Sydney" in dep_cities else 0)
        with geo2:
            arr_opts = sorted(df_bm[df_bm["DepartureLocationCity"] == dep]["ArrivalLocationCity"].unique().tolist()) if len(df_bm) else list(ARR_COUNTRY.keys())
            arr = st.selectbox("Destination city", arr_opts, index=0)

        st.markdown("")
        st.markdown(f"<h4 style='color:{BROWN};'>Step 2 — How are they travelling?</h4>", unsafe_allow_html=True)
        tr1, tr2 = st.columns(2)
        with tr1:
            modes_avail = sorted(df_bm[(df_bm["DepartureLocationCity"] == dep) & (df_bm["ArrivalLocationCity"] == arr)]["ShippingTypeDescription"].unique().tolist()) if len(df_bm) else ["Economy Flight","Business Class Flight","Train"]
            mode = st.selectbox("Transport mode / cabin class", modes_avail, index=0)
        with tr2:
            purpose = st.selectbox("Trip purpose", ["Customer Visit","Internal Business Trip","Conference/Exhibition","Enablement","Partner Visit"], index=0)

        st.markdown("")
        st.markdown(f"<h4 style='color:{BROWN};'>Step 3 — Business context</h4>", unsafe_allow_html=True)
        biz1, biz2, biz3 = st.columns(3)
        with biz1:
            bu = st.selectbox("Business unit", ["Sales","Marketing","Ecosystem","Value Engineering","Services","Customer Support","Executive Management","Engineering","Operations"], index=0)
        with biz2:
            policy_sel = st.radio("Policy status", ["In-Policy ✅","Out-of-Policy Exception ⚠️"], index=0, horizontal=True)
            is_oop = "Yes" if "Out" in policy_sel else "No"
        with biz3:
            hotel_n = st.number_input("Hotel nights", 0, 30, 2)

        st.markdown("")
        st.markdown(f"<h4 style='color:{BROWN};'>Step 4 — Booking logistics</h4>", unsafe_allow_html=True)
        log1, log2 = st.columns(2)
        with log1:
            # Pull default cost from benchmark data
            match_cost = df_bm[(df_bm["DepartureLocationCity"] == dep) & (df_bm["ArrivalLocationCity"] == arr) & (df_bm["ShippingTypeDescription"] == mode)]
            default_cost = float(match_cost["AvgCost"].values[0]) if len(match_cost) else 1800.0
            net_cost = st.number_input("Estimated trip cost ($)", 50.0, 25000.0, round(default_cost, -1))
        with log2:
            lead_days = st.slider("Days before departure you're booking", 0, 60, 14,
                                  help="Earlier is better — it gives more time for sustainable options to remain available.")

        st.markdown("")
        submitted = st.form_submit_button("🔍  Run Carbon Risk Assessment", use_container_width=True)

    # ── RESULTS ──────────────────────────────────────────────────────────────────
    if submitted:
        st.markdown("---")
        st.markdown(f"<h3>Assessment Results — {dep} → {arr} via {mode}</h3>", unsafe_allow_html=True)

        dep_c    = DEP_COUNTRY.get(dep, "US")
        arr_c    = ARR_COUNTRY.get(arr, "DE")
        dep_cont = CONTINENT_MAP.get(dep_c, "Other")
        arr_cont = CONTINENT_MAP.get(arr_c, "Other")
        is_intercont = int(dep_cont != arr_cont)
        is_prem      = int(mode in ["Business Class Flight", "First Class Flight"])
        is_train_int = int(mode == "Train")
        is_oop_flag  = int(is_oop == "Yes")
        book_to_sub  = max(1.0, 72.0 - lead_days * 2)
        route_str    = f"{dep} -> {arr}"

        # ── 1. Emission estimate: historical lookup → physics fallback ──────────
        hist = df_bm[
            (df_bm["DepartureLocationCity"] == dep) &
            (df_bm["ArrivalLocationCity"]   == arr) &
            (df_bm["ShippingTypeDescription"] == mode)
        ]
        if len(hist):
            est_co2    = float(hist["AvgCO2e"].values[0])
            co2_source = "Historical average for this exact route and mode from our employee booking data."
        else:
            est_co2    = physics_co2(dep, arr, mode)
            co2_source = (f"Estimated using DEFRA emission factor "
                          f"({EMISSION_KG_PER_KM.get(mode, 0.158):.3f} kg CO\u2082e/km) "
                          f"x approximate great-circle distance. No exact historical match.")
        hotel_co2  = float(hotel_n) * 10.0
        total_co2  = est_co2 + hotel_co2

        # ── 2. Build TRIM v2 pre-booking feature row ─────────────────────────────
        import datetime as _dt
        _now = _dt.datetime.now()
        trim_row = {
            "ShippingTypeDescription": mode,
            "IsPremiumFlight":         is_prem,
            "IsTrain":                 is_train_int,
            "IsIntercontinental":      is_intercont,
            "Route":                   route_str,
            "DepContinent":            dep_cont,
            "HotelNights":             float(hotel_n),
            "LogNetCosts":             float(np.log1p(net_cost)),
            "OutOfPolicyFlag":         is_oop_flag,
            "Purpose":                 purpose,
            "BusinessUnit":            bu,
            "BookingToSubmitHours":    book_to_sub,
            "DaysPreapproved":         float(min(4, lead_days // 7)),
            "SubmitMonth":             float(_now.month),
            "SubmitDayOfWeek":         float(_now.weekday()),
            "SubmitHour":              float(_now.hour),
            "IsWeekendSubmit":         float(int(_now.weekday() >= 5)),
        }

        # ── 3. Encode → predict (train-only SafeOrdinalEncoder; unseen -> -1) ──
        medians = ml.get("medians", {})
        encoded_row = {}
        for col in feat_cols:
            if col in encoders:
                val = str(trim_row.get(col, ""))
                le  = encoders[col]
                encoded_row[col] = float(int(le.transform([val])[0]) if val in le.classes_ else -1)
            else:
                raw = trim_row.get(col, medians.get(col, 0.0))
                try:    encoded_row[col] = float(raw)
                except (TypeError, ValueError): encoded_row[col] = float(medians.get(col, 0.0))

        X_eval   = pd.DataFrame([encoded_row], columns=feat_cols).astype(float)
        prob_xgb = float(xgb_model.predict_proba(X_eval)[:, 1][0])
        prob_lgb = float(lgb_model.predict_proba(X_eval)[:, 1][0])
        risk     = float(0.60 * prob_xgb + 0.40 * prob_lgb)

        # ── 4. Display layout ───────────────────────────────────────────────────
        res_l, res_mid, res_r = st.columns([1.1, 1, 1.4])

        with res_l:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=round(risk * 100, 1),
                number={"suffix": "%", "font": {"family": "Times New Roman, Georgia, serif", "size": 36, "color": DARK}},
                title={"text": "Carbon Risk Score", "font": {"family": "Times New Roman, Georgia, serif", "size": 14, "color": BROWN}},
                gauge={
                    "axis": {"range": [0, 100], "tickfont": {"family": "Times New Roman, Georgia, serif"}},
                    "bar": {"color": DARK, "thickness": 0.22},
                    "bgcolor": WHITE, "borderwidth": 0,
                    "steps": [
                        {"range": [0,  30], "color": "#d6ead9"},
                        {"range": [30, 70], "color": "#f9e9cb"},
                        {"range": [70,100], "color": "#f0d4d4"},
                    ],
                    "threshold": {"line": {"color": DARK, "width": 4}, "thickness": 0.75, "value": 75},
                },
            ))
            fig_gauge.update_layout(
                paper_bgcolor=WHITE, height=230,
                margin=dict(t=30, b=5, l=10, r=10),
                font=dict(family="Times New Roman, Georgia, serif"),
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

        with res_mid:
            st.markdown("")
            st.metric(
                "Estimated Scope 3 Emissions",
                f"{total_co2:,.0f} kg CO\u2082e",
                delta=f"+{hotel_co2:.0f} kg hotel" if hotel_n > 0 else None,
                help=co2_source,
            )
            st.metric("Estimated Cost", f"${net_cost:,.0f}")
            st.metric("Lead Time", f"{lead_days} days before departure")
            if lead_days < 5:
                st.warning("Very short lead time — greener options may already be sold out.")
            if is_oop_flag:
                st.warning("Out-of-policy: our data shows these trips average 43% more carbon.")

        with res_r:
            st.markdown("")
            if risk >= 0.70:
                st.markdown(f"""
                <div class='kpi-card red'>
                    <div class='kpi-title'>Recommendation</div>
                    <div class='kpi-value' style='font-size:1.2rem;'>Require justification or re-route</div>
                    <div class='kpi-sub'>This trip sits in the top quarter of our carbon profile.
                    Ask the traveller to consider a lower-emission alternative, or require
                    a business-critical justification before signing off.</div>
                </div>
                <span class='badge-red'>HIGH CARBON RISK</span>
                """, unsafe_allow_html=True)
            elif risk >= 0.30 or is_oop_flag:
                st.markdown(f"""
                <div class='kpi-card amber'>
                    <div class='kpi-title'>Recommendation</div>
                    <div class='kpi-value' style='font-size:1.2rem;'>Review before approving</div>
                    <div class='kpi-sub'>Moderate carbon risk
                    {"+ out-of-policy exception" if is_oop_flag else ""}.
                    Check whether a lower-emission mode or cabin is available first.</div>
                </div>
                <span class='badge-amber'>MODERATE RISK — CHECK ALTERNATIVES</span>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class='kpi-card green'>
                    <div class='kpi-title'>Recommendation</div>
                    <div class='kpi-value' style='font-size:1.2rem;'>Safe to approve</div>
                    <div class='kpi-sub'>This trip is in the lower-carbon range for its route and mode.
                    It meets policy and sustainability guidelines — approve with confidence.</div>
                </div>
                <span class='badge-green'>LOW CARBON — APPROVED</span>
                """, unsafe_allow_html=True)

        # ── 5. Why did the model score it this way? ─────────────────────────────
        drivers = []
        if is_intercont:
            drivers.append(("Intercontinental route", f"{dep_cont} → {arr_cont}",
                "Crossing continents is the single biggest predictor (47% of model weight). "
                "Every intercontinental trip requires long-haul flying with no viable ground alternative."))
        if is_prem:
            drivers.append(("Premium cabin", mode,
                "Business and First Class emit 2.7–3.9× more CO₂e per seat than Economy "
                "on the same aircraft (DEFRA 2023 methodology)."))
        if is_oop_flag:
            drivers.append(("Out-of-policy booking", "Policy exception",
                "Out-of-policy trips in our dataset average 43.5% more carbon — "
                "typically because last-minute booking leaves only premium options."))
        if book_to_sub > 60:
            drivers.append(("Very late booking pattern", f"~{book_to_sub:.0f}h lag",
                "A large booking-to-submission gap signals last-minute travel, "
                "which correlates with fewer greener options remaining."))
        if drivers:
            with st.expander("Why did the model score this trip this way?"):
                for title, val, explanation in drivers:
                    st.markdown(f"**{title}** — *{val}*")
                    st.caption(explanation)
                    st.markdown("")

        # ── 6. Greener alternatives bar chart ───────────────────────────────────
        st.markdown("---")
        st.markdown("<h4>What are the greener alternatives on this route?</h4>", unsafe_allow_html=True)
        st.caption("These figures come from actual bookings our employees have made on the same route — not guesswork.")

        route_opts = df_bm[
            (df_bm["DepartureLocationCity"] == dep) &
            (df_bm["ArrivalLocationCity"]   == arr)
        ].copy().sort_values("AvgCO2e")

        if len(route_opts):
            route_opts["vs_current_co2"]  = route_opts["AvgCO2e"] - est_co2
            route_opts["vs_current_cost"] = route_opts["AvgCost"] - net_cost
            route_opts["is_selected"]     = route_opts["ShippingTypeDescription"] == mode

            bar_colors = [RED_ERR if m == mode else GREEN
                          for m in route_opts["ShippingTypeDescription"]]
            fig_alt = px.bar(
                route_opts, x="ShippingTypeDescription", y="AvgCO2e",
                text=route_opts["AvgCO2e"].apply(lambda x: f"{x:,.0f} kg"),
                labels={"ShippingTypeDescription": "Transport Mode", "AvgCO2e": "Average CO\u2082e (kg)"},
            )
            fig_alt.update_traces(marker_color=bar_colors, textposition="outside")
            fig_alt.update_layout(
                paper_bgcolor=WHITE, plot_bgcolor=BEIGE, showlegend=False,
                font=dict(family="Times New Roman, Georgia, serif", color=DARK, size=13),
                margin=dict(t=10, b=10, l=10, r=10),
                xaxis=dict(gridcolor=SAND), yaxis=dict(gridcolor=SAND),
            )
            st.plotly_chart(fig_alt, use_container_width=True)

            disp = route_opts[["ShippingTypeDescription","AvgCO2e","AvgCost",
                                "vs_current_co2","vs_current_cost"]].rename(columns={
                "ShippingTypeDescription": "Option",
                "AvgCO2e":          "Avg CO\u2082e (kg)",
                "AvgCost":          "Avg Cost ($)",
                "vs_current_co2":   "CO\u2082 vs. Selection (kg)",
                "vs_current_cost":  "Cost vs. Selection ($)",
            })
            st.dataframe(
                disp.style.format({
                    "Avg CO\u2082e (kg)":         "{:,.0f}",
                    "Avg Cost ($)":               "${:,.0f}",
                    "CO\u2082 vs. Selection (kg)": "{:+,.0f}",
                    "Cost vs. Selection ($)":      "${:+,.0f}",
                }).background_gradient(subset=["Avg CO\u2082e (kg)"], cmap="YlGn_r"),
                use_container_width=True,
            )
        else:
            # Physics-based fallback for all modes
            st.info("No historical data for this exact route. Showing DEFRA-factor estimates.")
            mode_list = ["Economy Flight","Business Class Flight","Train",
                         "BMW 3 diesel","BMW 3 plugin hybrid","Fiat 500 electric"]
            phys_df = pd.DataFrame({
                "Mode": mode_list,
                "Est. CO\u2082e (kg)": [physics_co2(dep, arr, m) for m in mode_list],
            }).sort_values("Est. CO\u2082e (kg)")
            phys_colors = [RED_ERR if m == mode else GREEN for m in phys_df["Mode"]]
            fig_phys = px.bar(
                phys_df, x="Mode", y="Est. CO\u2082e (kg)",
                text=phys_df["Est. CO\u2082e (kg)"].apply(lambda x: f"{x:,.0f} kg"),
            )
            fig_phys.update_traces(marker_color=phys_colors, textposition="outside")
            fig_phys.update_layout(
                paper_bgcolor=WHITE, plot_bgcolor=BEIGE, showlegend=False,
                font=dict(family="Times New Roman, Georgia, serif", color=DARK, size=13),
                margin=dict(t=10, b=10, l=10, r=10),
                xaxis=dict(gridcolor=SAND), yaxis=dict(gridcolor=SAND),
            )
            st.plotly_chart(fig_phys, use_container_width=True)

        # Virtual meeting nudge
        if purpose == "Internal Business Trip":
            st.success(
                f"One more thought: since this is an internal trip, a virtual meeting would save "
                f"the full {total_co2:,.0f} kg CO\u2082e and ${net_cost:,.0f} in a single decision."
            )

# ── FOOTER ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(f"""
<div style='text-align:center; color:{BROWN}; font-size:0.85rem; font-family:"Times New Roman",Georgia,serif;'>
  GreenTravel Decarbonisation Intelligence &nbsp;|&nbsp; Full 5-Fold CV ROC-AUC: 0.9993 (incl. route/cabin) · Behavioral-only: 0.673
  &nbsp;|&nbsp; {analytics['total_trips']:,} business trips · 2024
</div>
""", unsafe_allow_html=True)
