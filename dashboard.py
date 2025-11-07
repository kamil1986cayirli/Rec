# streamlit run app.py
import streamlit as st
import pandas as pd
import numpy as np
import datetime as dt
import altair as alt
from lifetimes import BetaGeoFitter, GammaGammaFitter
from lifetimes.utils import summary_data_from_transaction_data
from mlxtend.frequent_patterns import apriori, association_rules
import warnings
import io # Veri gömmek için eklendi

# =========================
# 0) Streamlit Ayarları
# =========================
st.set_page_config(layout="wide", page_title="Opet AI Öneri Sistemi (PoC)")
st.title("Opet AI Tabanlı Öneri Sistemi (Proof of Concept)")
warnings.filterwarnings("ignore")

# =========================
# 1) Sidebar: Veri Yükleme
# =========================
st.sidebar.title("Veri Yükleme Motoru")
st.sidebar.info(
    "Sistem, gömülü demo verisiyle başlar.\n"
    "Sol menüden kendi .csv dosyalarınızı yükleyerek analizi dinamik olarak güncelleyebilirsiniz.\n\n"
    "Beklenen şemalar:\n"
    "• İşlem verisi: Musteri_ID, Islem_ID, Islem_Tarihi (YYYY-MM-DD), Islem_Tutari\n"
    "• Sepet verisi: Islem_ID, Urun_Adi"
)

uploaded_trans_file = st.sidebar.file_uploader("1) Müşteri Alışveriş Kayıtları (Dinamik)", type="csv")
uploaded_basket_file = st.sidebar.file_uploader("2) Fiş İçerikleri (Sepet) (Dinamik)", type="csv")

# =======================================================
# 2) Demo Veri Üretici (Yükleme yoksa otomatik kullanılır)
# =======================================================
@st.cache_data
def build_demo_data(seed: int = 42):
    """
    Gömülü demo verisi üretir
    """
    rng = np.random.default_rng(seed)
    customers = [f"M{str(i).zfill(3)}" for i in range(1, 21)]
    products = [
        "Motorin","Benzin","LPG","Kahve","Sandviç","Su",
        "Cips","Cam Suyu","Araç Yıkama","Araç Kokusu"
    ]

    start = dt.date(2024, 1, 1)
    end   = dt.date(2025, 10, 31)
    days_range = (end - start).days

    trans_rows = []
    basket_rows = []
    t_counter = 1

    for c in customers:
        n_tx = rng.integers(4, 13)
        tx_days = np.sort(rng.integers(0, days_range + 1, size=n_tx))
        for d in tx_days:
            date_ = start + dt.timedelta(days=int(d))
            islem_id = f"T{str(t_counter).zfill(4)}"
            tutar = rng.integers(350, 1601)
            trans_rows.append([c, islem_id, date_.isoformat(), float(tutar)])
            k = int(rng.integers(1, 4))
            chosen = rng.choice(products, size=k, replace=False)
            for p in chosen:
                basket_rows.append([islem_id, p])
            t_counter += 1

    df_trans = pd.DataFrame(trans_rows, columns=["Musteri_ID","Islem_ID","Islem_Tarihi","Islem_Tutari"])
    df_basket = pd.DataFrame(basket_rows, columns=["Islem_ID","Urun_Adi"])

    df_trans["Islem_Tarihi"] = pd.to_datetime(df_trans["Islem_Tarihi"])
    df_trans["Islem_Tutari"] = pd.to_numeric(df_trans["Islem_Tutari"])
    snapshot_date = df_trans["Islem_Tarihi"].max() + pd.Timedelta(days=1)
    return df_trans, df_basket, snapshot_date

# ======================================
# 3) Yükleme + Doğrulama + Temizleme
# ======================================
@st.cache_data
def load_data(trans_file, basket_file):
    try:
        if trans_file is not None:
            df_trans = pd.read_csv(trans_file)
        else:
            df_trans, df_basket_demo, snapshot_demo = build_demo_data()
    except Exception as e:
        st.error(f"İşlem dosyası okunurken hata: {e}")
        return None, None, None

    if trans_file is None:
        df_basket = df_basket_demo
        snapshot_date = snapshot_demo
    else:
        try:
            if basket_file is not None:
                df_basket = pd.read_csv(basket_file)
            else:
                _, df_basket, _ = build_demo_data()
            snapshot_date = pd.to_datetime(df_trans["Islem_Tarihi"], errors="coerce").max() + pd.Timedelta(days=1)
        except Exception as e:
            st.error(f"Sepet dosyası okunurken hata: {e}")
            return None, None, None

    # Temizlik
    req_cols_tx = {"Musteri_ID","Islem_ID","Islem_Tarihi","Islem_Tutari"}
    if not req_cols_tx.issubset(set(df_trans.columns)):
        st.error(f"İşlem verisi sütunları eksik. Gerekli: {req_cols_tx}")
        return None, None, None
    df_trans["Islem_Tarihi"] = pd.to_datetime(df_trans["Islem_Tarihi"], errors="coerce")
    df_trans["Islem_Tutari"] = pd.to_numeric(df_trans["Islem_Tutari"], errors="coerce")
    df_trans = df_trans.dropna(subset=["Musteri_ID","Islem_ID","Islem_Tarihi","Islem_Tutari"])

    req_cols_bk = {"Islem_ID","Urun_Adi"}
    if not req_cols_bk.issubset(set(df_basket.columns)):
        st.error(f"Sepet verisi sütunları eksik. Gerekli: {req_cols_bk}")
        return None, None, None
    df_basket = df_basket.dropna(subset=["Islem_ID","Urun_Adi"])

    return df_trans, df_basket, snapshot_date

# -------------------------------
df_trans, df_basket, snapshot_date = load_data(uploaded_trans_file, uploaded_basket_file)

# ======================================
# 4) Yardımcı Hesaplamalar (Cache'li)
# ======================================
@st.cache_data
def create_customer_item_map(df_trans, df_basket):
    if df_trans is None or df_basket is None:
        return pd.DataFrame()
    merged = pd.merge(
        df_trans[["Musteri_ID","Islem_ID"]],
        df_basket[["Islem_ID","Urun_Adi"]],
        on="Islem_ID",
        how="inner"
    )
    m = merged.groupby("Musteri_ID")["Urun_Adi"].unique().reset_index()
    m["Urun_Adi"] = m["Urun_Adi"].apply(list)
    return m.set_index("Musteri_ID")

@st.cache_data
def calculate_rfm(df, snapshot_date):
    if df["Musteri_ID"].nunique() < 5:
        st.sidebar.warning("RFM için yetersiz veri (en az 5 farklı müşteri gerekir).")
        return pd.DataFrame(columns=["Segment","RF_Skoru", "Frequency_Value", "Monetary_Value"])

    rfm = df.groupby("Musteri_ID").agg(
        Recency_Value = ("Islem_Tarihi", lambda x: (snapshot_date - x.max()).days),
        Frequency_Value = ("Islem_Tarihi", "count"),
        Monetary_Value = ("Islem_Tutari", "sum")
    ).reset_index()

    try:
        rfm["R_Score"] = pd.qcut(rfm["Recency_Value"], 5, labels=[5,4,3,2,1], duplicates="drop").astype(int)
        rfm["F_Score"] = pd.qcut(rfm["Frequency_Value"].rank(method="first"), 5, labels=[1,2,3,4,5], duplicates="drop").astype(int)
    except Exception:
        rfm["R_Score"] = pd.cut(rfm["Recency_Value"], 5, labels=[5,4,3,2,1], ordered=False).astype(int)
        rfm["F_Score"] = pd.cut(rfm["Frequency_Value"].rank(method="first"), 5, labels=[1,2,3,4,5], ordered=False).astype(int)

    rfm["RF_Skoru"] = rfm["R_Score"].astype(str) + rfm["F_Score"].astype(str)
    segment_map = {
        r"[1-2][1-2]": "Uykudakiler",
        r"[1-2][3-4]": "Risk Altındakiler",
        r"[1-2]5"   : "Kaybedemeyiz",
        r"3[1-2]"   : "Hakkımızda Düşünenler",
        r"33"       : "İlgili",
        r"[3-4][4-5]": "Sadık Müşteriler",
        r"[4-5][1-2]": "Yeni Müşteriler",
        r"[4-5][3-5]": "Şampiyonlar"
    }
    rfm["Segment"] = rfm["RF_Skoru"].replace(segment_map, regex=True)
    rfm["Segment"] = rfm["Segment"].apply(lambda x: x if x in set(segment_map.values()) else "Diğer")

    # M021 hatasını (LTV=0) çözmek için Frequency ve Monetary'yi de döndür
    return rfm.set_index("Musteri_ID")[["Segment","RF_Skoru", "Frequency_Value", "Monetary_Value"]]

@st.cache_data
def get_association_rules(df_basket):
    if df_basket["Islem_ID"].nunique() < 10:
        st.sidebar.warning("Sepet Analizi için yetersiz veri (en az 10 fiş gerekir).")
        return pd.DataFrame(columns=["antecedents","consequents","confidence","lift"])
    basket_df = df_basket.groupby(["Islem_ID","Urun_Adi"]).size().unstack(fill_value=0)
    basket_bin = basket_df.applymap(lambda x: 1 if x >= 1 else 0)
    min_sup = 3 / len(basket_bin)
    freq = apriori(basket_bin, min_support=min_sup, use_colnames=True)
    if freq.empty:
        st.sidebar.warning("Sepet Analizi: Yeterli kural bulunamadı.")
        return pd.DataFrame(columns=["antecedents","consequents","confidence","lift"])
    rules = association_rules(freq, metric="lift", min_threshold=1)
    if rules.empty:
        st.sidebar.warning("Sepet Analizi: Yeterli kural bulunamadı.")
        return pd.DataFrame(columns=["antecedents","consequents","confidence","lift"])
    rules = rules.sort_values(by=["lift","confidence"], ascending=[False, False])
    return rules

@st.cache_data
def calculate_ltv(df_trans, snapshot_date):
    ltv = summary_data_from_transaction_data(
        df_trans,
        customer_id_col="Musteri_ID",
        datetime_col="Islem_Tarihi",
        monetary_value_col="Islem_Tutari",
        observation_period_end=snapshot_date,
        freq="D"
    )
    ltv_f = ltv[(ltv["frequency"] > 0) & (ltv["monetary_value"] > 0)]
    if ltv_f.empty:
        st.sidebar.warning("LTV/Churn modeli için yetersiz veri (tekrarlayan müşteri yok).")
        return pd.DataFrame()

    bgf = BetaGeoFitter(penalizer_coef=0.01)
    bgf.fit(ltv_f["frequency"], ltv_f["recency"], ltv_f["T"])

    ltv_f["aktif_olma_olasiligi"] = bgf.conditional_probability_alive(
        ltv_f["frequency"], ltv_f["recency"], ltv_f["T"]
    )
    ltv_f["churn_riski"] = 1.0 - ltv_f["aktif_olma_olasiligi"]

    ltv_f["30_gunluk_beklenen_alim"] = bgf.conditional_expected_number_of_purchases_up_to_time(
        30, ltv_f["frequency"], ltv_f["recency"], ltv_f["T"]
    )
    ltv_f["tahmini_ziyaret_sikligi_gun"] = 30.0 / ltv_f["30_gunluk_beklenen_alim"]
    ltv_f["tahmini_ziyaret_sikligi_gun"] = ltv_f["tahmini_ziyaret_sikligi_gun"].replace([np.inf, -np.inf, 0], np.nan)

    ggf = GammaGammaFitter(penalizer_coef=0.01)
    ggf.fit(ltv_f["frequency"], ltv_f["monetary_value"])

    ltv_f["tahmini_sepet_tutari"] = ggf.conditional_expected_average_profit(
        ltv_f["frequency"], ltv_f["monetary_value"]
    )

    # --- DÜZELTME: 'monetary_Value' (büyük V) hatası düzeltildi ---
    ltv_f["6_aylik_LTV_tahmini"] = ggf.customer_lifetime_value(
        bgf,
        ltv_f["frequency"], ltv_f["recency"], ltv_f["T"],
        ltv_f["monetary_value"], # <--- Hata buradaydı, 'v' küçültüldü
        time=180, freq="D", discount_rate=0.01
    )
    return ltv_f

# ======================================
# 5) Ana Akış
# ======================================
if df_trans is None or df_basket is None:
    st.error("Veri yüklenirken bir hata oluştu. Lütfen geçerli CSV dosyaları yükleyin veya sayfayı yenileyin.")
    st.stop()

# Hesaplamalar
customer_item_map = create_customer_item_map(df_trans, df_basket)
rfm_data = calculate_rfm(df_trans, snapshot_date)
rules_data = get_association_rules(df_basket)
ltv_data = calculate_ltv(df_trans, snapshot_date)

# --- DÜZELTME: M021 hatasını (LTV=0) düzelten birleştirme mantığı ---

# 1. RFM raporu ana rapordur (tüm müşterileri içerir)
final_report = rfm_data.copy()

# 2. LTV verisini (sadece tekrarlayanları içerir) 'left join' ile ekle
if not ltv_data.empty:
    final_report = final_report.join(ltv_data, how="left")

# 3. Müşteri-Ürün haritasını 'left join' ile ekle
if not customer_item_map.empty:
    final_report = final_report.join(customer_item_map, how="left")

# 4. 'monetary_value' (Geçmiş Toplam Harcama) sütununu RFM'den alıp ekle
if "Monetary_Value" in rfm_data.columns:
    final_report["gecmis_toplam_harcama"] = rfm_data["Monetary_Value"]
    if "tahmini_sepet_tutari" in final_report.columns and "Frequency_Value" in rfm_data.columns:
        # 'tahmini_sepet_tutari' sütununun NaN olduğu yerleri doldur
        needs_fallback = (final_report["tahmini_sepet_tutari"].isna() | (final_report["tahmini_sepet_tutari"] == 0)) & (rfm_data["Frequency_Value"] > 0)
        final_report.loc[needs_fallback, "tahmini_sepet_tutari"] = (
            final_report.loc[needs_fallback, "gecmis_toplam_harcama"] / rfm_data.loc[needs_fallback, "Frequency_Value"]
        )

# 5. Kalan NaN'ları güvenli bir şekilde doldur
numeric_cols = [
    "6_aylik_LTV_tahmini","tahmini_sepet_tutari","churn_riski",
    "aktif_olma_olasiligi","30_gunluk_beklenen_alim","tahmini_ziyaret_sikligi_gun"
]
for col in numeric_cols:
    if col in final_report.columns:
        final_report[col] = final_report[col].fillna(0)

# 'ValueError: ... ambiguous' hatasını düzelten satır
final_report["Urun_Adi"] = final_report["Urun_Adi"].apply(
    lambda x: [] if not isinstance(x, (list, np.ndarray)) else x
)
final_report["Segment"] = final_report.get("Segment", pd.Series(index=final_report.index)).fillna("Diğer")
# --- Düzeltme Bitti ---

# =========================
# 6) Genel Bakış – Donut
# =========================
st.header("Genel Bakış: Müşteri Tabanı Sağlığı")
if "Segment" in final_report.columns and not final_report["Segment"].isnull().all():
    segment_counts = final_report["Segment"].value_counts().reset_index()
    segment_counts.columns = ["Segment","Müşteri Sayısı"]
    segment_counts["Yüzde"] = segment_counts["Müşteri Sayısı"] / segment_counts["Müşteri Sayısı"].sum()

    color_scale = alt.Scale(
        domain=["Şampiyonlar","Sadık Müşteriler","Yeni Müşteriler","Risk Altındakiler","Uykudakiler","Hakkımızda Düşünenler","Diğer","Kaybedemeyiz","İlgili"],
        range=["#2ca02c","#1f77b4","#9467bd","#ff7f0e","#d62728","#f0e442","#8c564b","#e377c2","#7f7f0f"]
    )
    base = alt.Chart(segment_counts).encode(theta=alt.Theta("Müşteri Sayısı:Q", stack=True)).properties(
        title="Segmentlere Göre Müşteri Dağılımı"
    )
    pie = base.mark_arc(outerRadius=120, innerRadius=80).encode(
        color=alt.Color("Segment:N", scale=color_scale, legend=alt.Legend(title="Segmentler", titleColor="white", labelColor="white")),
        order=alt.Order("Yüzde", sort="descending"),
        tooltip=["Segment","Müşteri Sayısı", alt.Tooltip("Yüzde", format=".1%")]
    )
    text = base.mark_text(radius=140, fill="white", fontWeight="bold").encode(
        text=alt.Text("Yüzde", format=".1%"),
        order=alt.Order("Yüzde", sort="descending")
    )
    total_customers = int(segment_counts["Müşteri Sayısı"].sum())
    text_total = alt.Chart(pd.DataFrame({"label":[f"Toplam\n{total_customers}\nMüşteri"]})).mark_text(
        align="center", baseline="middle", fontSize=20, fontWeight="bold", color="white"
    ).encode(text="label")
    st.altair_chart(pie + text + text_total, use_container_width=True)
else:
    st.warning("Segment grafiği için RFM verisi bulunamadı.")

st.divider()

# =================================================================
# 7) Genel Bakış – Müşteri Segment Raporu (İSTEĞİNİZE GÖRE DÜZENLENDİ)
# =================================================================
st.header("Genel Bakış: Müşteri Segment Raporu")
st.write("Tüm müşterilerin segmentasyonu ve anahtar performans metrikleri.")

if "6_aylik_LTV_tahmini" in final_report.columns:
    # Yeni Aylık LTV sütununu ekle
    final_report["aylik_LTV"] = final_report["6_aylik_LTV_tahmini"] / 6

    # Gösterim için bir kopya oluştur
    display_report = final_report.copy()

    # Gerekli sütunları formatla
    display_report["Ortalama Aylık LTV"] = display_report["aylik_LTV"].map('{:,.2f} TL'.format)
    display_report["Ortalama Sepet Tutarı"] = display_report["tahmini_sepet_tutari"].map('{:,.2f} TL'.format)
    display_report["Ortalama Ziyaret Sıklığı"] = display_report["tahmini_ziyaret_sikligi_gun"].apply(
        lambda x: f"{x:.0f} günde bir" if x and x > 0 else "N/A (Tek Ziyaret)"
    )
    display_report["Müşteri Segmenti"] = display_report["Segment"]

    # Gösterilecek sütunları seç (yeni isimlerle)
    display_cols = [
        "Müşteri Segmenti",
        "Ortalama Aylık LTV",
        "Ortalama Sepet Tutarı",
        "Ortalama Ziyaret Sıklığı"
    ]

    # Sıralamayı 'aylik_LTV' (orijinal sayısal sütun) üzerinden yap
    st.dataframe(
        display_report.sort_values(by="aylik_LTV", ascending=False)[display_cols],
        use_container_width=True
    )
else:
    st.dataframe(final_report[["Segment"]])
# --- GÜNCELLEME BİTTİ ---

st.divider()

# ===========================================
# 8) Kişisel Müşteri Raporu & Öneriler
# ===========================================
st.header("Kişisel Müşteri Raporu (360° Bakış)")
if final_report.empty:
    st.warning("Kişisel rapor için veri bulunamadı.")
else:
    selected_customer = st.selectbox(
        "Analiz etmek için bir müşteri seçin:",
        final_report.index.unique().sort_values()
    )

    if selected_customer in final_report.index:
        customer_data = final_report.loc[selected_customer]
        st.subheader(f"Müşteri Profili: {selected_customer}")
        st.info(
            f"**Metrik Yorumlama:** Yüklenen verideki son işlem tarihi {snapshot_date.strftime('%Y-%m-%d')}. "
            f"Model, bu tarihe çok yakın işlem yapan müşterilerin 'Terk Etme Riski'ni (Churn) ~%0'a yakın hesaplar."
        )

        col1, col2, col3 = st.columns(3)
        col1.metric("RFM Segmenti", str(customer_data.get("Segment", "N/A")))
        col2.metric("Churn Riski", f"{float(customer_data.get('churn_riski', 0)):.2%}")
        col3.metric("6 Aylık LTV", f"{float(customer_data.get('6_aylik_LTV_tahmini', 0)):.2f} TL")
        col4, col5 = st.columns(2)
        col4.metric("Tahmini Sepet", f"{float(customer_data.get('tahmini_sepet_tutari', 0)):.2f} TL")
        siklik_gun = float(customer_data.get("tahmini_ziyaret_sikligi_gun", 0))
        col5.metric("Tahmini Sonraki Ziyaret", f"Yaklaşık {siklik_gun:.0f} günde bir" if siklik_gun > 0 else "Veri Yetersiz (Tek Ziyaret)")

        # ------- Öneri Motoru -------
        st.subheader(f"{selected_customer} İçin Kişiselleştirilmiş Öneriler")
        if rules_data.empty:
            st.warning("Gösterilecek sepet kuralı bulunamadı.")
        else:
            customer_products = customer_data.get("Urun_Adi", [])
            if not isinstance(customer_products, list):
                customer_products = []

            if not customer_products:
                st.warning(f"{selected_customer} için geçmiş ürün bilgisi bulunamadı (frequency=0 olabilir veya sepet verisi eksik).")
            else:
                def filter_rules(antecedents):
                    # antecedents: frozenset
                    return any(p in antecedents for p in customer_products)

                try:
                    dynamic_rules = rules_data[rules_data["antecedents"].apply(filter_rules)]
                except Exception as e:
                    st.error(f"Kural filtresinde hata: {e}")
                    dynamic_rules = pd.DataFrame()

                if dynamic_rules.empty:
                    st.warning(f"{selected_customer} müşterisinin geçmiş alımlarına uyan güçlü bir çapraz satış kuralı bulunamadı.")
                else:
                    st.caption(
                        "**Kural Yorumlama**\n"
                        "- **Güven Oranı (İhtimal):** Tetikleyici ürünü alanların yüzde kaçının sonuç ürününü de aldığı.\n"
                        "- **Kural Gücü (Lift):** Birlikteliğin rastgele olasılığa göre kaç kat güçlü olduğu ( > 1 anlamlıdır)."
                    )
                    display_rules = dynamic_rules.head(5).copy()
                    display_rules["confidence"] = pd.to_numeric(display_rules["confidence"], errors="coerce").map("{:,.1%}".format)
                    display_rules["antecedents"] = display_rules["antecedents"].apply(lambda a: ", ".join(list(a)))
                    display_rules["consequents"] = display_rules["consequents"].apply(lambda a: ", ".join(list(a)))
                    display_rules = display_rules.rename(columns={
                        "antecedents": "Sepetteki Ürün (Tetikleyici)",
                        "consequents": "Önerilen Ürün (Sonuç)",
                        "confidence" : "Güven Oranı (İhtimal)",
                        "lift"       : "Kural Gücü (Lift)"
                    })
                    st.dataframe(
                        display_rules[[
                            "Sepetteki Ürün (Tetikleyici)",
                            "Önerilen Ürün (Sonuç)",
                            "Güven Oranı (İhtimal)",
                            "Kural Gücü (Lift)"
                        ]],
                        use_container_width=True
                    )
    else:
        st.warning("Lütfen geçerli bir müşteri seçin.")

st.divider()

# ===========================================
# 9) Ham Veri Önizleme
# ===========================================
st.subheader("Yüklenen Ham Veri Tabloları")
c1, c2 = st.columns(2)
with c1:
    st.write("Müşteri Alışveriş Kayıtları (RFM/LTV)")
    st.dataframe(df_trans, use_container_width=True)
with c2:
    st.write("Fiş İçerikleri (Sepet Analizi)")
    st.dataframe(df_basket, use_container_width=True)