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
import io 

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
    "• Sepet verisi: Islem_ID, Urun_Adi\n"
    "• Katalog: Urun_Adi, Fiyat, Kategori"
)

uploaded_trans_file = st.sidebar.file_uploader("1) Müşteri Alışveriş Kayıtları", type="csv")
uploaded_basket_file = st.sidebar.file_uploader("2) Fiş İçerikleri (Sepet)", type="csv")
uploaded_catalog_file = st.sidebar.file_uploader("3) Ürün Fiyat Kataloğu", type="csv") 

# =======================================================
# 2) Demo Veri Üretici (Yükleme yoksa otomatik kullanılır)
# =======================================================
@st.cache_data
def build_demo_data(seed: int = 42):
    """
    Gömülü, "ideal" PoC verisi üretir.
    - 20 müşteri (M001..M020)
    - HER MÜŞTERİ İÇİN 4–12 ARASI İŞLEM (LTV=0 sorununu çözer)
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

    # Gömülü Ürün Kataloğu
    catalog_data = [
        ["Motorin", 0, "Yakıt"], ["Benzin", 0, "Yakıt"], ["LPG", 0, "Yakıt"],
        ["Kahve", 80, "Market"], ["Sandviç", 120, "Market"], ["Su", 25, "Market"],
        ["Cips", 50, "Market"], ["Araç Kokusu", 90, "Market"],
        ["Cam Suyu", 180, "Aksesuar"], ["Araç Yıkama", 250, "Hizmet"]
    ]
    df_catalog = pd.DataFrame(catalog_data, columns=["Urun_Adi", "Fiyat", "Kategori"])

    return df_trans, df_basket, df_catalog, snapshot_date

# ======================================
# 3) Yükleme + Doğrulama + Temizleme
# ======================================
@st.cache_data
def load_data(trans_file, basket_file, catalog_file):

    # --- YENİ "YA HEP YA HİÇ" YÜKLEME MANTIĞI ---
    # 1. Durum: TÜM dosyalar yüklendi (dinamik analiz)
    if trans_file and basket_file and catalog_file:
        st.sidebar.success("Tüm dosyalar yüklendi! Analiz güncelleniyor...")
        try:
            df_trans = pd.read_csv(trans_file)
            df_basket = pd.read_csv(basket_file)
            df_catalog = pd.read_csv(catalog_file)
            snapshot_date = pd.to_datetime(df_trans["Islem_Tarihi"], errors="coerce").max() + pd.Timedelta(days=1)
        except Exception as e:
            st.error(f"Dosyalar okunurken hata: {e}")
            return None, None, None, None

    # 2. Durum: HİÇBİR dosya yüklenmedi (statik demo)
    elif not trans_file and not basket_file and not catalog_file:
        df_trans, df_basket, df_catalog, snapshot_date = build_demo_data()

    # 3. Durum: EKSİK dosya yüklendi (hatayı önle)
    else:
        st.sidebar.warning("Lütfen 3 dosyayı da (İşlem, Sepet, Katalog) yükleyin. Şimdilik demo verisi gösteriliyor.")
        df_trans, df_basket, df_catalog, snapshot_date = build_demo_data()
    # --- YÜKLEME MANTIĞI BİTTİ ---

    # Temizlik
    try:
        req_cols_tx = {"Musteri_ID","Islem_ID","Islem_Tarihi","Islem_Tutari"}
        if not req_cols_tx.issubset(set(df_trans.columns)):
            st.error(f"İşlem verisi sütunları eksik. Gerekli: {req_cols_tx}")
            return None, None, None, None
        df_trans["Islem_Tarihi"] = pd.to_datetime(df_trans["Islem_Tarihi"], errors="coerce")
        df_trans["Islem_Tutari"] = pd.to_numeric(df_trans["Islem_Tutari"], errors="coerce")
        df_trans = df_trans.dropna(subset=["Musteri_ID","Islem_ID","Islem_Tarihi","Islem_Tutari"])

        req_cols_bk = {"Islem_ID","Urun_Adi"}
        if not req_cols_bk.issubset(set(df_basket.columns)):
            st.error(f"Sepet verisi sütunları eksik. Gerekli: {req_cols_bk}")
            return None, None, None, None
        df_basket = df_basket.dropna(subset=["Islem_ID","Urun_Adi"])

        req_cols_cat = {"Urun_Adi", "Fiyat", "Kategori"}
        if not req_cols_cat.issubset(set(df_catalog.columns)):
            st.error(f"Katalog verisi sütunları eksik. Gerekli: {req_cols_cat}")
            return None, None, None, None
        df_catalog["Fiyat"] = pd.to_numeric(df_catalog["Fiyat"], errors="coerce")
        df_catalog = df_catalog.dropna(subset=["Urun_Adi", "Fiyat", "Kategori"])

        return df_trans, df_basket, df_catalog, snapshot_date

    except Exception as e:
        st.error(f"Veri temizleme sırasında hata: {e}")
        return None, None, None, None

# -------------------------------
df_trans, df_basket, df_catalog, snapshot_date = load_data(uploaded_trans_file, uploaded_basket_file, uploaded_catalog_file)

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

    ltv_f["6_aylik_LTV_tahmini"] = ggf.customer_lifetime_value(
        bgf,
        ltv_f["frequency"], ltv_f["recency"], ltv_f["T"],
        ltv_f["monetary_value"], 
        time=180, freq="D", discount_rate=0.01
    )
    return ltv_f

# ======================================
# 5) Ana Akış
# ======================================
if df_trans is None or df_basket is None or df_catalog is None:
    st.error("Veri yüklenirken bir hata oluştu. Lütfen geçerli CSV dosyaları yükleyin veya sayfayı yenileyin.")
    st.stop()

# Hesaplamalar
customer_item_map = create_customer_item_map(df_trans, df_basket)
rfm_data = calculate_rfm(df_trans, snapshot_date)
rules_data = get_association_rules(df_basket)
ltv_data = calculate_ltv(df_trans, snapshot_date)

# M021 hatasını (LTV=0) düzelten birleştirme mantığı
final_report = rfm_data.copy()
if not ltv_data.empty:
    final_report = final_report.join(ltv_data, how="left")
if not customer_item_map.empty:
    final_report = final_report.join(customer_item_map, how="left")

if not rfm_data.empty and "Monetary_Value" in rfm_data.columns:
    final_report["gecmis_toplam_harcama"] = rfm_data["Monetary_Value"]
    if "tahmini_sepet_tutari" in final_report.columns and "Frequency_Value" in rfm_data.columns:
        needs_fallback = (final_report["tahmini_sepet_tutari"].isna() | (final_report["tahmini_sepet_tutari"] == 0)) & (rfm_data["Frequency_Value"] > 0)
        final_report.loc[needs_fallback, "tahmini_sepet_tutari"] = (
            final_report.loc[needs_fallback, "gecmis_toplam_harcama"] / rfm_data.loc[needs_fallback, "Frequency_Value"]
        )
# NaN temizlikleri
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

st.divider()

# ===========================================
# 7) Genel Bakış – Müşteri Segment Raporu
# ===========================================
st.header("Genel Bakış: Müşteri Segment Raporu")
st.write("Tüm müşterilerin segmentasyonu ve anahtar performans metrikleri.")

disp = final_report.copy()

# İnsan-okur dostu metin sütunları
if "6_aylik_LTV_tahmini" in disp.columns:
    disp["Ortalama Aylık LTV"] = (disp["6_aylik_LTV_tahmini"] / 6)
if "tahmini_sepet_tutari" in disp.columns:
    disp["Ortalama Sepet Tutarı"] = disp["tahmini_sepet_tutari"]
if "tahmini_ziyaret_sikligi_gun" in disp.columns:
    disp["Ortalama Ziyaret Sıklığı"] = disp["tahmini_ziyaret_sikligi_gun"].apply(
        lambda x: f"{x:.0f} günde bir" if x and x > 0 else "N/A (Tek Ziyaret)"
    )
else:
    disp["Ortalama Ziyaret Sıklığı"] = "N/A"
if "churn_riski" in disp.columns:
    disp["Churn Riski"] = disp["churn_riski"].apply(lambda x: f"{x:.1%}")
else:
    disp["Churn Riski"] = "N/A"
disp["Müşteri Segmenti"] = disp["Segment"]

show_cols = [
    "Müşteri Segmenti",
    "Ortalama Aylık LTV",
    "Ortalama Sepet Tutarı",
    "Ortalama Ziyaret Sıklığı",
    "Churn Riski"
]
existing_cols = [c for c in show_cols if c in disp.columns]

# KeyError hatasını düzelten sıralama mantığı
sort_by_original_col = "6_aylik_LTV_tahmini"
if sort_by_original_col not in disp.columns:
     sort_by_original_col = "Segment" # Fallback

disp_sorted = disp.sort_values(by=sort_by_original_col, ascending=False)

# Gösterim için formatla
if "Ortalama Aylık LTV" in disp_sorted.columns:
    disp_sorted["Ortalama Aylık LTV"] = disp_sorted["Ortalama Aylık LTV"].map('{:,.2f} TL'.format)
if "Ortalama Sepet Tutarı" in disp_sorted.columns:
    disp_sorted["Ortalama Sepet Tutarı"] = disp_sorted["Ortalama Sepet Tutarı"].map('{:,.2f} TL'.format)

st.dataframe(
    disp_sorted[existing_cols],
    use_container_width=True
)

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

        # ------- Öneri Motoru (Ek Gelir + Kaynak) -------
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

                    # --- YENİ SÜTUNLARI EKLE ---
                    display_rules["Önerilen Ürün (Sonuç)"] = display_rules["consequents"].apply(lambda a: list(a)[0] if a else None)

                    katalog_map = df_catalog.set_index("Urun_Adi")
                    display_rules["Beklenen Ek Gelir"] = display_rules["Önerilen Ürün (Sonuç)"].map(katalog_map["Fiyat"]).fillna(0)
                    display_rules["Kategori"] = display_rules["Önerilen Ürün (Sonuç)"].map(katalog_map["Kategori"]).fillna("Genel")

                    def get_kaynak(kategori):
                        if kategori in ["Hizmet", "Aksesuar"]:
                            return "Mobil Uygulama"
                        elif kategori == "Market":
                            return "POS (Kasiyer)"
                        else:
                            return "Genel"
                    display_rules["Önerilen Kaynak"] = display_rules["Kategori"].apply(get_kaynak)
                    # --- YENİ SÜTUNLAR BİTTİ ---

                    display_rules["Güven Oranı (İhtimal)"] = pd.to_numeric(display_rules["confidence"], errors="coerce").map("{:,.1%}".format)
                    display_rules["Sepetteki Ürün (Tetikleyici)"] = display_rules["antecedents"].apply(lambda a: ", ".join(list(a)))
                    display_rules["Kural Gücü (Lift)"] = display_rules["lift"]
                    display_rules["Beklenen Ek Gelir"] = display_rules["Beklenen Ek Gelir"].map('{:,.2f} TL'.format)

                    st.dataframe(
                        display_rules[[
                            "Sepetteki Ürün (Tetikleyici)",
                            "Önerilen Ürün (Sonuç)",
                            "Güven Oranı (İhtimal)",
                            "Kural Gücü (Lift)",
                            "Beklenen Ek Gelir", 
                            "Önerilen Kaynak"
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

with st.expander("Gömülü Ürün Fiyat Kataloğunu Gör"):
    st.write("Bu, 'Beklenen Ek Gelir' ve 'Önerilen Kaynak' sütunlarını doldurmak için kullanılan varsayımsal katalogdur.")
    st.dataframe(df_catalog, use_container_width=True)