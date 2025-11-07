import streamlit as st
import pandas as pd
import datetime as dt
import numpy as np # <- YENİ EKLENDİ (hesaplama için)
from lifetimes import BetaGeoFitter, GammaGammaFitter
from lifetimes.utils import summary_data_from_transaction_data
from mlxtend.frequent_patterns import apriori, association_rules
import warnings

# --- Ayarlar: Streamlit Dashboard ---
st.set_page_config(layout="wide", page_title="Opet AI Öneri Sistemi (PoC)")
st.title("Opet AI Tabanlı Öneri Sistemi (Proof of Concept)")

warnings.filterwarnings('ignore')

# --- 1. VERİ YÜKLEME BÖLÜMÜ (Sidebar) ---
st.sidebar.title("Veri Yükleme Motoru")
st.sidebar.info(
    "Sunum için buraya örnek .csv dosyalarını sürükleyip bırakabilirsiniz. "
    "Eğer dosya yüklenmezse, sistem sahte (demo) verilerle çalışacaktır."
)

uploaded_trans_file = st.sidebar.file_uploader("1. İşlem (Transaction) Verisi Yükle", type="csv")
uploaded_basket_file = st.sidebar.file_uploader("2. Sepet (Basket) Verisi Yükle", type="csv")

@st.cache_data
def load_data(trans_file, basket_file):
    if trans_file:
        try:
            df_trans = pd.read_csv(trans_file)
            df_trans['Islem_Tarihi'] = pd.to_datetime(df_trans['Islem_Tarihi'], errors='coerce')
            df_trans['Islem_Tutari'] = pd.to_numeric(df_trans['Islem_Tutari'], errors='coerce')
            df_trans = df_trans.dropna(subset=['Islem_Tarihi', 'Islem_Tutari', 'Musteri_ID'])
        except Exception as e:
            st.error(f"İşlem dosyası okunurken hata: {e}")
            return None, None, None
    else:
        # Fallback (Sahte Veri)
        transaction_data = {
            'Musteri_ID': ['M001', 'M002', 'M001', 'M003', 'M002', 'M001', 'M004', 'M005', 'M003', 'M001',
                           'M002', 'M005', 'M004', 'M001', 'M002', 'M003', 'M006', 'M007', 'M006', 'M007',
                           'M001', 'M002', 'M003', 'M004', 'M005', 'M006', 'M007', 'M001', 'M002', 'M003'],
            'Islem_Tarihi': ['2025-01-10', '2025-01-12', '2025-02-15', '2025-02-20', '2025-03-05', '2025-03-10',
                             '2025-04-01', '2025-04-10', '2025-05-05', '2025-05-15', '2025-06-10', '2025-06-12',
                             '2025-07-01', '2025-07-05', '2025-07-08', '2025-07-10', '2025-07-11', '2025-07-12',
                             '2025-07-13', '2025-07-14', '2025-08-01', '2025-08-05', '2025-08-10', '2025-08-15',
                             '2025-08-20', '2025-08-25', '2025-08-30', '2025-09-01', '2025-09-03', '2025-09-05'],
            'Islem_Tutari': [800, 650, 700, 500, 600, 850, 900, 450, 550, 820,
                             630, 480, 950, 810, 610, 560, 1200, 300, 1100, 350,
                             830, 660, 520, 910, 460, 1250, 320, 805, 615, 555]
        }
        df_trans = pd.DataFrame(transaction_data)
        df_trans['Islem_Tarihi'] = pd.to_datetime(df_trans['Islem_Tarihi'])

    if basket_file:
        try:
            df_basket = pd.read_csv(basket_file)
            df_basket = df_basket.dropna(subset=['Islem_ID', 'Urun_Adi'])
        except Exception as e:
            st.error(f"Sepet dosyası okunurken hata: {e}")
            return None, None, None
    else:
        # Fallback (Sahte Veri)
        basket_data = {
            'Islem_ID': ['T001', 'T001', 'T001', 'T002', 'T002', 'T002', 'T002', 'T003', 'T003',
                         'T004', 'T004', 'T004', 'T005', 'T005', 'T005', 'T006', 'T006', 'T006', 'T006',
                         'T007', 'T007', 'T008', 'T008', 'T008'],
            'Urun_Adi': ['Motorin', 'Kahve', 'Sandviç', 'Benzin', 'Cam Suyu', 'Araç Kokusu', 'Cips',
                         'Motorin', 'Kahve', 'Motorin', 'Cam Suyu', 'Araç Yıkama', 'Benzin', 'Kahve', 'Sandviç',
                         'Motorin', 'Kahve', 'Cam Suyu', 'Araç Yıkama', 'LPG', 'Su', 'Motorin', 'Sandviç', 'Cips']
        }
        df_basket = pd.DataFrame(basket_data)

    snapshot_date = df_trans['Islem_Tarihi'].max() + pd.Timedelta(days=1)

    return df_trans, df_basket, snapshot_date

df_trans, df_basket, snapshot_date = load_data(uploaded_trans_file, uploaded_basket_file)

# --- 2. MODELLERİ ÇALIŞTIRMA (Fonksiyonlar) ---

@st.cache_data
def calculate_rfm(df, snapshot_date):
    if df['Islem_Tarihi'].nunique() < 2 or len(df['Musteri_ID'].unique()) < 5:
         st.sidebar.warning("RFM için yetersiz veri.")
         return pd.DataFrame(columns=['Segment', 'RF_Skoru'])

    rfm = df.groupby('Musteri_ID').agg(
        Recency_Value=('Islem_Tarihi', lambda x: (snapshot_date - x.max()).days),
        Frequency_Value=('Islem_Tarihi', 'count'),
        Monetary_Value=('Islem_Tutari', 'sum')
    ).reset_index()

    try:
        rfm['R_Score'] = pd.qcut(rfm['Recency_Value'], 5, labels=[5, 4, 3, 2, 1], duplicates='drop').astype(int)
        rfm['F_Score'] = pd.qcut(rfm['Frequency_Value'].rank(method='first'), 5, labels=[1, 2, 3, 4, 5], duplicates='drop').astype(int)
    except:
         rfm['R_Score'] = 3
         rfm['F_Score'] = 3

    rfm['RF_Skoru'] = rfm['R_Score'].astype(str) + rfm['F_Score'].astype(str)
    segment_map = {
        r'[1-2][1-2]': 'Uykudakiler', r'[1-2][3-4]': 'Risk Altındakiler', r'[1-2]5': 'Kaybedemeyiz',
        r'3[1-2]': 'Hakkımızda Düşünenler', r'33': 'İlgili', r'[3-4][4-5]': 'Sadık Müşteriler',
        r'[4-5][1-2]': 'Yeni Müşteriler', r'[4-5][3-5]': 'Şampiyonlar'
    }
    rfm['Segment'] = rfm['RF_Skoru'].replace(segment_map, regex=True)
    rfm['Segment'] = rfm['Segment'].apply(lambda x: x if x in segment_map.values() else 'Diğer')
    return rfm.set_index('Musteri_ID')

@st.cache_data
def get_association_rules(df):
    if len(df) < 10:
        st.sidebar.warning("Sepet Analizi için yetersiz veri.")
        return pd.DataFrame(columns=['antecedents', 'consequents', 'confidence', 'lift'])

    basket_df = df.groupby(['Islem_ID', 'Urun_Adi']).size().unstack(fill_value=0)
    basket_encoded = basket_df.applymap(lambda x: 1 if x >= 1 else 0)

    min_sup = 2 / len(basket_encoded) 

    frequent_itemsets = apriori(basket_encoded, min_support=min_sup, use_colnames=True)

    if frequent_itemsets.empty:
        st.sidebar.warning("Sepet Analizi: Yeterli kural bulunamadı.")
        return pd.DataFrame(columns=['antecedents', 'consequents', 'confidence', 'lift'])

    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1)
    if rules.empty:
         st.sidebar.warning("Sepet Analizi: Yeterli kural bulunamadı.")
         return pd.DataFrame(columns=['antecedents', 'consequents', 'confidence', 'lift'])

    rules = rules.sort_values(by=['lift', 'confidence'], ascending=[False, False])
    rules['antecedents'] = rules['antecedents'].apply(lambda a: ', '.join(list(a)))
    rules['consequents'] = rules['consequents'].apply(lambda a: ', '.join(list(a)))
    return rules

@st.cache_data
def calculate_ltv(df, snapshot_date):
    ltv_data = summary_data_from_transaction_data(
        df, customer_id_col='Musteri_ID', datetime_col='Islem_Tarihi',
        monetary_value_col='Islem_Tutari', observation_period_end=snapshot_date, freq='D'
    )
    ltv_data_filtered = ltv_data[(ltv_data['frequency'] > 0) & (ltv_data['monetary_value'] > 0)]

    if ltv_data_filtered.empty:
        st.sidebar.warning("LTV/Churn modeli için yetersiz veri (tekrarlayan müşteri yok).")
        return pd.DataFrame()

    # BG/NBD Modeli
    bgf = BetaGeoFitter(penalizer_coef=0.01)
    bgf.fit(ltv_data_filtered['frequency'], ltv_data_filtered['recency'], ltv_data_filtered['T'])

    ltv_data_filtered['aktif_olma_olasiligi'] = bgf.conditional_probability_alive(
        ltv_data_filtered['frequency'], ltv_data_filtered['recency'], ltv_data_filtered['T']
    )
    ltv_data_filtered['churn_riski'] = 1.0 - ltv_data_filtered['aktif_olma_olasiligi']

    ltv_data_filtered['30_gunluk_beklenen_alim'] = bgf.conditional_expected_number_of_purchases_up_to_time(
        30, ltv_data_filtered['frequency'], ltv_data_filtered['recency'], ltv_data_filtered['T']
    )

    # --- YENİ GÜNCELLEME 1: "Beklenen Alım Sıklığı"nı güne çevir ---
    # 30 / (30 günde alım sayısı) = İki alım arası beklenen gün
    ltv_data_filtered['tahmini_ziyaret_sikligi_gun'] = 30.0 / ltv_data_filtered['30_gunluk_beklenen_alim']
    # Sonsuz (inf) veya 0 çıkan sonuçları temizle (eğer 30_gunluk_beklenen_alim 0 ise)
    ltv_data_filtered['tahmini_ziyaret_sikligi_gun'] = ltv_data_filtered['tahmini_ziyaret_sikligi_gun'].replace([np.inf, -np.inf, 0], np.nan)

    # Gamma-Gamma Modeli
    ggf = GammaGammaFitter(penalizer_coef=0.01)
    ggf.fit(ltv_data_filtered['frequency'], ltv_data_filtered['monetary_value'])
    ltv_data_filtered['tahmini_sepet_tutari'] = ggf.conditional_expected_average_profit(
        ltv_data_filtered['frequency'], ltv_data_filtered['monetary_value']
    )
    ltv_data_filtered['6_aylik_LTV_tahmini'] = ggf.customer_lifetime_value(
        bgf, ltv_data_filtered['frequency'], ltv_data_filtered['recency'], ltv_data_filtered['T'],
        ltv_data_filtered['monetary_value'], time=180, freq='D', discount_rate=0.01
    )
    return ltv_data_filtered

# --- 3. DASHBOARD ARAYÜZÜNÜ OLUŞTURMA ---

if df_trans is None or df_basket is None:
    st.error("Veri yüklenemedi. Lütfen geçerli CSV dosyaları yükleyin.")
else:
    rfm_data = calculate_rfm(df_trans, snapshot_date)
    rules_data = get_association_rules(df_basket)
    ltv_data = calculate_ltv(df_trans, snapshot_date)

    if ltv_data.empty:
        st.error("LTV/Churn analizi için yeterli veri bulunamadı. Lütfen tekrarlayan müşteri içeren bir veri seti yükleyin.")
        final_report = rfm_data
    else:
         final_report = rfm_data.join(ltv_data, how="left")
         final_report = final_report.fillna(0)

    st.header("Genel Bakış: Tüm Müşterilerin LTV Tahmini")
    st.write("Müşteriler, gelecek 6 ayda beklenen parasal değerlerine (LTV) göre sıralanmıştır.")

    if '6_aylik_LTV_tahmini' in final_report.columns:
        st.dataframe(
            final_report[['Segment', '6_aylik_LTV_tahmini', 'tahmini_sepet_tutari']]
            .sort_values(by='6_aylik_LTV_tahmini', ascending=False)
            .applymap(lambda x: f"{x:,.2f} TL" if isinstance(x, (int, float)) else x)
        )
    else:
        st.dataframe(final_report[['Segment']])

    st.divider()

    # --- Kişisel Müşteri Raporu ---
    st.header("Kişisel Müşteri Raporu (360° Bakış)")

    if final_report.empty:
        st.warning("Müşteri raporu oluşturulamadı. Lütfen veri yükleyin.")
    else:
        selected_customer = st.selectbox(
            'Analiz etmek için bir müşteri seçin:',
            final_report.index.unique().sort_values()
        )

        if selected_customer and selected_customer in final_report.index:
            customer_data = final_report.loc[selected_customer]

            st.subheader(f"Müşteri Profili: {selected_customer}")

            st.info(
                f"**Metrik Yorumlama:** Yüklenen verideki son işlem tarihi {snapshot_date.strftime('%Y-%m-%d')}. "
                f"Model, bu tarihe çok yakın işlem yapan müşterilerin 'Terk Etme Riski'ni (Churn Riski) ~%0 olarak hesaplar. "
                "Eğer 6-12 aydır gelmeyen müşteriler olsaydı, bu oranın %50'nin üzerine çıktığını görecektik."
            )

            col1, col2, col3 = st.columns(3)
            col1.metric("RFM Segmenti", customer_data.get('Segment', 'N/A'))
            col2.metric("Churn Riski (Terk Etme Olasılığı)", f"{customer_data.get('churn_riski', 0):.2%}")
            col3.metric("6 Aylık Beklenen LTV", f"{customer_data.get('6_aylik_LTV_tahmini', 0):.2f} TL")

            col4, col5 = st.columns(2)
            col4.metric("Tahmini Ortalama Sepet Tutarı", f"{customer_data.get('tahmini_sepet_tutari', 0):.2f} TL")

            # --- YENİ GÜNCELLEME 2: "Beklenen Alım Sıklığı" metriğini değiştir ---
            siklik_gun = customer_data.get('tahmini_ziyaret_sikligi_gun', 0)
            if siklik_gun > 0:
                col5.metric("Tahmini Sonraki Ziyaret", f"Yaklaşık {siklik_gun:.0f} günde bir")
            else:
                col5.metric("Tahmini Sonraki Ziyaret", "Veri Yetersiz")
            # --- GÜNCELLEME BİTTİ ---

        else:
            st.warning(f"{selected_customer} için detaylı veri bulunamadı.")

    # --- Öneri Motoru (Sepet Analizi) ---
    st.subheader("Bu Müşteriye Ne Önermeliyiz? (Genel Kurallar)")
    st.write("Geçmiş sepet analizine (Adım 2) dayalı en güçlü öneri kuralları:")

    if rules_data.empty:
        st.warning("Gösterilecek sepet kuralı bulunamadı.")
    else:
        # --- YENİ GÜNCELLEME 3: Tabloya açıklama ekle ---
        st.caption("""
            **Kural Yorumlama:**
            - **Güven Oranı (İhtimal):** 'Tetikleyici' ürünü alanların yüzde kaçının 'Sonuç' ürününü de aldığını gösterir.
            - **Kural Gücü (Puan):** Bu birlikteliğin, rastgele olmasından kaç kat daha güçlü olduğunu gösterir (Puan > 1 olması kuralın anlamlı olduğunu gösterir).
        """)
        # --- GÜNCELLEME BİTTİ ---

        display_rules = rules_data.head(5).copy()
        display_rules['confidence'] = pd.to_numeric(display_rules['confidence'], errors='coerce')
        display_rules['confidence'] = display_rules['confidence'].map('{:,.1%}'.format) 

        display_rules = display_rules.rename(columns={
            'antecedents': 'Sepetteki Ürün (Tetikleyici)',
            'consequents': 'Önerilen Ürün (Sonuç)',
            'confidence': 'Güven Oranı (İhtimal)',
            'lift': 'Kural Gücü (Puan)'
        })

        st.dataframe(
            display_rules[[
                'Sepetteki Ürün (Tetikleyici)', 
                'Önerilen Ürün (Sonuç)',
                'Güven Oranı (İhtimal)',
                'Kural Gücü (Puan)'
            ]]
        )

    st.divider()
    st.subheader("Yüklenen Ham Veri Tabloları")

    c1, c2 = st.columns(2)
    # --- YENİ GÜNCELLEME 4: Ham Veri Tablo Başlıkları ---
    c1.write("Müşteri Alışveriş Kayıtları (RFM/LTV Verisi)")
    c1.dataframe(df_trans.head())
    c2.write("Fiş İçerikleri (Sepet Analizi Verisi)")
    c2.dataframe(df_basket.head())