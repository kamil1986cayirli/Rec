import pandas as pd
pd.set_option('display.max_columns', None) # <- RAPORUN TAMAMINI GÖRMEK İÇİN EKLENDİ
pd.set_option('display.width', 1000) # <- Geniş raporlar için

from lifetimes import BetaGeoFitter
from lifetimes.utils import summary_data_from_transaction_data

print("--- Kod Çalışmaya Başladı: Churn ve Sıklık Tahmini (v2) --- \n")

# --- 1. Adım: Veri Oluşturma ---
data = {
    'Musteri_ID': [
        'M001', 'M002', 'M001', 'M003', 'M002', 'M001', 'M004', 'M005', 'M003', 'M001',
        'M002', 'M005', 'M004', 'M001', 'M002', 'M003', 'M006', 'M007', 'M006', 'M007',
        'M001', 'M002', 'M003', 'M004', 'M005', 'M006', 'M007', 'M001', 'M002', 'M003'
    ],
    'Islem_Tarihi': [
        '2025-01-10', '2025-01-12', '2025-02-15', '2025-02-20', '2025-03-05', '2025-03-10',
        '2025-04-01', '2025-04-10', '2025-05-05', '2025-05-15', '2025-06-10', '2025-06-12',
        '2025-07-01', '2025-07-05', '2025-07-08', '2025-07-10', '2025-07-11', '2025-07-12',
        '2025-07-13', '2025-07-14', '2025-08-01', '2025-08-05', '2025-08-10', '2025-08-15',
        '2025-08-20', '2025-08-25', '2025-08-30', '2025-09-01', '2025-09-03', '2025-09-05'
    ],
    'Islem_Tutari': [
        800, 650, 700, 500, 600, 850, 900, 450, 550, 820,
        630, 480, 950, 810, 610, 560, 1200, 300, 1100, 350,
        830, 660, 520, 910, 460, 1250, 320, 805, 615, 555
    ]
}
df = pd.DataFrame(data)
df['Islem_Tarihi'] = pd.to_datetime(df['Islem_Tarihi'])
df['Islem_Tutari'] = pd.to_numeric(df['Islem_Tutari'])

print("--- 1. Sahte Veri Oluşturuldu (30 işlem kaydı) --- \n")


# --- 2. Adım: Veriyi Lifetimes Formatına Dönüştürme ---
snapshot_date = pd.to_datetime('2025-09-06')

ltv_data = summary_data_from_transaction_data(
    df,
    customer_id_col='Musteri_ID',
    datetime_col='Islem_Tarihi',
    monetary_value_col='Islem_Tutari',
    observation_period_end=snapshot_date,
    freq='D'
)

print("--- 2. Veri, 'Lifetimes' Modeli İçin Özetlendi ---")
print(ltv_data.head())
print("\n" + "="*50 + "\n")

ltv_data_filtered = ltv_data[ltv_data['frequency'] > 0]

# --- 3. Adım: BG/NBD Modelini Eğitme ---
bgf = BetaGeoFitter(penalizer_coef=0.01)
bgf.fit(ltv_data_filtered['frequency'], 
        ltv_data_filtered['recency'], 
        ltv_data_filtered['T'])

print("--- 3. Tahmin Modeli Başarıyla Eğitildi --- \n")


# --- 4. Adım: Tahminleme (NİHAİ RAPOR) ---
t = 30 # Gelecek 30 günü tahmin et

ltv_data_filtered['aktif_olma_olasiligi'] = bgf.conditional_probability_alive(
    ltv_data_filtered['frequency'], 
    ltv_data_filtered['recency'], 
    ltv_data_filtered['T']
)

ltv_data_filtered['30_gunluk_beklenen_alim'] = bgf.conditional_expected_number_of_purchases_up_to_time(
    t,
    ltv_data_filtered['frequency'], 
    ltv_data_filtered['recency'], 
    ltv_data_filtered['T']
)

ltv_data_filtered['beklenen_alim_sikligi_gun'] = ltv_data_filtered['30_gunluk_beklenen_alim'].apply(
    lambda x: (30 / x) if x > 0 else float('inf')
)

print("--- 4. NİHAİ RAPOR: MÜŞTERİ HAREKET TAHMİNLERİ (Tam Rapor) ---")

rapor = ltv_data_filtered.sort_values(by='aktif_olma_olasiligi', ascending=True)

# Sütunları daha okunaklı hale getirelim
rapor['aktif_olma_olasiligi'] = rapor['aktif_olma_olasiligi'].map('{:,.2%}'.format)
rapor['beklenen_alim_sikligi_gun'] = rapor['beklenen_alim_sikligi_gun'].map('{:,.1f} günde bir'.format)
rapor['30_gunluk_beklenen_alim'] = rapor['30_gunluk_beklenen_alim'].map('{:,.3f}'.format)

# Sadece istediğimiz sütunları ve doğru sırayla gösterelim
print(rapor[[
    'aktif_olma_olasiligi', 
    'beklenen_alim_sikligi_gun', 
    '30_gunluk_beklenen_alim',
    'recency',
    'T'
]])