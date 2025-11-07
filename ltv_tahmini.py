import pandas as pd
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

from lifetimes import BetaGeoFitter, GammaGammaFitter
from lifetimes.utils import summary_data_from_transaction_data

print("--- Kod Çalışmaya Başladı: LTV ve Sepet Tutarı Tahmini --- \n")

# --- 1. Adım: Veri Oluşturma (Adım 3 ile aynı veri) ---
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

# Gamma-Gamma modeli için 'frequency' ve 'monetary_value' 0'dan büyük olmalı
ltv_data_filtered = ltv_data[(ltv_data['frequency'] > 0) & (ltv_data['monetary_value'] > 0)]
print(f"--- 1. Veri Özetlendi. {len(ltv_data_filtered)} müşteri LTV analizine uygun. --- \n")


# --- 3. Adım: Gamma-Gamma Modelini Eğitme ---
# Bu model, her müşterinin 'ortalama sepet tutarını' (ne kadar harcayacağını) tahmin eder.
ggf = GammaGammaFitter(penalizer_coef=0.01)
ggf.fit(ltv_data_filtered['frequency'],
        ltv_data_filtered['monetary_value'])

print("--- 2. Gamma-Gamma (Sepet Tutarı) Modeli Eğitildi. --- \n")

# Modelin her müşteri için tahmin ettiği ortalama sepet tutarı
ltv_data_filtered['tahmini_sepet_tutari'] = ggf.conditional_expected_average_profit(
    ltv_data_filtered['frequency'],
    ltv_data_filtered['monetary_value']
)


# --- 4. Adım: BG/NBD (Sıklık) ve Gamma-Gamma (Değer) Modellerini Birleştirme ---
# LTV'yi (Yaşam Boyu Değeri) hesaplamak için iki modele de ihtiyacımız var.

# Adım 3'teki BG/NBD modelini tekrar eğitelim (sıklık için)
bgf = BetaGeoFitter(penalizer_coef=0.01)
bgf.fit(ltv_data_filtered['frequency'], 
        ltv_data_filtered['recency'], 
        ltv_data_filtered['T'])

print("--- 3. BG/NBD (Sıklık) Modeli Tekrar Eğitildi. --- \n")

# Gelecek 6 aylık (180 gün) LTV'yi tahmin edelim
t = 180 # 6 ay

ltv_data_filtered['6_aylik_LTV_tahmini'] = ggf.customer_lifetime_value(
    bgf, # Sıklık modeli
    ltv_data_filtered['frequency'],
    ltv_data_filtered['recency'],
    ltv_data_filtered['T'],
    ltv_data_filtered['monetary_value'],
    time=t, # 6 ay (180 gün)
    freq='D',
    discount_rate=0.01 # Paranın zaman değerini (enflasyon vb.) yansıtır
)

print("--- 4. NİHAİ RAPOR: LTV (YAŞAM BOYU DEĞERİ) TAHMİNİ ---")

# Raporu, en değerli (LTV'si en yüksek) müşterilere göre sıralayalım
rapor = ltv_data_filtered.sort_values(by='6_aylik_LTV_tahmini', ascending=False)

# Sütunları daha okunaklı hale getirelim
rapor['tahmini_sepet_tutari'] = rapor['tahmini_sepet_tutari'].map('{:,.2f} TL'.format)
rapor['6_aylik_LTV_tahmini'] = rapor['6_aylik_LTV_tahmini'].map('{:,.2f} TL'.format)

print(rapor[[
    '6_aylik_LTV_tahmini', 
    'tahmini_sepet_tutari',
    'frequency',
    'monetary_value'
]])
