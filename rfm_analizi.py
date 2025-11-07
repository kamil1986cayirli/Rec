import pandas as pd
import datetime as dt

print("--- Kod Çalışmaya Başladı: Kütüphaneler Yüklendi --- \n")

# --- 1. Adım: Veri Oluşturma ---
# Sahte bir veri listesi oluşturuyoruz.
data = {
    'Musteri_ID': [
        'M001', 'M002', 'M001', 'M003', 'M002', 'M001', 'M004', 'M005', 'M003', 'M001',
        'M002', 'M005', 'M004', 'M001', 'M002', 'M003', 'M006', 'M007', 'M006', 'M007'
    ],
    'Islem_Tarihi': [
        '2025-01-10', '2025-01-12', '2025-02-15', '2025-02-20', '2025-03-05', '2025-03-10',
        '2025-04-01', '2025-04-10', '2025-05-05', '2025-05-15', '2025-06-10', '2025-06-12',
        '2025-07-01', '2025-07-05', '2025-07-08', '2025-07-10', '2025-07-11', '2025-07-12',
        '2025-07-13', '2025-07-14'
    ],
    'Islem_Tutari': [
        800, 650, 700, 500, 600, 850, 900, 450, 550, 820,
        630, 480, 950, 810, 610, 560, 1200, 300, 1100, 350
    ]
}
df = pd.DataFrame(data)
df['Islem_Tarihi'] = pd.to_datetime(df['Islem_Tarihi'])

print("--- 1. Sahte Veri Listemiz Başarıyla Oluşturuldu ---")
print(df.head())
print("\n" + "="*50 + "\n")


# --- 2. Adım: RFM Hesaplamaları ---
# R (Recency - Yenilik), F (Frequency - Sıklık), M (Monetary - Harcama)
snapshot_date = dt.datetime(2025, 7, 16)

rfm = df.groupby('Musteri_ID').agg(
    Recency_Value=('Islem_Tarihi', lambda x: (snapshot_date - x.max()).days),
    Frequency_Value=('Islem_Tarihi', 'count'),
    Monetary_Value=('Islem_Tutari', 'sum')
).reset_index()

print("--- 2. Müşterilerin Ham RFM Puanları Hesaplandı ---")
print(rfm)
print("\n" + "="*50 + "\n")


# --- 3. Adım: Puanları 1'den 5'e Kadar Skorlamak ---
rfm['R_Score'] = pd.qcut(rfm['Recency_Value'], 5, labels=[5, 4, 3, 2, 1]).astype(int)
rfm['F_Score'] = pd.qcut(rfm['Frequency_Value'].rank(method='first'), 5, labels=[1, 2, 3, 4, 5]).astype(int)
rfm['M_Score'] = pd.qcut(rfm['Monetary_Value'], 5, labels=[1, 2, 3, 4, 5]).astype(int)
rfm['RF_Skoru'] = rfm['R_Score'].astype(str) + rfm['F_Score'].astype(str)

print("--- 3. Müşterilere 1-5 Arası Skorlar Verildi ---")
print(rfm[['Musteri_ID', 'R_Score', 'F_Score', 'M_Score', 'RF_Skoru']])
print("\n" + "="*50 + "\n")


# --- 4. Adım: Müşterileri Etiketlemek (Segmentasyon) ---
segment_map = {
    r'[1-2][1-2]': 'Uykudakiler (Hibernating)',
    r'[1-2][3-4]': 'Risk Altındakiler (At Risk)',
    r'[1-2]5': 'Kaybedemeyiz (Cant Lose Them)',
    r'3[1-2]': 'Hakkımızda Düşünenler (About to Sleep)',
    r'33': 'İlgili (Need Attention)',
    r'[3-4][4-5]': 'Sadık Müşteriler (Loyal Customers)',
    r'[4-5][1-2]': 'Yeni Müşteriler (New Customers)',
    r'[4-5][3-5]': 'Şampiyonlar (Champions)'
}
rfm['Segment'] = rfm['RF_Skoru'].replace(segment_map, regex=True)
rfm['Segment'] = rfm['Segment'].apply(lambda x: x if x in segment_map.values() else 'Diğer')

print("--- 4. NİHAİ RAPOR: Müşteriler Segmentlere Ayrıldı ---")
print(rfm[['Musteri_ID', 'RF_Skoru', 'Segment']].sort_values(by='Segment'))
print("\n" + "="*50 + "\n")


print("--- 5. ÖZET: Hangi Grupta Kaç Müşteri Var? ---")
print(rfm['Segment'].value_counts())
