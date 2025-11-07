import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

# Not: Bu kodun çalışması için bir önceki adımda 'pip install mlxtend' 
# komutunu çalıştırmış olmalıyız (ki çalıştırdık).

print("--- Kod Çalışmaya Başladı: Sepet Analizi Başlıyor --- \n")

# --- 1. Adım: Sentetik Sepet Verisi Oluşturma ---
# Gerçek dünyada bu, her bir 'Islem_ID'ye (fiş numarası) karşılık 
# alınan 'Urun_Adi' listesidir.
data = {
    'Islem_ID': [
        'T001', 'T001', 'T001',
        'T002', 'T002', 'T002', 'T002',
        'T003', 'T003',
        'T004', 'T004', 'T004',
        'T005', 'T005', 'T005',
        'T006', 'T006', 'T006', 'T006',
        'T007', 'T007', 'T008', 'T008', 'T008'
    ],
    'Urun_Adi': [
        'Motorin', 'Kahve', 'Sandviç',
        'Benzin', 'Cam Suyu', 'Araç Kokusu', 'Cips',
        'Motorin', 'Kahve',
        'Motorin', 'Cam Suyu', 'Araç Yıkama',
        'Benzin', 'Kahve', 'Sandviç',
        'Motorin', 'Kahve', 'Cam Suyu', 'Araç Yıkama',
        'LPG', 'Su',
        'Motorin', 'Sandviç', 'Cips'
    ]
}

df = pd.DataFrame(data)

print("--- 1. Sahte Fiş Verisi Oluşturuldu ---")
print(df.head())
print("\n" + "="*50 + "\n")


# --- 2. Adım: Veriyi 'One-Hot Encoded' Formata Dönüştürme ---
# Algoritma, veriyi "fiş-ürün matrisi" formatında ister.
# Yani: Satırlar = Fişler (Islem_ID), Sütunlar = Ürünler
# Değerler: O fişte o ürün varsa 1, yoksa 0.

basket_df = df.groupby(['Islem_ID', 'Urun_Adi']).size().unstack(fill_value=0)

# Değerleri 1 (alındı) veya 0 (alınmadı) yapalım
def encode_units(x):
    if x <= 0:
        return 0
    if x >= 1:
        return 1

basket_encoded = basket_df.applymap(encode_units)

print("--- 2. Veri, Analiz İçin Matris Formatına Getirildi ---")
print(basket_encoded.head())
print("\n" + "="*50 + "\n")


# --- 3. Adım: Apriori ile Sık Geçen Ürün Kümelerini Bulma ---
# 'min_support': Bir ürün setinin (örn: Kahve+Sandviç)
# tüm işlemlerin en az yüzde kaçında göründüğünü belirler (%20).
frequent_itemsets = apriori(basket_encoded, min_support=0.2, use_colnames=True)

print("--- 3. Sıkça Birlikte Görülen Ürünler Bulundu ---")
print(frequent_itemsets.sort_values(by='support', ascending=False))
print("\n" + "="*50 + "\n")


# --- 4. Adım: Birliktelik Kurallarını Çıkarma (Öneri Motoru) ---
# Asıl sihrin gerçekleştiği yer burasıdır.
# 'metric="lift"' ve 'min_threshold=1' kullanıyoruz.
# Anlamı: "Birliktelikleri rastgeleden daha güçlü (lift > 1) 
# olan kuralları getir."
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1)

# Sonuçları daha iyi okumak için filtreleyelim ve sıralayalım
rules = rules.sort_values(by=['lift', 'confidence'], ascending=[False, False])

# Kuraldaki ürün isimleri 'frozenset' olarak gelir, 
# daha okunaklı hale getirelim
rules['antecedents'] = rules['antecedents'].apply(lambda a: ', '.join(list(a)))
rules['consequents'] = rules['consequents'].apply(lambda a: ', '.join(list(a)))

print("--- 4. NİHAİ RAPOR: ÖNERİ KURALLARI ---")
print("Açıklamalar:")
print(" - antecedents: Sepette OLAN ürün (Tetikleyici)")
print(" - consequents: ÖNERİLECEK ürün (Sonuç)")
print(" - confidence: 'A' alanların % kaçı 'B'yi de almış? (Güven)")
print(" - lift: Bu kural, rastgele olmasından kaç kat daha güçlü? (Lift > 1 iyidir)\n")

print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head(10))

