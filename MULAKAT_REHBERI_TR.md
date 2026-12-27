# Mülakat Rehberi (2 Dakikada Projeyi Anlatma Kılavuzu)

Staj veya Dublin Master mülakatında *"CV'ndeki SaaS Churn & Revenue Analytics projeni anlatır mısın?"* dediklerinde şu 4 adımı akıcı şekilde söylemen yeter:

---

### 1. Problem Neydi? (20 saniye)
> "Avrupa'da (İrlanda, İngiltere, Hollanda, Almanya) faaliyet gösteren 5.000 abonelikli, yıllık 5,5 milyon Euro gelirli bir SaaS şirketini modelledim. Şirketin yıllık müşteri kaybı (churn) %17,4'tü ve bu da yılda yaklaşık **€611.000 gelir kaybı** demekti. Amacım hangi müşterilerin neden ayrıldığını bulup bu geliri kurtarmaktı."

### 2. SQL ile Ne Yaptın? (30 saniye)
> "İki ilişkisel tabloyu (`customers` — 5.000 satır, `usage_metrics` — 30.000 satır) **SQLite** üzerinde **JOIN, CTE (WITH), GROUP BY, CASE WHEN ve Window Functions (RANK, SUM OVER)** kullanarak analiz ettim.
> * En büyük bulgu: **Aylık sözleşmeli** müşteriler yıllık sözleşmelilerden **3 ila 5 kat daha fazla** ayrılıyor.
> * Kullanımı %20+ düşen ve 4+ destek talebi (support ticket) açan grupta ayrılma oranı **%60'a** fırlıyor (sağlıklı grupta sadece **%6**)."

### 3. Yapay Zekâ / ML ile Ne Yaptın? (30 saniye)
> "SQL ile hazırladığım özellikleri Python'a çektim, veriyi %80 eğitim / %20 görünmeyen test olarak böldüm (veri sızıntısı olmaması için ölçeklendirmeyi sadece eğitim setinde yaptım).
> * **L2 Lojistik Regresyon** (**0.908 ROC-AUC**, %89,1 doğruluk) ve **Gradient Boosted Decision Stumps** (**0.896 ROC-AUC**) modellerini eğittim ve kıyasladım.
> * En yüksek riskli **%20'lik dilim**, ayrılacak tüm müşterilerin **%71,3'ünü** önceden yakaladı (**3,56 kat lift**)."

### 4. Şirkete Ne Kadar Para Kazandırdın? (30 saniye — İK'nın en sevdiği kısım!)
> "Sadece 'kim ayrılacak' demedim; risk olasılığını yıllık gelirle çarpıp **Expected ARR Loss (Beklenen Gelir Kaybı)** sıralaması çıkardım.
> * En riskli %20'lik grupta **€411.000 yıllık gelir** tehlikede.
> * Müşteri başarısı ekibi bu gruba hedefli kampanya/destek verip sadece %30'unu kurtarsa bile şirket yılda **~€123.000 net gelir** kurtarıyor.
> * 3 net aksiyon önerdim: Aylık Pro müşterilere %15 indirimle yıllık plana geçiş, ≥4 ticket + kullanım düşüşü için otomatik uyarı, ve ödeme hataları için akıllı tekrar deneme (dunning)."
